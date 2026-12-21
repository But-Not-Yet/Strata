// engine/src/nemochonk/nc_cpu_mxfp4_avx512.cpp - Isolated AVX-512 (F/BW/VL/DQ + BMI2 + AVX2/FMA/F16C) translation unit
// for MXFP4 CPU experts. Compiled only on x86_64 with -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx2 -mfma -mf16c
// -mbmi2, and called strictly behind the runtime CPUID/XCR0 check (nc_cpu_has_avx512()).
//
// MXFP4 blocks are 16 nibble bytes (32 E2M1 weights) + one UE8M0 scale byte. For each 32-weight block the activation
// vector is de-interleaved once into even/odd 16-float halves, then vpermps turns the 16 low nibbles and the 16 high
// nibbles into two 16-float weight vectors (16 weights per zmm) that FMA the even/odd activation halves. A panel of
// rows reuses the de-interleaved activations across the whole tile and across all grouped tokens (1..32; counts
// above 8 are split into 8-token panels).
#include "nc_cpu_mxfp4.hpp"
#include "nc_iq_tables.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <immintrin.h>

#if !defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512VL__) || !defined(__AVX512DQ__)
#error "nc_cpu_mxfp4_avx512.cpp must be compiled with AVX-512F/BW/VL/DQ flags"
#endif

namespace strata::nemochonk {

namespace {

struct E8M0Table {
    alignas(64) float v[256];
};

constexpr E8M0Table make_e8m0_table() noexcept {
    E8M0Table t{};
    for (uint32_t i = 1; i < 256; ++i) t.v[i] = std::bit_cast<float>(i << 23);
    t.v[0] = 0.0f;
    return t;
}
constexpr E8M0Table g_e8m0_table = make_e8m0_table();

inline __m512 e8m0_scale_512(uint8_t e) noexcept {
    return _mm512_set1_ps(g_e8m0_table.v[e]);
}

inline __m512 mx_lut_512() noexcept {
    return _mm512_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                          -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f);
}

inline __m512 bf16_round_512(__m512 x) noexcept {
    __m512i u = _mm512_castps_si512(x);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    u = _mm512_and_si512(u, _mm512_set1_epi32(static_cast<int>(0xFFFF0000u)));
    return _mm512_castsi512_ps(u);
}

// rational tanh approximation (Eigen generic_fast_tanh_float coefficients), clamp at +-7.9053
inline __m512 tanh16_avx512(__m512 x) noexcept {
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(7.90531110763549805f)), _mm512_set1_ps(-7.90531110763549805f));
    const __m512 x2 = _mm512_mul_ps(x, x);
    __m512 p = _mm512_fmadd_ps(x2, _mm512_set1_ps(-2.76076847742355e-16f), _mm512_set1_ps(2.00018790482477e-13f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(-8.60467152213735e-11f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(5.12229709037114e-08f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(1.48572235717979e-05f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(6.37261928875436e-04f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(4.89352455891786e-03f));
    p = _mm512_mul_ps(p, x);
    __m512 q = _mm512_fmadd_ps(x2, _mm512_set1_ps(1.19825839466702e-06f), _mm512_set1_ps(1.18534705686654e-04f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(2.26843463243900e-03f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(4.89352518554385e-03f));
    const __mmask16 tiny = _mm512_cmp_ps_mask(_mm512_abs_ps(x), _mm512_set1_ps(0.0004f), _CMP_LT_OQ);
    return _mm512_mask_blend_ps(tiny, _mm512_div_ps(p, q), x);
}

inline float clamped_relu2_scalar_512_fallback(float x, float clamp_scale) noexcept {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * std::tanh(x / clamp_scale);
    uint32_t u;
    std::memcpy(&u, &c, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    std::memcpy(&c, &u, sizeof(c));
    if (!(c > 0.0f)) return 0.0f;
    c = c * c;
    std::memcpy(&u, &c, sizeof(u));
    lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    std::memcpy(&c, &u, sizeof(c));
    return c;
}

template <int M>
void panel_rows_mx(const uint8_t* packed_base, size_t packed_stride,
                   const uint8_t* scale_base, size_t scale_stride,
                   const float* const* xps, int nrows, int K, float* const* out_ptrs) noexcept {
    const __m512 lut = mx_lut_512();
    const int nb = K >> 5;
    if constexpr (M == 1) {
        const float* xp = xps[0];
        int r = 0;
        for (; r + 1 < nrows; r += 2) {
            const uint8_t* w0 = packed_base + static_cast<size_t>(r) * packed_stride;
            const uint8_t* w1 = w0 + packed_stride;
            const uint8_t* s0 = scale_base + static_cast<size_t>(r) * scale_stride;
            const uint8_t* s1 = s0 + scale_stride;
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const __m512 xe = _mm512_load_ps(xp + 32 * b);
                const __m512 xo = _mm512_load_ps(xp + 32 * b + 16);
                const __m512i v0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + 16 * b)));
                const __m512 wl0 = _mm512_permutexvar_ps(v0, lut);
                const __m512 wh0 = _mm512_permutexvar_ps(_mm512_srli_epi32(v0, 4), lut);
                const __m512 blk0 = _mm512_fmadd_ps(wh0, xo, _mm512_mul_ps(wl0, xe));
                acc0 = _mm512_fmadd_ps(blk0, e8m0_scale_512(s0[b]), acc0);
                const __m512i v1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + 16 * b)));
                const __m512 wl1 = _mm512_permutexvar_ps(v1, lut);
                const __m512 wh1 = _mm512_permutexvar_ps(_mm512_srli_epi32(v1, 4), lut);
                const __m512 blk1 = _mm512_fmadd_ps(wh1, xo, _mm512_mul_ps(wl1, xe));
                acc1 = _mm512_fmadd_ps(blk1, e8m0_scale_512(s1[b]), acc1);
            }
            out_ptrs[0][r]     = _mm512_reduce_add_ps(acc0);
            out_ptrs[0][r + 1] = _mm512_reduce_add_ps(acc1);
        }
        if (r < nrows) {
            const uint8_t* w0 = packed_base + static_cast<size_t>(r) * packed_stride;
            const uint8_t* s0 = scale_base + static_cast<size_t>(r) * scale_stride;
            __m512 acc0 = _mm512_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const __m512 xe = _mm512_load_ps(xp + 32 * b);
                const __m512 xo = _mm512_load_ps(xp + 32 * b + 16);
                const __m512i v0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + 16 * b)));
                const __m512 wl0 = _mm512_permutexvar_ps(v0, lut);
                const __m512 wh0 = _mm512_permutexvar_ps(_mm512_srli_epi32(v0, 4), lut);
                const __m512 blk0 = _mm512_fmadd_ps(wh0, xo, _mm512_mul_ps(wl0, xe));
                acc0 = _mm512_fmadd_ps(blk0, e8m0_scale_512(s0[b]), acc0);
            }
            out_ptrs[0][r] = _mm512_reduce_add_ps(acc0);
        }
        return;
    }
    // 2 rows x M tokens: the two weight rows stay live together, and each de-interleaved activation block is
    // consumed by both rows in the same block iteration (the second row's reads hit L1). Per-(row, token)
    // accumulation order is identical to the 1-row loop (bit-exact).
    int r = 0;
    for (; r + 1 < nrows; r += 2) {
        const uint8_t* w0 = packed_base + static_cast<size_t>(r) * packed_stride;
        const uint8_t* w1 = w0 + packed_stride;
        const uint8_t* s0 = scale_base + static_cast<size_t>(r) * scale_stride;
        const uint8_t* s1 = s0 + scale_stride;
        __m512 acc0[M], acc1[M];
        for (int m = 0; m < M; ++m) {
            acc0[m] = _mm512_setzero_ps();
            acc1[m] = _mm512_setzero_ps();
        }
        for (int b = 0; b < nb; ++b) {
            const __m512i v0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + 16 * b)));
            const __m512 wl0 = _mm512_permutexvar_ps(v0, lut);
            const __m512 wh0 = _mm512_permutexvar_ps(_mm512_srli_epi32(v0, 4), lut);
            const __m512i v1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + 16 * b)));
            const __m512 wl1 = _mm512_permutexvar_ps(v1, lut);
            const __m512 wh1 = _mm512_permutexvar_ps(_mm512_srli_epi32(v1, 4), lut);
            const __m512 vs0 = e8m0_scale_512(s0[b]);
            const __m512 vs1 = e8m0_scale_512(s1[b]);
            const int off = 32 * b;
            for (int m = 0; m < M; ++m) {
                const __m512 xe = _mm512_load_ps(xps[m] + off);
                const __m512 xo = _mm512_load_ps(xps[m] + off + 16);
                const __m512 blk0 = _mm512_fmadd_ps(wh0, xo, _mm512_mul_ps(wl0, xe));
                acc0[m] = _mm512_fmadd_ps(blk0, vs0, acc0[m]);
                const __m512 blk1 = _mm512_fmadd_ps(wh1, xo, _mm512_mul_ps(wl1, xe));
                acc1[m] = _mm512_fmadd_ps(blk1, vs1, acc1[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            out_ptrs[m][r]     = _mm512_reduce_add_ps(acc0[m]);
            out_ptrs[m][r + 1] = _mm512_reduce_add_ps(acc1[m]);
        }
    }
    if (r < nrows) {
        const uint8_t* w = packed_base + static_cast<size_t>(r) * packed_stride;
        const uint8_t* sc = scale_base + static_cast<size_t>(r) * scale_stride;
        __m512 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16 * b)));
            const __m512 wl = _mm512_permutexvar_ps(v, lut);
            const __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
            const __m512 vs = e8m0_scale_512(sc[b]);
            const int off = 32 * b;
            for (int m = 0; m < M; ++m) {
                const __m512 xe = _mm512_load_ps(xps[m] + off);
                const __m512 xo = _mm512_load_ps(xps[m] + off + 16);
                const __m512 blk = _mm512_fmadd_ps(wh, xo, _mm512_mul_ps(wl, xe));
                acc[m] = _mm512_fmadd_ps(blk, vs, acc[m]);
            }
        }
        for (int m = 0; m < M; ++m) out_ptrs[m][r] = _mm512_reduce_add_ps(acc[m]);
    }
}

// Pre-deinterleaved panel rows_mx: identical arithmetic to panel_rows_mx, but the activation rows already hold the
// even/odd layout, so no per-call de-interleave is needed. FAST selects the opt-in 2-FMA accumulation order: the
// 16-entry E2M1 LUT is pre-scaled by the block's UE8M0 scale (an exact power of two, so scale*weight is exact),
// and acc = fma(wh', xo, fma(wl', xe, acc)). This changes only the summation association vs the bit-exact order.
template <int M, bool FAST>
void panel_rows_mx_predeint(const uint8_t* packed_base, size_t packed_stride,
                            const uint8_t* scale_base, size_t scale_stride,
                            const float* const* xps, int nrows, int K, float* const* out_ptrs) noexcept {
    const __m512 lut = mx_lut_512();
    const int nb = K >> 5;
    int r = 0;
    for (; r + 1 < nrows; r += 2) {
        const uint8_t* w0 = packed_base + static_cast<size_t>(r) * packed_stride;
        const uint8_t* w1 = w0 + packed_stride;
        const uint8_t* s0 = scale_base + static_cast<size_t>(r) * scale_stride;
        const uint8_t* s1 = s0 + scale_stride;
        __m512 acc0[M], acc1[M];
        for (int m = 0; m < M; ++m) {
            acc0[m] = _mm512_setzero_ps();
            acc1[m] = _mm512_setzero_ps();
        }
        for (int b = 0; b < nb; ++b) {
            const __m512i v0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + 16 * b)));
            const __m512i v1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + 16 * b)));
            const __m512 vs0 = e8m0_scale_512(s0[b]);
            const __m512 vs1 = e8m0_scale_512(s1[b]);
            const __m512 sl0 = FAST ? _mm512_mul_ps(lut, vs0) : lut;
            const __m512 sl1 = FAST ? _mm512_mul_ps(lut, vs1) : lut;
            const __m512 wl0 = _mm512_permutexvar_ps(v0, sl0);
            const __m512 wh0 = _mm512_permutexvar_ps(_mm512_srli_epi32(v0, 4), sl0);
            const __m512 wl1 = _mm512_permutexvar_ps(v1, sl1);
            const __m512 wh1 = _mm512_permutexvar_ps(_mm512_srli_epi32(v1, 4), sl1);
            const int off = 32 * b;
            for (int m = 0; m < M; ++m) {
                const __m512 xe = _mm512_loadu_ps(xps[m] + off);
                const __m512 xo = _mm512_loadu_ps(xps[m] + off + 16);
                if constexpr (FAST) {
                    acc0[m] = _mm512_fmadd_ps(wh0, xo, _mm512_fmadd_ps(wl0, xe, acc0[m]));
                    acc1[m] = _mm512_fmadd_ps(wh1, xo, _mm512_fmadd_ps(wl1, xe, acc1[m]));
                } else {
                    const __m512 blk0 = _mm512_fmadd_ps(wh0, xo, _mm512_mul_ps(wl0, xe));
                    acc0[m] = _mm512_fmadd_ps(blk0, vs0, acc0[m]);
                    const __m512 blk1 = _mm512_fmadd_ps(wh1, xo, _mm512_mul_ps(wl1, xe));
                    acc1[m] = _mm512_fmadd_ps(blk1, vs1, acc1[m]);
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            out_ptrs[m][r]     = _mm512_reduce_add_ps(acc0[m]);
            out_ptrs[m][r + 1] = _mm512_reduce_add_ps(acc1[m]);
        }
    }
    if (r < nrows) {
        const uint8_t* w = packed_base + static_cast<size_t>(r) * packed_stride;
        const uint8_t* sc = scale_base + static_cast<size_t>(r) * scale_stride;
        __m512 acc[M];
        for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16 * b)));
            const __m512 vs = e8m0_scale_512(sc[b]);
            const __m512 sl = FAST ? _mm512_mul_ps(lut, vs) : lut;
            const __m512 wl = _mm512_permutexvar_ps(v, sl);
            const __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), sl);
            const int off = 32 * b;
            for (int m = 0; m < M; ++m) {
                const __m512 xe = _mm512_loadu_ps(xps[m] + off);
                const __m512 xo = _mm512_loadu_ps(xps[m] + off + 16);
                if constexpr (FAST) {
                    acc[m] = _mm512_fmadd_ps(wh, xo, _mm512_fmadd_ps(wl, xe, acc[m]));
                } else {
                    const __m512 blk = _mm512_fmadd_ps(wh, xo, _mm512_mul_ps(wl, xe));
                    acc[m] = _mm512_fmadd_ps(blk, vs, acc[m]);
                }
            }
        }
        for (int m = 0; m < M; ++m) out_ptrs[m][r] = _mm512_reduce_add_ps(acc[m]);
    }
}

// Pre-scaled weights are exact for every UE8M0 byte 1..252; 0 (zero scale) and 253..255 (would overflow float)
// take the bit-exact path instead.
bool scales_safe_for_fast(const uint8_t* scale_base, size_t scale_stride, int nrows, int nb) noexcept {
    const __m512i lo = _mm512_set1_epi8(1);
    const __m512i hi = _mm512_set1_epi8(static_cast<char>(252));
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* s = scale_base + static_cast<size_t>(r) * scale_stride;
        int b = 0;
        for (; b + 64 <= nb; b += 64) {
            const __m512i v = _mm512_loadu_si512(s + b);
            const __mmask64 ok = _mm512_cmp_epu8_mask(v, lo, _MM_CMPINT_GE) &
                                 _mm512_cmp_epu8_mask(v, hi, _MM_CMPINT_LE);
            if (ok != ~static_cast<__mmask64>(0)) return false;
        }
        for (; b < nb; ++b) {
            const uint8_t e = s[b];
            if (e == 0 || e >= 253) return false;
        }
    }
    return true;
}

}  // namespace

float nc_mxfp4_dot_f32_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                   const float* x, int K) noexcept {
    const __m512 lut = mx_lut_512();
    const __m512i ie = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i io = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    __m512 acc = _mm512_setzero_ps();
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const __m512 a = _mm512_loadu_ps(x + 32 * b);
        const __m512 c = _mm512_loadu_ps(x + 32 * b + 16);
        const __m512 xe = _mm512_permutex2var_ps(a, ie, c);
        const __m512 xo = _mm512_permutex2var_ps(a, io, c);
        const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + 16 * b)));
        const __m512 wl = _mm512_permutexvar_ps(v, lut);
        const __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
        const __m512 blk = _mm512_fmadd_ps(wh, xo, _mm512_mul_ps(wl, xe));
        acc = _mm512_fmadd_ps(blk, e8m0_scale_512(scale_row[b]), acc);
    }
    return _mm512_reduce_add_ps(acc);
}

void nc_mxfp4_panel_avx512_impl(const uint8_t* packed_base, size_t packed_stride,
                                const uint8_t* scale_base, size_t scale_stride,
                                const float* const* x_ptrs, int cnt, int nrows, int K,
                                float* const* out_ptrs) noexcept {
    if (nrows <= 0 || cnt <= 0) return;
    if (cnt > 8) {  // panel_rows_mx instantiates M=1..8; recurse in 8-token batches for 9..32
        for (int m0 = 0; m0 < cnt; m0 += 8) {
            const int mc = (cnt - m0 < 8) ? (cnt - m0) : 8;
            float* outs[8];
            for (int m = 0; m < mc; ++m) outs[m] = out_ptrs[m0 + m];
            nc_mxfp4_panel_avx512_impl(packed_base, packed_stride, scale_base, scale_stride,
                                       x_ptrs + m0, mc, nrows, K, outs);
        }
        return;
    }
    const int nb = K >> 5;
    const __m512i ie = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i io = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);

    static thread_local std::vector<float> xp_buf;
    const size_t need = static_cast<size_t>(cnt) * static_cast<size_t>(K) + 16;
    if (xp_buf.size() < need) xp_buf.resize(need);
    float* buf = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(xp_buf.data()) + 63u) & ~static_cast<uintptr_t>(63u));
    const float* xps[8];
    for (int m = 0; m < cnt; ++m) {
        float* xp = buf + static_cast<size_t>(m) * static_cast<size_t>(K);
        const float* x = x_ptrs[m];
        for (int b = 0; b < nb; ++b) {
            const __m512 a = _mm512_loadu_ps(x + 32 * b);
            const __m512 c = _mm512_loadu_ps(x + 32 * b + 16);
            _mm512_store_ps(xp + 32 * b, _mm512_permutex2var_ps(a, ie, c));
            _mm512_store_ps(xp + 32 * b + 16, _mm512_permutex2var_ps(a, io, c));
        }
        xps[m] = xp;
    }
    switch (cnt) {
        case 1: panel_rows_mx<1>(packed_base, packed_stride, scale_base, scale_stride, xps, nrows, K, out_ptrs); break;
        case 2: panel_rows_mx<2>(packed_base, packed_stride, scale_base, scale_stride, xps, nrows, K, out_ptrs); break;
        case 3: panel_rows_mx<3>(packed_base, packed_stride, scale_base, scale_stride, xps, nrows, K, out_ptrs); break;
        case 4: panel_rows_mx<4>(packed_base, packed_stride, scale_base, scale_stride, xps, nrows, K, out_ptrs); break;
        case 5: panel_rows_mx<5>(packed_base, packed_stride, scale_base, scale_stride, xps, nrows, K, out_ptrs); break;
        case 6: panel_rows_mx<6>(packed_base, packed_stride, scale_base, scale_stride, xps, nrows, K, out_ptrs); break;
        case 7: panel_rows_mx<7>(packed_base, packed_stride, scale_base, scale_stride, xps, nrows, K, out_ptrs); break;
        default: panel_rows_mx<8>(packed_base, packed_stride, scale_base, scale_stride, xps, nrows, K, out_ptrs); break;
    }
}

void nc_mxfp4_panel_avx512_predeint_impl(const uint8_t* packed_base, size_t packed_stride,
                                         const uint8_t* scale_base, size_t scale_stride,
                                         const float* const* x_ptrs, int cnt, int nrows, int K,
                                         float* const* out_ptrs, bool fast) noexcept {
    if (nrows <= 0 || cnt <= 0) return;
    // Measurements: for short K (768) the 2-FMA order only pays off from 5 tokens up; for K=4096 from 2 tokens.
    const bool use_fast = fast && cnt >= 2 && (K >= 1024 || cnt >= 5) &&
                          scales_safe_for_fast(scale_base, scale_stride, nrows, K >> 5);
    for (int m0 = 0; m0 < cnt; m0 += 8) {
        const int mc = (cnt - m0 < 8) ? (cnt - m0) : 8;
        const float* const* xp = x_ptrs + m0;
        float* outs[8];
        for (int m = 0; m < mc; ++m) outs[m] = out_ptrs[m0 + m];
        if (use_fast) {
            switch (mc) {
                case 1: panel_rows_mx_predeint<1, true>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                case 2: panel_rows_mx_predeint<2, true>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                case 3: panel_rows_mx_predeint<3, true>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                case 4: panel_rows_mx_predeint<4, true>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                case 5: panel_rows_mx_predeint<5, true>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                case 6: panel_rows_mx_predeint<6, true>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                case 7: panel_rows_mx_predeint<7, true>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                default: panel_rows_mx_predeint<8, true>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
            }
        } else {
            switch (mc) {
                case 1: panel_rows_mx_predeint<1, false>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                case 2: panel_rows_mx_predeint<2, false>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                case 3: panel_rows_mx_predeint<3, false>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                case 4: panel_rows_mx_predeint<4, false>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                case 5: panel_rows_mx_predeint<5, false>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                case 6: panel_rows_mx_predeint<6, false>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                case 7: panel_rows_mx_predeint<7, false>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
                default: panel_rows_mx_predeint<8, false>(packed_base, packed_stride, scale_base, scale_stride, xp, nrows, K, outs); break;
            }
        }
    }
}

void nc_mxfp4_deinterleave_rows_avx512_impl(const float* src, size_t src_stride,
                                            float* dst, int rows, int K) noexcept {
    const int nb = K >> 5;
    const __m512i ie = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i io = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    for (int r = 0; r < rows; ++r) {
        const float* x = src + static_cast<size_t>(r) * src_stride;
        float* xp = dst + static_cast<size_t>(r) * static_cast<size_t>(K);
        for (int b = 0; b < nb; ++b) {
            const __m512 a = _mm512_loadu_ps(x + 32 * b);
            const __m512 c = _mm512_loadu_ps(x + 32 * b + 16);
            _mm512_storeu_ps(xp + 32 * b, _mm512_permutex2var_ps(a, ie, c));
            _mm512_storeu_ps(xp + 32 * b + 16, _mm512_permutex2var_ps(a, io, c));
        }
    }
}

void nc_mxfp4_deinterleave_cols_inplace_avx512_impl(float* base, size_t row_stride,
                                                    int rows, int cols) noexcept {
    const int nb = cols >> 5;
    if (nb <= 0) return;
    const __m512i ie = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i io = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    for (int r = 0; r < rows; ++r) {
        float* p = base + static_cast<size_t>(r) * row_stride;
        for (int b = 0; b < nb; ++b) {
            float* q = p + 32 * b;
            const __m512 a = _mm512_loadu_ps(q);
            const __m512 c = _mm512_loadu_ps(q + 16);
            _mm512_storeu_ps(q, _mm512_permutex2var_ps(a, ie, c));
            _mm512_storeu_ps(q + 16, _mm512_permutex2var_ps(a, io, c));
        }
    }
}

void nc_clamped_relu2_avx512_impl(const float* src, float* dst, int n, float clamp_scale) noexcept {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 inv = _mm512_set1_ps(1.0f / clamp_scale);
    const __m512 cs = _mm512_set1_ps(clamp_scale);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(src + i);
        __m512 r = _mm512_mul_ps(cs, tanh16_avx512(_mm512_mul_ps(x, inv)));
        const __mmask16 pos = _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ);
        r = _mm512_maskz_mov_ps(pos, r);
        r = bf16_round_512(r);
        const __mmask16 rpos = _mm512_cmp_ps_mask(r, zero, _CMP_GT_OQ);
        __m512 out = bf16_round_512(_mm512_mul_ps(r, r));
        out = _mm512_maskz_mov_ps(rpos, out);
        _mm512_storeu_ps(dst + i, out);
    }
    for (; i < n; ++i) dst[i] = clamped_relu2_scalar_512_fallback(src[i], clamp_scale);
}

namespace {

inline float nc_iq_h2f(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}
inline uint16_t nc_iq_u16(const uint8_t* p) noexcept {
    uint16_t v; std::memcpy(&v, p, 2); return v;
}
inline uint32_t nc_iq_u32(const uint8_t* p) noexcept {
    uint32_t v; std::memcpy(&v, p, 4); return v;
}

struct NcSign8Table { uint64_t v[256]; };
constexpr NcSign8Table make_nc_sign8() noexcept {
    NcSign8Table t{};
    for (int m = 0; m < 256; ++m) {
        uint64_t v = 0x0101010101010101ULL;
        for (int j = 0; j < 8; ++j)
            if (m & (1 << j)) v = (v & ~((uint64_t)0xFFu << (8 * j))) | ((uint64_t)0xFFu << (8 * j));
        t.v[m] = v;
    }
    return t;
}
constexpr NcSign8Table g_nc_sign8 = make_nc_sign8();

struct NcSignCodeTable { uint64_t v[128]; };
constexpr NcSignCodeTable make_nc_sign_code() noexcept {
    NcSignCodeTable t{};
    for (int c = 0; c < 128; ++c) t.v[c] = g_nc_sign8.v[iq::ksigns_iq2xs[c]];
    return t;
}
constexpr NcSignCodeTable g_nc_sign_code = make_nc_sign_code();

inline int nc_hsum8_epi32(__m256i v) noexcept {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}
inline void nc_hsum8_epi32_halves(__m256i v, int& lo, int& hi) noexcept {
    __m128i a = _mm256_castsi256_si128(v);
    __m128i b = _mm256_extracti128_si256(v, 1);
    a = _mm_hadd_epi32(a, a); a = _mm_hadd_epi32(a, a);
    b = _mm_hadd_epi32(b, b); b = _mm_hadd_epi32(b, b);
    lo = _mm_cvtsi128_si32(a);
    hi = _mm_cvtsi128_si32(b);
}

}  // namespace

inline __m512i nc_join256(__m256i lo, __m256i hi) noexcept {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
inline __m512i nc_apply_sign512(__m512i act, __m512i sgn) noexcept {
    const __mmask64 neg = _mm512_movepi8_mask(sgn);
    return _mm512_mask_sub_epi8(act, neg, _mm512_setzero_si512(), act);
}
inline int nc_hsum4_epi32(__m128i v) noexcept {
    v = _mm_hadd_epi32(v, v);
    v = _mm_hadd_epi32(v, v);
    return _mm_cvtsi128_si32(v);
}
inline void nc_hsum8_pair512(__m512i v, int& lo, int& hi) noexcept {
    lo = nc_hsum8_epi32(_mm512_castsi512_si256(v));
    hi = nc_hsum8_epi32(_mm512_extracti64x4_epi64(v, 1));
}
inline float nc_hsum16_ps(__m512 v) noexcept {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm512_extractf32x8_ps(v, 1);
    __m256 s = _mm256_add_ps(lo, hi);
    __m128 a = _mm256_castps256_ps128(s);
    __m128 b = _mm256_extractf128_ps(s, 1);
    __m128 t = _mm_add_ps(a, b);
    t = _mm_hadd_ps(t, t);
    t = _mm_hadd_ps(t, t);
    return _mm_cvtss_f32(t);
}
inline __m512 nc_scale2x8(float s_lo, float s_hi) noexcept {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(s_lo)), _mm256_set1_ps(s_hi), 1);
}
inline void nc_hsum4x4_512(__m512i v, int d[4]) noexcept {
    __m128i l0 = _mm512_castsi512_si128(v);
    __m128i l1 = _mm512_extracti32x4_epi32(v, 1);
    __m128i l2 = _mm512_extracti32x4_epi32(v, 2);
    __m128i l3 = _mm512_extracti32x4_epi32(v, 3);
    d[0] = nc_hsum4_epi32(l0);
    d[1] = nc_hsum4_epi32(l1);
    d[2] = nc_hsum4_epi32(l2);
    d[3] = nc_hsum4_epi32(l3);
}

void nc_iq2xxs_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                         int cnt, int K, float* out_m) noexcept {
    const int nc = cnt > 16 ? 16 : cnt;
    __m512 facc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) facc[i] = _mm512_setzero_ps();
    const int nsb = K >> 8;
    const __m512i ones = _mm512_set1_epi16(1);
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 66u;
        const float d = nc_iq_h2f(nc_iq_u16(p));
        for (int ib = 0; ib < 8; ib += 2) {
            const uint8_t* q0 = p + 2u + (size_t)ib * 8u;
            const uint8_t* q1 = q0 + 8u;
            const uint32_t a0 = nc_iq_u32(q0), b0 = nc_iq_u32(q0 + 4);
            const uint32_t a1 = nc_iq_u32(q1), b1 = nc_iq_u32(q1 + 4);
            const uint64_t g0 = iq::iq2xxs_grid[a0 & 0xFFu];
            const uint64_t g1 = iq::iq2xxs_grid[(a0 >> 8) & 0xFFu];
            const uint64_t g2 = iq::iq2xxs_grid[(a0 >> 16) & 0xFFu];
            const uint64_t g3 = iq::iq2xxs_grid[a0 >> 24];
            const uint64_t g4 = iq::iq2xxs_grid[a1 & 0xFFu];
            const uint64_t g5 = iq::iq2xxs_grid[(a1 >> 8) & 0xFFu];
            const uint64_t g6 = iq::iq2xxs_grid[(a1 >> 16) & 0xFFu];
            const uint64_t g7 = iq::iq2xxs_grid[a1 >> 24];
            const __m512i mag = _mm512_set_epi64(
                (long long)g7, (long long)g6, (long long)g5, (long long)g4,
                (long long)g3, (long long)g2, (long long)g1, (long long)g0);
            const __m512i sgn = _mm512_set_epi64(
                (long long)g_nc_sign_code.v[(b1 >> 21) & 127u], (long long)g_nc_sign_code.v[(b1 >> 14) & 127u],
                (long long)g_nc_sign_code.v[(b1 >> 7) & 127u], (long long)g_nc_sign_code.v[b1 & 127u],
                (long long)g_nc_sign_code.v[(b0 >> 21) & 127u], (long long)g_nc_sign_code.v[(b0 >> 14) & 127u],
                (long long)g_nc_sign_code.v[(b0 >> 7) & 127u], (long long)g_nc_sign_code.v[b0 & 127u]);
            const float db0 = d * (0.5f + (float)(b0 >> 28)) * 0.25f;
            const float db1 = d * (0.5f + (float)(b1 >> 28)) * 0.25f;
            const int abase = (sb << 3) + ib;
            #pragma unroll
            for (int m = 0; m < 16; ++m) if (m < nc) {
                const NcCpuActQ8_1* a = act_ptrs[m] + abase;
                const __m256i av0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a->qs));
                const __m256i av1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((a + 1)->qs));
                const __m512i av = nc_join256(av0, av1);
                const __m512i sv = nc_apply_sign512(av, sgn);
                #if defined(__AVX512VNNI__)
                const __m512i pr = _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, sv);
                #else
                __m512i pr = _mm512_maddubs_epi16(mag, sv);
                pr = _mm512_madd_epi16(pr, ones);
                #endif
                facc[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pr),
                                          nc_scale2x8(db0 * a->d, db1 * (a + 1)->d), facc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) if (m < nc) out_m[m] = nc_hsum16_ps(facc[m]);
}

void nc_iq2xs_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                        int cnt, int K, float* out_m) noexcept {
    const int nc = cnt > 16 ? 16 : cnt;
    __m512 facc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) facc[i] = _mm512_setzero_ps();
    const int nsb = K >> 8;
    const __m512i ones = _mm512_set1_epi16(1);
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 74u;
        const float d = nc_iq_h2f(nc_iq_u16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* sc = p + 66;
        for (int ib = 0; ib < 8; ib += 2) {
            const uint16_t h0 = nc_iq_u16(qs + (size_t)(ib * 4 + 0) * 2u);
            const uint16_t h1 = nc_iq_u16(qs + (size_t)(ib * 4 + 1) * 2u);
            const uint16_t h2 = nc_iq_u16(qs + (size_t)(ib * 4 + 2) * 2u);
            const uint16_t h3 = nc_iq_u16(qs + (size_t)(ib * 4 + 3) * 2u);
            const uint16_t h4 = nc_iq_u16(qs + (size_t)((ib + 1) * 4 + 0) * 2u);
            const uint16_t h5 = nc_iq_u16(qs + (size_t)((ib + 1) * 4 + 1) * 2u);
            const uint16_t h6 = nc_iq_u16(qs + (size_t)((ib + 1) * 4 + 2) * 2u);
            const uint16_t h7 = nc_iq_u16(qs + (size_t)((ib + 1) * 4 + 3) * 2u);
            const uint64_t g0 = iq::iq2xs_grid[h0 & 511u];
            const uint64_t g1 = iq::iq2xs_grid[h1 & 511u];
            const uint64_t g2 = iq::iq2xs_grid[h2 & 511u];
            const uint64_t g3 = iq::iq2xs_grid[h3 & 511u];
            const uint64_t g4 = iq::iq2xs_grid[h4 & 511u];
            const uint64_t g5 = iq::iq2xs_grid[h5 & 511u];
            const uint64_t g6 = iq::iq2xs_grid[h6 & 511u];
            const uint64_t g7 = iq::iq2xs_grid[h7 & 511u];
            const __m512i mag = _mm512_set_epi64(
                (long long)g7, (long long)g6, (long long)g5, (long long)g4,
                (long long)g3, (long long)g2, (long long)g1, (long long)g0);
            const __m512i sgn = _mm512_set_epi64(
                (long long)g_nc_sign_code.v[h7 >> 9], (long long)g_nc_sign_code.v[h6 >> 9],
                (long long)g_nc_sign_code.v[h5 >> 9], (long long)g_nc_sign_code.v[h4 >> 9],
                (long long)g_nc_sign_code.v[h3 >> 9], (long long)g_nc_sign_code.v[h2 >> 9],
                (long long)g_nc_sign_code.v[h1 >> 9], (long long)g_nc_sign_code.v[h0 >> 9]);
            const uint8_t sc0 = sc[ib], sc1 = sc[ib + 1];
            const float db00 = d * (0.5f + (float)(sc0 & 15u)) * 0.25f;
            const float db01 = d * (0.5f + (float)(sc0 >> 4)) * 0.25f;
            const float db10 = d * (0.5f + (float)(sc1 & 15u)) * 0.25f;
            const float db11 = d * (0.5f + (float)(sc1 >> 4)) * 0.25f;
            const int abase = (sb << 3) + ib;
            #pragma unroll
            for (int m = 0; m < 16; ++m) if (m < nc) {
                const NcCpuActQ8_1* a = act_ptrs[m] + abase;
                const __m256i av0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a->qs));
                const __m256i av1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((a + 1)->qs));
                const __m512i av = nc_join256(av0, av1);
                const __m512i sv = nc_apply_sign512(av, sgn);
                #if defined(__AVX512VNNI__)
                const __m512i pr = _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, sv);
                #else
                __m512i pr = _mm512_maddubs_epi16(mag, sv);
                pr = _mm512_madd_epi16(pr, ones);
                #endif
                const float s0 = db00 * a->d, s1 = db01 * a->d;
                const float s2 = db10 * (a + 1)->d, s3 = db11 * (a + 1)->d;
                const __m512 scv = _mm512_set_ps(s3, s3, s3, s3, s2, s2, s2, s2,
                                                 s1, s1, s1, s1, s0, s0, s0, s0);
                facc[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pr), scv, facc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) if (m < nc) out_m[m] = nc_hsum16_ps(facc[m]);
}

void nc_iq3xxs_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                         int cnt, int K, float* out_m) noexcept {
    const int nc = cnt > 16 ? 16 : cnt;
    __m512 facc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) facc[i] = _mm512_setzero_ps();
    const int nsb = K >> 8;
    const __m512i ones = _mm512_set1_epi16(1);
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 98u;
        const float d = nc_iq_h2f(nc_iq_u16(p));
        const uint8_t* qs = p + 2;
        const uint8_t* sc = p + 66;
        for (int ib = 0; ib < 8; ib += 2) {
            const uint32_t aux0 = nc_iq_u32(sc + ib * 4);
            const uint32_t aux1 = nc_iq_u32(sc + (ib + 1) * 4);
            const uint8_t* qa = qs + (size_t)ib * 8u;
            const uint8_t* qb = qa + 8u;
            const uint64_t l0 = (uint64_t)iq::iq3xxs_grid[qa[0]] | ((uint64_t)iq::iq3xxs_grid[qa[1]] << 32);
            const uint64_t l1 = (uint64_t)iq::iq3xxs_grid[qa[2]] | ((uint64_t)iq::iq3xxs_grid[qa[3]] << 32);
            const uint64_t l2 = (uint64_t)iq::iq3xxs_grid[qa[4]] | ((uint64_t)iq::iq3xxs_grid[qa[5]] << 32);
            const uint64_t l3 = (uint64_t)iq::iq3xxs_grid[qa[6]] | ((uint64_t)iq::iq3xxs_grid[qa[7]] << 32);
            const uint64_t l4 = (uint64_t)iq::iq3xxs_grid[qb[0]] | ((uint64_t)iq::iq3xxs_grid[qb[1]] << 32);
            const uint64_t l5 = (uint64_t)iq::iq3xxs_grid[qb[2]] | ((uint64_t)iq::iq3xxs_grid[qb[3]] << 32);
            const uint64_t l6 = (uint64_t)iq::iq3xxs_grid[qb[4]] | ((uint64_t)iq::iq3xxs_grid[qb[5]] << 32);
            const uint64_t l7 = (uint64_t)iq::iq3xxs_grid[qb[6]] | ((uint64_t)iq::iq3xxs_grid[qb[7]] << 32);
            const __m512i mag = _mm512_set_epi64(
                (long long)l7, (long long)l6, (long long)l5, (long long)l4,
                (long long)l3, (long long)l2, (long long)l1, (long long)l0);
            const __m512i sgn = _mm512_set_epi64(
                (long long)g_nc_sign_code.v[(aux1 >> 21) & 127u], (long long)g_nc_sign_code.v[(aux1 >> 14) & 127u],
                (long long)g_nc_sign_code.v[(aux1 >> 7) & 127u], (long long)g_nc_sign_code.v[aux1 & 127u],
                (long long)g_nc_sign_code.v[(aux0 >> 21) & 127u], (long long)g_nc_sign_code.v[(aux0 >> 14) & 127u],
                (long long)g_nc_sign_code.v[(aux0 >> 7) & 127u], (long long)g_nc_sign_code.v[aux0 & 127u]);
            const float db0 = d * (0.5f + (float)(aux0 >> 28)) * 0.5f;
            const float db1 = d * (0.5f + (float)(aux1 >> 28)) * 0.5f;
            const int abase = (sb << 3) + ib;
            #pragma unroll
            for (int m = 0; m < 16; ++m) if (m < nc) {
                const NcCpuActQ8_1* a = act_ptrs[m] + abase;
                const __m256i av0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a->qs));
                const __m256i av1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((a + 1)->qs));
                const __m512i av = nc_join256(av0, av1);
                const __m512i sv = nc_apply_sign512(av, sgn);
                #if defined(__AVX512VNNI__)
                const __m512i pr = _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, sv);
                #else
                __m512i pr = _mm512_maddubs_epi16(mag, sv);
                pr = _mm512_madd_epi16(pr, ones);
                #endif
                facc[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pr),
                                          nc_scale2x8(db0 * a->d, db1 * (a + 1)->d), facc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) if (m < nc) out_m[m] = nc_hsum16_ps(facc[m]);
}

void nc_mxfp4blk_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                           int cnt, int K, float* out_m) noexcept {
    const int nc = cnt > 16 ? 16 : cnt;
    __m512 facc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) facc[i] = _mm512_setzero_ps();
    const int nb = K >> 5;
    const __m128i lut16 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i m8 = _mm_set1_epi8(8);
    const __m128i one = _mm_set1_epi8(1);
    const __m512i ones = _mm512_set1_epi16(1);
    for (int b = 0; b < nb; b += 2) {
        const uint8_t* p0 = row + (size_t)b * 17u;
        const uint8_t* p1 = p0 + 17u;
        const __m128i n0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 1));
        const __m128i n1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 1));
        const __m128i lo0 = _mm_and_si128(n0, m0f), hi0 = _mm_and_si128(_mm_srli_epi16(n0, 4), m0f);
        const __m128i lo1 = _mm_and_si128(n1, m0f), hi1 = _mm_and_si128(_mm_srli_epi16(n1, 4), m0f);
        const __m256i mag_lo = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(lut16, lo0)), _mm_shuffle_epi8(lut16, hi0), 1);
        const __m256i mag_hi = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(lut16, lo1)), _mm_shuffle_epi8(lut16, hi1), 1);
        const __m128i sg0lo = _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(lo0, m8), m8), one);
        const __m128i sg0hi = _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(hi0, m8), m8), one);
        const __m128i sg1lo = _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(lo1, m8), m8), one);
        const __m128i sg1hi = _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(hi1, m8), m8), one);
        const __m256i sgn_lo = _mm256_inserti128_si256(_mm256_castsi128_si256(sg0lo), sg0hi, 1);
        const __m256i sgn_hi = _mm256_inserti128_si256(_mm256_castsi128_si256(sg1lo), sg1hi, 1);
        const __m512i mag = nc_join256(mag_lo, mag_hi);
        const __m512i sgn = nc_join256(sgn_lo, sgn_hi);
        const float w0 = 0.5f * g_e8m0_table.v[p0[0]];
        const float w1 = 0.5f * g_e8m0_table.v[p1[0]];
        #pragma unroll
        for (int m = 0; m < 16; ++m) if (m < nc) {
            const NcCpuActQ8_1* a = act_ptrs[m] + b;
            const __m256i av0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a->qs));
            const __m256i av1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>((a + 1)->qs));
            const __m512i av = nc_join256(av0, av1);
            const __m512i sv = nc_apply_sign512(av, sgn);
            #if defined(__AVX512VNNI__)
            const __m512i pr = _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, sv);
            #else
            __m512i pr = _mm512_maddubs_epi16(mag, sv);
            pr = _mm512_madd_epi16(pr, ones);
            #endif
            facc[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(pr),
                                      nc_scale2x8(w0 * a->d, w1 * (a + 1)->d), facc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) if (m < nc) out_m[m] = nc_hsum16_ps(facc[m]);
}

}  // namespace strata::nemochonk

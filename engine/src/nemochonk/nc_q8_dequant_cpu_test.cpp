// CPU-only bit-exactness and address-mapping test for the Q8_0 -> BF16 fast dequant kernel.
// Mirrors k_dequant_q8_0 (old) and k_dequant_q8_0_bf16_fast (NC_Q8_DEQUANT_FAST=1) from
// nc_kquant_kernels.cu without touching a GPU, and compares every output BF16 bit.
//
// Build/run:
//   g++ -O2 -std=c++17 -Wall -Wextra -o /tmp/nc_q8_dequant_cpu_test nc_q8_dequant_cpu_test.cpp
//   /tmp/nc_q8_dequant_cpu_test

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static inline uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Same software BF16 RNE path used by kq_f32_to_bf16 on HIP (__CUDA_ARCH__ undefined) and
// kq_f32_to_bf16_bits in the fast kernel; on CUDA sm_80+ both call __float2bfloat16.
static inline uint16_t f32_to_bf16_bits(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

// IEEE binary16 -> binary32 (finite values; finite half scales are what Q8_0 weights carry).
static inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Original kernel: 1 warp per block, 1 int8 / lane, 1 2-byte store / lane.
static void old_dequant(const uint8_t* src, int64_t nb, std::vector<uint16_t>& dst) {
    dst.assign(static_cast<size_t>(nb) * 32, 0);
    for (int64_t b = 0; b < nb; ++b) {
        const float d = f16_to_f32(rd16(src + b * 34));
        for (int lane = 0; lane < 32; ++lane) {
            const int8_t q = static_cast<int8_t>(src[b * 34 + 2 + lane]);
            dst[static_cast<size_t>(b * 32 + lane)] = f32_to_bf16_bits(d * static_cast<float>(q));
        }
    }
}

// Fast kernel simulation: 8 elements / lane, 8 blocks / warp, grid-stride over groups.
static void new_dequant(const uint8_t* src, int64_t nb, int grid,
                        std::vector<uint16_t>& dst, std::vector<uint8_t>& written) {
    dst.assign(static_cast<size_t>(nb) * 32, 0xBEEF);
    written.assign(static_cast<size_t>(nb) * 32, 0);
    const int64_t groups = (nb + 7) >> 3;
    const int64_t total_warps = static_cast<int64_t>(grid) * 4;
    for (int64_t blockIdx = 0; blockIdx < grid; ++blockIdx) {
        for (int tid = 0; tid < 128; ++tid) {
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int b_in_group = lane >> 2;
            const int qoff = (lane & 3) * 8;
            for (int64_t g = blockIdx * 4 + warp; g < groups; g += total_warps) {
                const int64_t b = (g << 3) + b_in_group;
                if (b >= nb) continue;
                const uint8_t* p = src + b * 34;
                if ((reinterpret_cast<uintptr_t>(p) & 1u) != 0 ||
                    (reinterpret_cast<uintptr_t>(p + 2 + qoff) & 1u) != 0) {
                    std::fprintf(stderr, "FAIL: unaligned 2-byte load address\n");
                    std::exit(2);
                }
                const float d = f16_to_f32(rd16(p));
                const uint32_t u0 = rd16(p + 2 + qoff + 0);
                const uint32_t u1 = rd16(p + 2 + qoff + 2);
                const uint32_t u2 = rd16(p + 2 + qoff + 4);
                const uint32_t u3 = rd16(p + 2 + qoff + 6);
                const float v0 = d * static_cast<float>(
                    static_cast<int>((u0 & 0xFFu) ^ 0x80u) - 0x80);
                const float v1 = d * static_cast<float>(
                    static_cast<int>(((u0 >> 8) & 0xFFu) ^ 0x80u) - 0x80);
                const float v2 = d * static_cast<float>(
                    static_cast<int>((u1 & 0xFFu) ^ 0x80u) - 0x80);
                const float v3 = d * static_cast<float>(
                    static_cast<int>(((u1 >> 8) & 0xFFu) ^ 0x80u) - 0x80);
                const float v4 = d * static_cast<float>(
                    static_cast<int>((u2 & 0xFFu) ^ 0x80u) - 0x80);
                const float v5 = d * static_cast<float>(
                    static_cast<int>(((u2 >> 8) & 0xFFu) ^ 0x80u) - 0x80);
                const float v6 = d * static_cast<float>(
                    static_cast<int>((u3 & 0xFFu) ^ 0x80u) - 0x80);
                const float v7 = d * static_cast<float>(
                    static_cast<int>(((u3 >> 8) & 0xFFu) ^ 0x80u) - 0x80);
                // Same packing order as the kernel's uint4 store (little-endian).
                const uint16_t h[8] = {
                    f32_to_bf16_bits(v0), f32_to_bf16_bits(v1),
                    f32_to_bf16_bits(v2), f32_to_bf16_bits(v3),
                    f32_to_bf16_bits(v4), f32_to_bf16_bits(v5),
                    f32_to_bf16_bits(v6), f32_to_bf16_bits(v7),
                };
                const size_t base = static_cast<size_t>(b * 32 + qoff);
                for (int k = 0; k < 8; ++k) {
                    dst[base + static_cast<size_t>(k)] = h[k];
                    written[base + static_cast<size_t>(k)]++;
                }
            }
        }
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return static_cast<uint32_t>((z ^ (z >> 31)) >> 16);
    }
};

static void fill_src(std::vector<uint8_t>& storage, uint8_t* src, int64_t nb, Rng& rng) {
    static const uint16_t edge_scales[] = {
        0x0000u, 0x8000u, 0x0001u, 0x7BFFu, 0xFBFFu, 0x3C00u, 0xBC00u,
    };
    for (int64_t b = 0; b < nb; ++b) {
        uint16_t scale;
        if (b < static_cast<int64_t>(sizeof(edge_scales) / sizeof(edge_scales[0]))) {
            scale = edge_scales[b];
        } else {
            const uint32_t sign = (rng.next() & 1u) << 15;
            const uint32_t exp = rng.next() % 31u;   // 0..30: finite halves (incl. subnormal)
            const uint32_t mant = rng.next() & 0x3FFu;
            scale = static_cast<uint16_t>(sign | (exp << 10) | mant);
        }
        std::memcpy(src + b * 34, &scale, 2);
        for (int i = 0; i < 32; ++i) {
            // First 8 blocks walk all 256 byte values so every int8 is exercised.
            src[b * 34 + 2 + i] = (b < 8)
                ? static_cast<uint8_t>((b * 32 + i) & 0xFF)
                : static_cast<uint8_t>(rng.next() & 0xFFu);
        }
    }
    (void)storage;
}

static int run_case(int64_t nb, int64_t total_extra, size_t align_off, uint64_t seed) {
    const int64_t total_elems = nb * 32 + total_extra;
    Rng rng(seed);
    std::vector<uint8_t> storage(static_cast<size_t>(nb * 34 + 16), 0xA5);
    uint8_t* src = storage.data() + align_off;
    fill_src(storage, src, nb, rng);
    const int64_t nb_launch = total_elems / 32;   // launch_dequant_t floor behavior
    if (nb_launch != nb) {
        std::fprintf(stderr, "internal: nb mismatch\n");
        return 2;
    }

    std::vector<uint16_t> ref;
    old_dequant(src, nb, ref);

    const int64_t groups = (nb + 7) >> 3;
    const int64_t natural64 = (groups + 3) / 4;
    const int natural = static_cast<int>(natural64 > 8192 ? 8192 : natural64);
    int grids[4] = {1, 2, natural, natural * 2 + 1};
    int ngrid = 4;
    if (natural == 1) { grids[2] = 1; grids[3] = 3; }
    if (natural > 1) grids[1] = (natural > 2) ? 3 : 2;

    for (int gi = 0; gi < ngrid; ++gi) {
        const int grid = grids[gi] > 0 ? grids[gi] : 1;
        std::vector<uint16_t> got;
        std::vector<uint8_t> written;
        new_dequant(src, nb, grid, got, written);

        int64_t mismatches = 0;
        int64_t bad_cover = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (got[i] != ref[i]) {
                if (mismatches < 5) {
                    std::fprintf(stderr,
                                 "MISMATCH nb=%lld grid=%d idx=%zu old=%04x new=%04x\n",
                                 (long long)nb, grid, i, (unsigned)ref[i], (unsigned)got[i]);
                }
                ++mismatches;
            }
            if (written[i] != 1) ++bad_cover;
        }
        if (mismatches != 0 || bad_cover != 0) {
            std::fprintf(stderr, "FAIL nb=%lld extra=%lld align=%zu grid=%d mismatches=%lld bad_cover=%lld\n",
                         (long long)nb, (long long)total_extra, align_off, grid,
                         (long long)mismatches, (long long)bad_cover);
            return 1;
        }
    }
    return 0;
}

}  // namespace

int main() {
    static const int64_t nbs[] = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 24, 25,
        31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000, 4097,
    };
    int cases = 0;
    for (int64_t nb : nbs) {
        for (int64_t extra : {int64_t(0), int64_t(7), int64_t(31)}) {
            for (size_t align : {size_t(0), size_t(2)}) {
                const int rc = run_case(nb, extra, align,
                                        0xC0FFEEull + static_cast<uint64_t>(nb) * 131 +
                                        static_cast<uint64_t>(extra) * 7 + align);
                if (rc != 0) return rc;
                ++cases;
            }
        }
    }
    std::printf("PASS: %d cases (nb=1..4097, tail elements, 2-byte-aligned src offsets, "
                "grid-stride 1/multi/natural/oversubscribed), old vs new bit-exact, "
                "coverage exactly once\n", cases);
    return 0;
}

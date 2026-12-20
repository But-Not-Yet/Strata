// engine/src/nemochonk/nc_hip_wmma.inc - AMD RDNA3/RDNA3.5/RDNA4 (gfx11/gfx12) f16 WMMA paths for the native NemoChonk engine.
//
// Included by nc_kernels.cu. The fragment layouts and kernel shape follow the verified ncx blueprint
// (ncx/ncx_expert_grouped_hip.inc and ncx/ncx_hip_gemm.cuh):
//   gfx11: A/B fragments are 16 halves per lane (lanes 16..31 repeat lanes 0..15), k = 0..15 natural order;
//          C holds 8 floats, token m = 2*i + lane/16, column lane%16.
//   gfx12: A/B fragments are 8 halves per lane, row/column lane%16, k = 8*(lane/16)..+7;
//          C holds 8 floats, token m = 8*(lane/16) + i, column lane%16.
// Weights are OCP MXFP4 E2M1 nibbles with one UE8M0 scale per 32 weights (the layout of the nc_* MXFP4 experts); each lane
// decodes its weight row's 16-k chunk to f16 at load time, the activation tiles are converted to f16 in shared memory, and
// the 16x16x16 WMMA accumulates in f32. CUDA builds keep the native nvcuda::wmma kernels untouched.
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
#define NC_HIP_WMMA_DEV 1

typedef _Float16 ncww_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 ncww_h16 __attribute__((ext_vector_type(16)));
typedef float    ncww_f8 __attribute__((ext_vector_type(8)));

#if defined(__GFX12__)
typedef ncww_h8 ncww_frag;
__device__ __forceinline__ ncww_f8 ncww_wmma(const ncww_frag& a, const ncww_frag& b, const ncww_f8& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ int ncww_tok(int i, int h) { return 8 * h + i; }
#else
typedef ncww_h16 ncww_frag;
__device__ __forceinline__ ncww_f8 ncww_wmma(const ncww_frag& a, const ncww_frag& b, const ncww_f8& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ int ncww_tok(int i, int h) { return 2 * i + h; }
#endif

// A or B fragment (row-major f16 matrix in shared memory): lane supplies row m = lane % 16, k = k0 .. k0 + 15 (gfx11)
// or k = k0 + 8*hh .. +7 (gfx12). B uses the same row-major load because its rows are the key / weight-row columns.
__device__ __forceinline__ ncww_frag ncww_load_frag(const _Float16* xs, int stride, int m, int k0, int hh) {
#if defined(__GFX12__)
    return *reinterpret_cast<const ncww_h8*>(xs + m * stride + k0 + 8 * hh);
#else
    (void)hh;
    const ncww_h8 lo = *reinterpret_cast<const ncww_h8*>(xs + m * stride + k0);
    const ncww_h8 hi = *reinterpret_cast<const ncww_h8*>(xs + m * stride + k0 + 8);
    ncww_frag f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { f[j] = lo[j]; f[8 + j] = hi[j]; }
    return f;
#endif
}

// Decode 8 MXFP4 nibbles (one uint32, nibble j at 4*j) into f16 slots [off, off+8) of a fragment.
__device__ __forceinline__ void ncww_decode8(ncww_frag& b, int off, uint32_t p, float sc_half) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float wv = d_e2m1_2x_reg(p >> (4 * j)) * sc_half;
        b[off + j] = (_Float16)fminf(fmaxf(wv, -65504.0f), 65504.0f);
    }
}

// 8 BF16 values packed in uint4 (low half first) -> 8 f16 halves.
// Clamp to the finite f16 range so a large BF16 activation cannot turn into Inf/NaN in the WMMA path.
__device__ __forceinline__ _Float16 ncww_f32_to_h8_clamped(float x) {
    return (_Float16)fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__device__ __forceinline__ ncww_h8 ncww_bf16x8_to_h8(uint4 v) {
    const float2 p0 = nc_bf162_to_f32x2_dev(v.x);
    const float2 p1 = nc_bf162_to_f32x2_dev(v.y);
    const float2 p2 = nc_bf162_to_f32x2_dev(v.z);
    const float2 p3 = nc_bf162_to_f32x2_dev(v.w);
    ncww_h8 h;
    h[0] = ncww_f32_to_h8_clamped(p0.x); h[1] = ncww_f32_to_h8_clamped(p0.y);
    h[2] = ncww_f32_to_h8_clamped(p1.x); h[3] = ncww_f32_to_h8_clamped(p1.y);
    h[4] = ncww_f32_to_h8_clamped(p2.x); h[5] = ncww_f32_to_h8_clamped(p2.y);
    h[6] = ncww_f32_to_h8_clamped(p3.x); h[7] = ncww_f32_to_h8_clamped(p3.y);
    return h;
}
#endif  // NC_HIP_WMMA_DEV

// ----------------------------------------------------------------------------
// Grouped MXFP4 experts: W1 (inter_dim x latent_dim), up to 16 tokens per WMMA tile.
// Grid (ceil(inter_dim / 128), n_groups), 256 threads = 8 warps, a warp owns 16 weight rows.
// Block shared activation tile: 16 tokens x 256 k, so K may be any multiple of 32.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_mxfp4_w1_hip_wmma(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if defined(NC_HIP_WMMA_DEV)
    constexpr int KT = 256;
    constexpr int XS = KT + 8;  // halves per activation row; rows stay 16-byte aligned
    constexpr int MT = 16;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = lane & 15;
    const int hh = lane >> 4;
    const int row = blockIdx.x * 128 + warp * 16 + n;
    const bool live = row < inter_dim;
    const int K = latent_dim;
    const int n_scale = K >> 5;
    const uint8_t* wrow = grp.w1_packed + (int64_t)(live ? row : 0) * (K >> 1);
    const uint8_t* srow = grp.w1_scale + (int64_t)(live ? row : 0) * n_scale;

    __shared__ __align__(16) _Float16 xs[MT * XS];
    __shared__ int32_t s_toks[MT];

    for (int t0 = 0; t0 < cnt; t0 += MT) {
        const int tc = (cnt - t0 < MT) ? (cnt - t0) : MT;
        if (threadIdx.x < tc) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + t0 + threadIdx.x];
        __syncthreads();

        ncww_f8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int kt = 0; kt < K; kt += KT) {
            for (int idx = threadIdx.x; idx < MT * (KT / 8); idx += 256) {
                const int m = idx >> 5;              // 0..15 token row
                const int c8 = idx & (KT / 8 - 1);   // 8-half chunk inside the 256-k tile
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                const int kk = kt + c8 * 8;
                if (m < tc && kk < K) {
                    v = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * K + kk));
                }
                *reinterpret_cast<ncww_h8*>(&xs[m * XS + c8 * 8]) = ncww_bf16x8_to_h8(v);
            }
            __syncthreads();

            #pragma unroll 1
            for (int tt = 0; tt < KT / 16; ++tt) {
                const int k0 = kt + tt * 16;
                if (k0 >= K) break;
                ncww_frag b;
                if (live) {
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(srow + (k0 >> 5)));
#if defined(__GFX12__)
                    const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(wrow + (k0 >> 1) + 4 * hh));
                    ncww_decode8(b, 0, p, sc_half);
#else
                    const uint2 p2 = __ldg(reinterpret_cast<const uint2*>(wrow + (k0 >> 1)));
                    ncww_decode8(b, 0, p2.x, sc_half);
                    ncww_decode8(b, 8, p2.y, sc_half);
#endif
                } else {
#if defined(__GFX12__)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) b[i] = (_Float16)0;
#else
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) b[i] = (_Float16)0;
#endif
                }
                const ncww_frag a = ncww_load_frag(xs, XS, n, tt * 16, hh);
                acc = ncww_wmma(a, b, acc);
            }
            __syncthreads();
        }

        if (live) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = ncww_tok(i, hh);
                if (m < tc) {
                    inter_out[(int64_t)(grp.tok_offset + t0 + m) * inter_dim + row] =
                        nc_f32_to_bf16_dev(d_clamped_relu2(acc[i], clamp_scale, inv_clamp));
                }
            }
        }
        __syncthreads();
    }
#else
    (void)latent_in; (void)groups; (void)group_tok_ids; (void)inter_out;
    (void)inter_dim; (void)latent_dim; (void)clamp_scale; (void)inv_clamp;
#endif
}

// ----------------------------------------------------------------------------
// Grouped MXFP4 experts: W2 (latent_dim x inter_dim), up to 16 tokens per WMMA tile.
// Grid (ceil(latent_dim / 128), n_groups), 256 threads = 8 warps, a warp owns 16 weight rows.
// Reads the task-indexed inter_scratch, accumulates into latent_accum[original token] with atomicAdd.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_mxfp4_w2_hip_wmma(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if defined(NC_HIP_WMMA_DEV)
    constexpr int KT = 256;
    constexpr int XS = KT + 8;
    constexpr int MT = 16;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = lane & 15;
    const int hh = lane >> 4;
    const int row = blockIdx.x * 128 + warp * 16 + n;
    const bool live = row < latent_dim;
    const int K = inter_dim;
    const int n_scale = K >> 5;
    const uint8_t* wrow = grp.w2_packed + (int64_t)(live ? row : 0) * (K >> 1);
    const uint8_t* srow = grp.w2_scale + (int64_t)(live ? row : 0) * n_scale;

    __shared__ __align__(16) _Float16 xs[MT * XS];
    __shared__ int32_t s_toks[MT];
    __shared__ float s_wts[MT];

    for (int t0 = 0; t0 < cnt; t0 += MT) {
        const int tc = (cnt - t0 < MT) ? (cnt - t0) : MT;
        if (threadIdx.x < tc) {
            s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + t0 + threadIdx.x];
            s_wts[threadIdx.x]  = group_weights[grp.tok_offset + t0 + threadIdx.x];
        }
        __syncthreads();

        ncww_f8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int kt = 0; kt < K; kt += KT) {
            for (int idx = threadIdx.x; idx < MT * (KT / 8); idx += 256) {
                const int m = idx >> 5;
                const int c8 = idx & (KT / 8 - 1);
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                const int kk = kt + c8 * 8;
                if (m < tc && kk < K) {
                    v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + m) * K + kk));
                }
                *reinterpret_cast<ncww_h8*>(&xs[m * XS + c8 * 8]) = ncww_bf16x8_to_h8(v);
            }
            __syncthreads();

            #pragma unroll 1
            for (int tt = 0; tt < KT / 16; ++tt) {
                const int k0 = kt + tt * 16;
                if (k0 >= K) break;
                ncww_frag b;
                if (live) {
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(srow + (k0 >> 5)));
#if defined(__GFX12__)
                    const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(wrow + (k0 >> 1) + 4 * hh));
                    ncww_decode8(b, 0, p, sc_half);
#else
                    const uint2 p2 = __ldg(reinterpret_cast<const uint2*>(wrow + (k0 >> 1)));
                    ncww_decode8(b, 0, p2.x, sc_half);
                    ncww_decode8(b, 8, p2.y, sc_half);
#endif
                } else {
#if defined(__GFX12__)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) b[i] = (_Float16)0;
#else
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) b[i] = (_Float16)0;
#endif
                }
                const ncww_frag a = ncww_load_frag(xs, XS, n, tt * 16, hh);
                acc = ncww_wmma(a, b, acc);
            }
            __syncthreads();
        }

        if (live) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = ncww_tok(i, hh);
                if (m < tc) {
                    atomicAdd(&latent_accum[(int64_t)s_toks[m] * latent_dim + row], s_wts[m] * acc[i]);
                }
            }
        }
        __syncthreads();
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim;
#endif
}

// ----------------------------------------------------------------------------
// Grouped MXFP4 experts: W1 (inter_dim x latent_dim), up to 32 tokens per weight pass (opt-in
// NC_HIP_WMMA_GROUPED32=1). Same grid/thread layout as k_mxfp4_w1_hip_wmma: 256 threads = 8 warps,
// a warp owns 16 weight rows. Each warp decodes each 16-k weight fragment (B) ONCE and feeds two
// 16-token activation fragments (xs rows 0..15 and 16..31) into separate f32 accumulators, so the
// weight tile is reused across 32 tokens. Per-token k order (tt loop, f32 WMMA accumulation) and
// the clamped_relu2 output clamp are unchanged, so W1 output matches the 16-token path per token.
// SMEM = xs 32*264 f16 (16896 B) + s_toks 32*4 B = 17024 B.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_mxfp4_w1_hip_wmma_g32(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if defined(NC_HIP_WMMA_DEV)
    constexpr int KT = 256;
    constexpr int XS = KT + 8;  // halves per activation row; rows stay 16-byte aligned
    constexpr int MT = 32;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    const int tc0 = (cnt < 16) ? cnt : 16;
    const int tc1 = (cnt > 16) ? ((cnt - 16 < 16) ? (cnt - 16) : 16) : 0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = lane & 15;
    const int hh = lane >> 4;
    const int row = blockIdx.x * 128 + warp * 16 + n;
    const bool live = row < inter_dim;
    const int K = latent_dim;
    const int n_scale = K >> 5;
    const uint8_t* wrow = grp.w1_packed + (int64_t)(live ? row : 0) * (K >> 1);
    const uint8_t* srow = grp.w1_scale + (int64_t)(live ? row : 0) * n_scale;

    __shared__ __align__(16) _Float16 xs[MT * XS];
    __shared__ int32_t s_toks[MT];

    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();

    ncww_f8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    ncww_f8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int kt = 0; kt < K; kt += KT) {
        for (int idx = threadIdx.x; idx < MT * (KT / 8); idx += 256) {
            const int m = idx >> 5;              // 0..31 token row
            const int c8 = idx & (KT / 8 - 1);   // 8-half chunk inside the 256-k tile
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            const int kk = kt + c8 * 8;
            if (m < cnt && kk < K) {
                v = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * K + kk));
            }
            *reinterpret_cast<ncww_h8*>(&xs[m * XS + c8 * 8]) = ncww_bf16x8_to_h8(v);
        }
        __syncthreads();

        #pragma unroll 1
        for (int tt = 0; tt < KT / 16; ++tt) {
            const int k0 = kt + tt * 16;
            if (k0 >= K) break;
            ncww_frag b;
            if (live) {
                const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(srow + (k0 >> 5)));
#if defined(__GFX12__)
                const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(wrow + (k0 >> 1) + 4 * hh));
                ncww_decode8(b, 0, p, sc_half);
#else
                const uint2 p2 = __ldg(reinterpret_cast<const uint2*>(wrow + (k0 >> 1)));
                ncww_decode8(b, 0, p2.x, sc_half);
                ncww_decode8(b, 8, p2.y, sc_half);
#endif
            } else {
#if defined(__GFX12__)
                #pragma unroll
                for (int i = 0; i < 8; ++i) b[i] = (_Float16)0;
#else
                #pragma unroll
                for (int i = 0; i < 16; ++i) b[i] = (_Float16)0;
#endif
            }
            const ncww_frag a0 = ncww_load_frag(xs, XS, n, tt * 16, hh);
            acc0 = ncww_wmma(a0, b, acc0);
            if (tc1 > 0) {
                const ncww_frag a1 = ncww_load_frag(xs, XS, 16 + n, tt * 16, hh);
                acc1 = ncww_wmma(a1, b, acc1);
            }
        }
        __syncthreads();
    }

    if (live) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = ncww_tok(i, hh);
            if (m < tc0) {
                inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(acc0[i], clamp_scale, inv_clamp));
            }
            if (m < tc1) {
                inter_out[(int64_t)(grp.tok_offset + 16 + m) * inter_dim + row] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(acc1[i], clamp_scale, inv_clamp));
            }
        }
    }
#else
    (void)latent_in; (void)groups; (void)group_tok_ids; (void)inter_out;
    (void)inter_dim; (void)latent_dim; (void)clamp_scale; (void)inv_clamp;
#endif
}

// ----------------------------------------------------------------------------
// Grouped MXFP4 experts: W2 (latent_dim x inter_dim), up to 32 tokens per weight pass (opt-in
// NC_HIP_WMMA_GROUPED32=1). Same dual-accumulator fragment reuse as k_mxfp4_w1_hip_wmma_g32;
// reads the task-indexed inter_scratch and accumulates into latent_accum[original token] with
// atomicAdd, using the same per-token weight multiply and f32 accumulation order as the 16-token
// path (no summation order change inside a token).
// SMEM = xs 32*264 f16 (16896 B) + s_toks 32*4 B + s_wts 32*4 B = 17152 B.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_mxfp4_w2_hip_wmma_g32(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if defined(NC_HIP_WMMA_DEV)
    constexpr int KT = 256;
    constexpr int XS = KT + 8;
    constexpr int MT = 32;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    const int tc0 = (cnt < 16) ? cnt : 16;
    const int tc1 = (cnt > 16) ? ((cnt - 16 < 16) ? (cnt - 16) : 16) : 0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = lane & 15;
    const int hh = lane >> 4;
    const int row = blockIdx.x * 128 + warp * 16 + n;
    const bool live = row < latent_dim;
    const int K = inter_dim;
    const int n_scale = K >> 5;
    const uint8_t* wrow = grp.w2_packed + (int64_t)(live ? row : 0) * (K >> 1);
    const uint8_t* srow = grp.w2_scale + (int64_t)(live ? row : 0) * n_scale;

    __shared__ __align__(16) _Float16 xs[MT * XS];
    __shared__ int32_t s_toks[MT];
    __shared__ float s_wts[MT];

    if (threadIdx.x < cnt) {
        s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
        s_wts[threadIdx.x]  = group_weights[grp.tok_offset + threadIdx.x];
    }
    __syncthreads();

    ncww_f8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    ncww_f8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int kt = 0; kt < K; kt += KT) {
        for (int idx = threadIdx.x; idx < MT * (KT / 8); idx += 256) {
            const int m = idx >> 5;
            const int c8 = idx & (KT / 8 - 1);
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            const int kk = kt + c8 * 8;
            if (m < cnt && kk < K) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    inter_in + (int64_t)(grp.tok_offset + m) * K + kk));
            }
            *reinterpret_cast<ncww_h8*>(&xs[m * XS + c8 * 8]) = ncww_bf16x8_to_h8(v);
        }
        __syncthreads();

        #pragma unroll 1
        for (int tt = 0; tt < KT / 16; ++tt) {
            const int k0 = kt + tt * 16;
            if (k0 >= K) break;
            ncww_frag b;
            if (live) {
                const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(srow + (k0 >> 5)));
#if defined(__GFX12__)
                const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(wrow + (k0 >> 1) + 4 * hh));
                ncww_decode8(b, 0, p, sc_half);
#else
                const uint2 p2 = __ldg(reinterpret_cast<const uint2*>(wrow + (k0 >> 1)));
                ncww_decode8(b, 0, p2.x, sc_half);
                ncww_decode8(b, 8, p2.y, sc_half);
#endif
            } else {
#if defined(__GFX12__)
                #pragma unroll
                for (int i = 0; i < 8; ++i) b[i] = (_Float16)0;
#else
                #pragma unroll
                for (int i = 0; i < 16; ++i) b[i] = (_Float16)0;
#endif
            }
            const ncww_frag a0 = ncww_load_frag(xs, XS, n, tt * 16, hh);
            acc0 = ncww_wmma(a0, b, acc0);
            if (tc1 > 0) {
                const ncww_frag a1 = ncww_load_frag(xs, XS, 16 + n, tt * 16, hh);
                acc1 = ncww_wmma(a1, b, acc1);
            }
        }
        __syncthreads();
    }

    if (live) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = ncww_tok(i, hh);
            if (m < tc0) {
                atomicAdd(&latent_accum[(int64_t)s_toks[m] * latent_dim + row], s_wts[m] * acc0[i]);
            }
            if (m < tc1) {
                atomicAdd(&latent_accum[(int64_t)s_toks[16 + m] * latent_dim + row], s_wts[16 + m] * acc1[i]);
            }
        }
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim;
#endif
}

// ----------------------------------------------------------------------------
// Grouped MXFP4 experts: W1 (inter_dim x latent_dim), up to 64 tokens per weight pass (opt-in
// NC_HIP_WMMA_GROUPED64=1). Same grid/thread layout as k_mxfp4_w1_hip_wmma: 256 threads = 8 warps,
// a warp owns 16 weight rows. Each warp decodes each 16-k weight fragment (B) ONCE and feeds up to
// four 16-token activation fragments (xs rows 0..15, 16..31, 32..47, 48..63) into separate f32
// accumulators. Empty 16-token batches are skipped with uniform (per-CTA) branches. Per-token k order
// (tt loop, f32 WMMA accumulation) and the clamped_relu2 output clamp are unchanged, so W1 output
// matches the 16/32-token paths per token.
// SMEM = xs 64*264 f16 (33792 B) + s_toks 64*4 B = 34048 B.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_mxfp4_w1_hip_wmma_g64(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if defined(NC_HIP_WMMA_DEV)
    constexpr int KT = 256;
    constexpr int XS = KT + 8;  // halves per activation row; rows stay 16-byte aligned
    constexpr int MT = 64;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    const int tc0 = (cnt < 16) ? cnt : 16;
    const int tc1 = (cnt > 16) ? ((cnt - 16 < 16) ? (cnt - 16) : 16) : 0;
    const int tc2 = (cnt > 32) ? ((cnt - 32 < 16) ? (cnt - 32) : 16) : 0;
    const int tc3 = (cnt > 48) ? ((cnt - 48 < 16) ? (cnt - 48) : 16) : 0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = lane & 15;
    const int hh = lane >> 4;
    const int row = blockIdx.x * 128 + warp * 16 + n;
    const bool live = row < inter_dim;
    const int K = latent_dim;
    const int n_scale = K >> 5;
    const uint8_t* wrow = grp.w1_packed + (int64_t)(live ? row : 0) * (K >> 1);
    const uint8_t* srow = grp.w1_scale + (int64_t)(live ? row : 0) * n_scale;

    __shared__ __align__(16) _Float16 xs[MT * XS];
    __shared__ int32_t s_toks[MT];

    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();

    ncww_f8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    ncww_f8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    ncww_f8 acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    ncww_f8 acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int kt = 0; kt < K; kt += KT) {
        for (int idx = threadIdx.x; idx < MT * (KT / 8); idx += 256) {
            const int m = idx >> 5;              // 0..63 token row
            const int c8 = idx & (KT / 8 - 1);   // 8-half chunk inside the 256-k tile
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            const int kk = kt + c8 * 8;
            if (m < cnt && kk < K) {
                v = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * K + kk));
            }
            *reinterpret_cast<ncww_h8*>(&xs[m * XS + c8 * 8]) = ncww_bf16x8_to_h8(v);
        }
        __syncthreads();

        #pragma unroll 1
        for (int tt = 0; tt < KT / 16; ++tt) {
            const int k0 = kt + tt * 16;
            if (k0 >= K) break;
            ncww_frag b;
            if (live) {
                const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(srow + (k0 >> 5)));
#if defined(__GFX12__)
                const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(wrow + (k0 >> 1) + 4 * hh));
                ncww_decode8(b, 0, p, sc_half);
#else
                const uint2 p2 = __ldg(reinterpret_cast<const uint2*>(wrow + (k0 >> 1)));
                ncww_decode8(b, 0, p2.x, sc_half);
                ncww_decode8(b, 8, p2.y, sc_half);
#endif
            } else {
#if defined(__GFX12__)
                #pragma unroll
                for (int i = 0; i < 8; ++i) b[i] = (_Float16)0;
#else
                #pragma unroll
                for (int i = 0; i < 16; ++i) b[i] = (_Float16)0;
#endif
            }
            const ncww_frag a0 = ncww_load_frag(xs, XS, n, tt * 16, hh);
            acc0 = ncww_wmma(a0, b, acc0);
            if (tc1 > 0) {
                const ncww_frag a1 = ncww_load_frag(xs, XS, 16 + n, tt * 16, hh);
                acc1 = ncww_wmma(a1, b, acc1);
            }
            if (tc2 > 0) {
                const ncww_frag a2 = ncww_load_frag(xs, XS, 32 + n, tt * 16, hh);
                acc2 = ncww_wmma(a2, b, acc2);
            }
            if (tc3 > 0) {
                const ncww_frag a3 = ncww_load_frag(xs, XS, 48 + n, tt * 16, hh);
                acc3 = ncww_wmma(a3, b, acc3);
            }
        }
        __syncthreads();
    }

    if (live) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = ncww_tok(i, hh);
            if (m < tc0) {
                inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(acc0[i], clamp_scale, inv_clamp));
            }
            if (m < tc1) {
                inter_out[(int64_t)(grp.tok_offset + 16 + m) * inter_dim + row] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(acc1[i], clamp_scale, inv_clamp));
            }
            if (m < tc2) {
                inter_out[(int64_t)(grp.tok_offset + 32 + m) * inter_dim + row] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(acc2[i], clamp_scale, inv_clamp));
            }
            if (m < tc3) {
                inter_out[(int64_t)(grp.tok_offset + 48 + m) * inter_dim + row] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(acc3[i], clamp_scale, inv_clamp));
            }
        }
    }
#else
    (void)latent_in; (void)groups; (void)group_tok_ids; (void)inter_out;
    (void)inter_dim; (void)latent_dim; (void)clamp_scale; (void)inv_clamp;
#endif
}

// ----------------------------------------------------------------------------
// Grouped MXFP4 experts: W2 (latent_dim x inter_dim), up to 64 tokens per weight pass (opt-in
// NC_HIP_WMMA_GROUPED64=1). Same quad-accumulator fragment reuse as k_mxfp4_w1_hip_wmma_g64;
// reads the task-indexed inter_scratch and accumulates into latent_accum[original token] with
// atomicAdd, using the same per-token weight multiply and f32 accumulation order as the 16/32-token
// paths (no summation order change inside a token).
// SMEM = xs 64*264 f16 (33792 B) + s_toks 64*4 B + s_wts 64*4 B = 34304 B.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_mxfp4_w2_hip_wmma_g64(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if defined(NC_HIP_WMMA_DEV)
    constexpr int KT = 256;
    constexpr int XS = KT + 8;
    constexpr int MT = 64;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    const int tc0 = (cnt < 16) ? cnt : 16;
    const int tc1 = (cnt > 16) ? ((cnt - 16 < 16) ? (cnt - 16) : 16) : 0;
    const int tc2 = (cnt > 32) ? ((cnt - 32 < 16) ? (cnt - 32) : 16) : 0;
    const int tc3 = (cnt > 48) ? ((cnt - 48 < 16) ? (cnt - 48) : 16) : 0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = lane & 15;
    const int hh = lane >> 4;
    const int row = blockIdx.x * 128 + warp * 16 + n;
    const bool live = row < latent_dim;
    const int K = inter_dim;
    const int n_scale = K >> 5;
    const uint8_t* wrow = grp.w2_packed + (int64_t)(live ? row : 0) * (K >> 1);
    const uint8_t* srow = grp.w2_scale + (int64_t)(live ? row : 0) * n_scale;

    __shared__ __align__(16) _Float16 xs[MT * XS];
    __shared__ int32_t s_toks[MT];
    __shared__ float s_wts[MT];

    if (threadIdx.x < cnt) {
        s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
        s_wts[threadIdx.x]  = group_weights[grp.tok_offset + threadIdx.x];
    }
    __syncthreads();

    ncww_f8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    ncww_f8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    ncww_f8 acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    ncww_f8 acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int kt = 0; kt < K; kt += KT) {
        for (int idx = threadIdx.x; idx < MT * (KT / 8); idx += 256) {
            const int m = idx >> 5;
            const int c8 = idx & (KT / 8 - 1);
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            const int kk = kt + c8 * 8;
            if (m < cnt && kk < K) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    inter_in + (int64_t)(grp.tok_offset + m) * K + kk));
            }
            *reinterpret_cast<ncww_h8*>(&xs[m * XS + c8 * 8]) = ncww_bf16x8_to_h8(v);
        }
        __syncthreads();

        #pragma unroll 1
        for (int tt = 0; tt < KT / 16; ++tt) {
            const int k0 = kt + tt * 16;
            if (k0 >= K) break;
            ncww_frag b;
            if (live) {
                const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(srow + (k0 >> 5)));
#if defined(__GFX12__)
                const uint32_t p = __ldg(reinterpret_cast<const uint32_t*>(wrow + (k0 >> 1) + 4 * hh));
                ncww_decode8(b, 0, p, sc_half);
#else
                const uint2 p2 = __ldg(reinterpret_cast<const uint2*>(wrow + (k0 >> 1)));
                ncww_decode8(b, 0, p2.x, sc_half);
                ncww_decode8(b, 8, p2.y, sc_half);
#endif
            } else {
#if defined(__GFX12__)
                #pragma unroll
                for (int i = 0; i < 8; ++i) b[i] = (_Float16)0;
#else
                #pragma unroll
                for (int i = 0; i < 16; ++i) b[i] = (_Float16)0;
#endif
            }
            const ncww_frag a0 = ncww_load_frag(xs, XS, n, tt * 16, hh);
            acc0 = ncww_wmma(a0, b, acc0);
            if (tc1 > 0) {
                const ncww_frag a1 = ncww_load_frag(xs, XS, 16 + n, tt * 16, hh);
                acc1 = ncww_wmma(a1, b, acc1);
            }
            if (tc2 > 0) {
                const ncww_frag a2 = ncww_load_frag(xs, XS, 32 + n, tt * 16, hh);
                acc2 = ncww_wmma(a2, b, acc2);
            }
            if (tc3 > 0) {
                const ncww_frag a3 = ncww_load_frag(xs, XS, 48 + n, tt * 16, hh);
                acc3 = ncww_wmma(a3, b, acc3);
            }
        }
        __syncthreads();
    }

    if (live) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = ncww_tok(i, hh);
            if (m < tc0) {
                atomicAdd(&latent_accum[(int64_t)s_toks[m] * latent_dim + row], s_wts[m] * acc0[i]);
            }
            if (m < tc1) {
                atomicAdd(&latent_accum[(int64_t)s_toks[16 + m] * latent_dim + row], s_wts[16 + m] * acc1[i]);
            }
            if (m < tc2) {
                atomicAdd(&latent_accum[(int64_t)s_toks[32 + m] * latent_dim + row], s_wts[32 + m] * acc2[i]);
            }
            if (m < tc3) {
                atomicAdd(&latent_accum[(int64_t)s_toks[48 + m] * latent_dim + row], s_wts[48 + m] * acc3[i]);
            }
        }
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim;
#endif
}

// ----------------------------------------------------------------------------
// DSA Lightning Indexer prefill scorer, HIP f16 WMMA: 32 query tokens x 32 keys per CTA, 64 threads (2 warps).
// Loads each 32-key tile of idx_k_cache ONCE for all query tokens and all indexer heads; Q is converted to f16 per head.
// Writes the same score layout as k_dsa_indexer_scores_vec / k_dsa_indexer_scores_tc so k_dsa_radix_topk is unchanged.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(64, 4)
k_dsa_indexer_scores_hip_wmma(const __nv_bfloat16* __restrict__ q_idx,
                              const __nv_bfloat16* __restrict__ w_idx,
                              const __nv_bfloat16* __restrict__ idx_k_cache,
                              float* __restrict__ scores,
                              int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if defined(NC_HIP_WMMA_DEV)
    constexpr int MT = 32;
    constexpr int JT = 32;
    const int j0 = blockIdx.x * JT;
    const int t0 = blockIdx.y * MT;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = lane & 15;
    const int hh = lane >> 4;
    const int tc = min(MT, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int max_kv = pos_start + T;
    const int jc = min(JT, max_kv - j0);

    __shared__ __align__(16) _Float16 s_Q[MT][128];
    __shared__ __align__(16) _Float16 s_K[JT][128];
    __shared__ float s_W[MT][8];
    __shared__ float s_tot[MT][JT];

    for (int idx = tid; idx < MT * JT; idx += 64) s_tot[idx >> 5][idx & 31] = 0.0f;
    if (tid < MT) {
        for (int h = 0; h < idx_heads; ++h) {
            s_W[tid][h] = (tid < tc)
                ? (nc_bf16_to_f32_dev(w_idx[(int64_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }
    for (int idx = tid; idx < JT * 16; idx += 64) {
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (jr < jc) {
            v = __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)(j0 + jr) * 128) + (idx & 15));
        }
        *reinterpret_cast<ncww_h8*>(&s_K[jr][kc]) = ncww_bf16x8_to_h8(v);
    }
    __syncthreads();

    const int q_base = wid * 16;
    for (int h = 0; h < idx_heads; ++h) {
        for (int idx = tid; idx < MT * 16; idx += 64) {
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (qr < tc) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    q_idx + ((int64_t)(t0 + qr) * idx_heads + h) * 128) + (idx & 15));
            }
            *reinterpret_cast<ncww_h8*>(&s_Q[qr][kc]) = ncww_bf16x8_to_h8(v);
        }
        __syncthreads();

        ncww_f8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        ncww_f8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const ncww_frag a = ncww_load_frag(&s_Q[0][0], 128, q_base + n, k0, hh);
            const ncww_frag b0 = ncww_load_frag(&s_K[0][0], 128, n, k0, hh);
            const ncww_frag b1 = ncww_load_frag(&s_K[0][0], 128, 16 + n, k0, hh);
            acc0 = ncww_wmma(a, b0, acc0);
            acc1 = ncww_wmma(a, b1, acc1);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qrow = q_base + ncww_tok(i, hh);
            if (qrow < tc) {
                const float wf = s_W[qrow][h];
                s_tot[qrow][n]      = fmaf(wf, fmaxf(0.0f, acc0[i]), s_tot[qrow][n]);
                s_tot[qrow][16 + n] = fmaf(wf, fmaxf(0.0f, acc1[i]), s_tot[qrow][16 + n]);
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < MT * JT; idx += 64) {
        const int qr = idx >> 5;
        const int jr = idx & 31;
        if (qr < tc && (j0 + jr) <= (pos_start + t0 + qr)) {
            scores[(int64_t)(t0 + qr) * score_stride + (j0 + jr)] = s_tot[qr][jr];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

// ----------------------------------------------------------------------------
// DSA Lightning Indexer prefill scorer v2 (opt-in, NC_HIP_DSA_WMMA_V2=1):
// One CTA owns a 32-query-token tile (grid.y) and a strided slice of the 32-key tiles (grid.x = splits).
// The 32x128 f16 Q tile for all indexer heads stays resident in SMEM for the whole key loop, so Q is
// loaded from global and converted to f16 once per CTA instead of once per key tile.
// 128 threads = 4 warps; each warp computes one 16x16 quadrant (16 query rows x 16 keys) with the same
// ncww_load_frag/ncww_wmma helpers as v1. Per-lane weighted head sums stay in registers across heads.
// SMEM = idx_heads*32*128*2 (s_Q) + 32*128*2 (s_K) + 32*8*4 (s_W) = 41984 B at idx_heads=4.
// Callers gate idx_heads <= 4 so the dynamic SMEM stays below the 48 KiB default workgroup limit.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 2)
k_dsa_indexer_scores_hip_wmma_v2(const __nv_bfloat16* __restrict__ q_idx,
                                 const __nv_bfloat16* __restrict__ w_idx,
                                 const __nv_bfloat16* __restrict__ idx_k_cache,
                                 float* __restrict__ scores,
                                 int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if defined(NC_HIP_WMMA_DEV)
    constexpr int MT = 32;
    constexpr int JT = 32;
    constexpr int DIM = 128;
    const int t0 = blockIdx.y * MT;
    const int tc = min(MT, T - t0);
    if (tc <= 0) return;
    const int q_last = pos_start + t0 + tc - 1;
    const int n_kt = q_last / JT + 1;  // 32-key tiles intersecting this query tile's causal range
    if ((int)blockIdx.x >= n_kt) return;

    const int tid = threadIdx.x;        // 0..127
    const int wid = tid >> 5;           // 0..3
    const int lane = tid & 31;
    const int n = lane & 15;
    const int hh = lane >> 4;
    const int q_base = (wid & 1) * 16;  // warps 0/2 -> query rows 0..15, warps 1/3 -> 16..31
    const int k_base = (wid >> 1) * 16; // warps 0/1 -> keys 0..15, warps 2/3 -> 16..31
    const int max_kv = pos_start + T;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    _Float16* s_Q = reinterpret_cast<_Float16*>(smem_raw);             // [idx_heads][MT][DIM]
    _Float16* s_K = s_Q + (size_t)idx_heads * MT * DIM;                // [JT][DIM]
    float* s_W = reinterpret_cast<float*>(s_K + (size_t)JT * DIM);     // [MT][8]

    // Load and convert Q for all heads once; zero rows beyond tc.
    const int n_qvec = idx_heads * MT * 16;
    for (int idx = tid; idx < n_qvec; idx += 128) {
        const int h = idx / (MT * 16);
        const int rem = idx - h * (MT * 16);
        const int qr = rem >> 4;
        const int v = rem & 15;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (qr < tc) {
            qv = __ldg(reinterpret_cast<const uint4*>(
                q_idx + ((int64_t)(t0 + qr) * idx_heads + h) * DIM) + v);
        }
        *reinterpret_cast<ncww_h8*>(s_Q + ((size_t)h * MT + qr) * DIM + v * 8) = ncww_bf16x8_to_h8(qv);
    }
    if (tid < MT) {
        for (int h = 0; h < idx_heads; ++h) {
            s_W[tid * 8 + h] = (tid < tc)
                ? (nc_bf16_to_f32_dev(w_idx[(int64_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }

    for (int kt = (int)blockIdx.x; kt < n_kt; kt += (int)gridDim.x) {
        const int j0 = kt * JT;
        const int jc = min(JT, max_kv - j0);
        // 32 rows * 16 uint4 = 512 chunks = 4 per thread; issue all four global loads before converting.
        uint4 kv[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 128;
            const int jr = idx >> 4;
            kv[u] = make_uint4(0u, 0u, 0u, 0u);
            if (jr < jc) {
                kv[u] = __ldg(reinterpret_cast<const uint4*>(
                    idx_k_cache + (int64_t)(j0 + jr) * DIM) + (idx & 15));
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 128;
            const int jr = idx >> 4;
            const int kc = (idx & 15) << 3;
            *reinterpret_cast<ncww_h8*>(s_K + jr * DIM + kc) = ncww_bf16x8_to_h8(kv[u]);
        }
        __syncthreads();  // also publishes s_Q / s_W on the first iteration

        float total[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int h = 0; h < idx_heads; ++h) {
            ncww_f8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const _Float16* qh = s_Q + (size_t)h * MT * DIM;
            #pragma unroll
            for (int k0 = 0; k0 < DIM; k0 += 16) {
                const ncww_frag a = ncww_load_frag(qh, DIM, q_base + n, k0, hh);
                const ncww_frag b = ncww_load_frag(s_K, DIM, k_base + n, k0, hh);
                acc = ncww_wmma(a, b, acc);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qrow = q_base + ncww_tok(i, hh);
                if (qrow < tc) {
                    const float wf = s_W[qrow * 8 + h];
                    total[i] = fmaf(wf, fmaxf(0.0f, acc[i]), total[i]);
                }
            }
        }

        const int jcol = j0 + k_base + n;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qrow = q_base + ncww_tok(i, hh);
            if (qrow < tc && jcol <= (pos_start + t0 + qrow)) {
                scores[(int64_t)(t0 + qrow) * score_stride + jcol] = total[i];
            }
        }
        __syncthreads();
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

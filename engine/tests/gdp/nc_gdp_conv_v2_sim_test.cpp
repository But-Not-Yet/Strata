// Pure-CPU simulation check for NC_GDP_CONV_V2 (no GPU).
// Compares the original sequential k_gdp_conv1d_silu_qkv math against the T-parallel chunked conv v2
// (scalar and 2-channel vector forms), including cross-chunk state, strided fused q/k/v inputs, conv_hist,
// vectorized split_6 and tail (gate/decay/beta) split. Build with:
//   g++ -O2 -std=c++17 -ffp-contract=off nc_gdp_conv_v2_sim_test.cpp -o sim_test && ./sim_test
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

using bf16 = uint16_t;

static inline float bf16_to_f32(bf16 b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// Mirrors nc_f32_to_bf16_dev (non __CUDA_ARCH__>=800 path; round-to-nearest-even, NaN quieted).
static inline bf16 f32_to_bf16(float x) {
    uint32_t i;
    std::memcpy(&i, &x, 4);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? (uint16_t)((i >> 16) | 64u)
        : (uint16_t)((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    return raw;
}
static inline uint32_t f32x2_to_bf162_bits(float a, float b) {
    return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
}
static inline float d_silu(float x) {
    return x / (1.0f + std::exp(-x));
}
static inline float conv_y(float s0, float s1, float s2, float x, float w0, float w1, float w2, float w3) {
    // Must stay exactly the nested fmaf order of the device kernels.
    return std::fmaf(s0, w0, std::fmaf(s1, w1, std::fmaf(s2, w2, x * w3)));
}

struct QkvCase {
    int dq, dk, dv, T;
    // fused layout: q,k,v at offsets qoff=0, koff=dq, voff=dq+dk; row stride = fused_d
    int dd, dg, db;
    std::vector<bf16> fused;   // [T, fused_d]
    std::vector<bf16> wq, wk, wv; // [d,4]
    std::vector<bf16> sq, sk, sv; // [d,3]
};

static QkvCase make_case(int dq, int dk, int dv, int T, int dg, int dd, int db, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    auto rnd_bf16 = [&]() { return f32_to_bf16(dist(rng)); };
    QkvCase c;
    c.dq = dq; c.dk = dk; c.dv = dv; c.T = T; c.dg = dg; c.dd = dd; c.db = db;
    int fused_d = dq + dk + dv + dg + dd + db;
    c.fused.resize((size_t)T * fused_d);
    for (auto& x : c.fused) x = rnd_bf16();
    auto fillw = [&](std::vector<bf16>& v, int d) { v.resize((size_t)d * 4); for (auto& x : v) x = rnd_bf16(); };
    auto fills = [&](std::vector<bf16>& v, int d) { v.resize((size_t)d * 3); for (auto& x : v) x = rnd_bf16(); };
    fillw(c.wq, dq); fillw(c.wk, dk); fillw(c.wv, dv);
    fills(c.sq, dq); fills(c.sk, dk); fills(c.sv, dv);
    return c;
}

// Reference: k_gdp_conv1d_silu_qkv (dense inputs [T,C], state [C,3], optional hist [T,C,3]).
static void conv_ref(const bf16* in, bf16* out, bf16* st, const bf16* w, int C, int T, int in_stride, bf16* hist) {
    for (int ch = 0; ch < C; ++ch) {
        const bf16* wp = w + (size_t)ch * 4;
        float w0 = bf16_to_f32(wp[0]), w1 = bf16_to_f32(wp[1]), w2 = bf16_to_f32(wp[2]), w3 = bf16_to_f32(wp[3]);
        bf16* sp = st + (size_t)ch * 3;
        float s0 = bf16_to_f32(sp[0]), s1 = bf16_to_f32(sp[1]), s2 = bf16_to_f32(sp[2]);
        for (int t = 0; t < T; ++t) {
            float x = bf16_to_f32(in[(size_t)t * in_stride + ch]);
            float y = conv_y(s0, s1, s2, x, w0, w1, w2, w3);
            out[(size_t)t * C + ch] = f32_to_bf16(d_silu(y));
            s0 = s1; s1 = s2; s2 = x;
            if (hist) {
                bf16* ht = hist + ((size_t)t * C + ch) * 3;
                ht[0] = f32_to_bf16(s0); ht[1] = f32_to_bf16(s1); ht[2] = f32_to_bf16(s2);
            }
        }
        sp[0] = f32_to_bf16(s0); sp[1] = f32_to_bf16(s1); sp[2] = f32_to_bf16(s2);
    }
}

// Simulation of k_gdp_conv1d_silu_qkv_v2<vec2>, with chunk order selectable to prove chunk independence.
template <bool VEC2>
static void conv_v2_sim(const bf16* in, bf16* out, bf16* st, const bf16* w, int C, int T, int in_stride,
                        bf16* hist, bool reverse_chunks) {
    constexpr int CHUNK_T = 32;
    const int nchunks = (T + CHUNK_T - 1) / CHUNK_T;
    for (int ci = 0; ci < nchunks; ++ci) {
        int chunk = reverse_chunks ? (nchunks - 1 - ci) : ci;
        int t0 = chunk * CHUNK_T;
        if (t0 >= T) continue;
        int t_end = std::min(t0 + CHUNK_T, T);
        const int U = VEC2 ? 2 : 1;
        for (int c = 0; c < C; c += U) {
            const bf16* wp = w + (size_t)c * 4;
            float w0[2], w1[2], w2[2], w3[2], s0[2], s1[2], s2[2];
            for (int j = 0; j < U; ++j) {
                w0[j] = bf16_to_f32(wp[j * 4 + 0]); w1[j] = bf16_to_f32(wp[j * 4 + 1]);
                w2[j] = bf16_to_f32(wp[j * 4 + 2]); w3[j] = bf16_to_f32(wp[j * 4 + 3]);
                if (t0 == 0) {
                    const bf16* sp = st + (size_t)(c + j) * 3;
                    s0[j] = bf16_to_f32(sp[0]); s1[j] = bf16_to_f32(sp[1]); s2[j] = bf16_to_f32(sp[2]);
                } else {
                    s0[j] = bf16_to_f32(in[(size_t)(t0 - 3) * in_stride + c + j]);
                    s1[j] = bf16_to_f32(in[(size_t)(t0 - 2) * in_stride + c + j]);
                    s2[j] = bf16_to_f32(in[(size_t)(t0 - 1) * in_stride + c + j]);
                }
            }
            for (int t = t0; t < t_end; ++t) {
                if (VEC2) {
                    const bf16* ip = in + (size_t)t * in_stride + c;
                    float x0 = bf16_to_f32(ip[0]);
                    float x1 = bf16_to_f32(ip[1]);
                    float y0 = conv_y(s0[0], s1[0], s2[0], x0, w0[0], w1[0], w2[0], w3[0]);
                    float y1 = conv_y(s0[1], s1[1], s2[1], x1, w0[1], w1[1], w2[1], w3[1]);
                    uint32_t packed = f32x2_to_bf162_bits(d_silu(y0), d_silu(y1));
                    std::memcpy(out + (size_t)t * C + c, &packed, 4);
                    s0[0] = s1[0]; s1[0] = s2[0]; s2[0] = x0;
                    s0[1] = s1[1]; s1[1] = s2[1]; s2[1] = x1;
                } else {
                    float x = bf16_to_f32(in[(size_t)t * in_stride + c]);
                    float y = conv_y(s0[0], s1[0], s2[0], x, w0[0], w1[0], w2[0], w3[0]);
                    out[(size_t)t * C + c] = f32_to_bf16(d_silu(y));
                    s0[0] = s1[0]; s1[0] = s2[0]; s2[0] = x;
                }
                if (hist) {
                    bf16* ht = hist + ((size_t)t * C + c) * 3;
                    for (int j = 0; j < U; ++j) {
                        ht[j * 3 + 0] = f32_to_bf16(s0[j]);
                        ht[j * 3 + 1] = f32_to_bf16(s1[j]);
                        ht[j * 3 + 2] = f32_to_bf16(s2[j]);
                    }
                }
            }
            if (chunk == 0) {
                for (int j = 0; j < U; ++j) {
                    bf16* sp = st + (size_t)(c + j) * 3;
                    if (T <= CHUNK_T) {
                        sp[0] = f32_to_bf16(s0[j]); sp[1] = f32_to_bf16(s1[j]); sp[2] = f32_to_bf16(s2[j]);
                    } else {
                        sp[0] = in[(size_t)(T - 3) * in_stride + c + j];
                        sp[1] = in[(size_t)(T - 2) * in_stride + c + j];
                        sp[2] = in[(size_t)(T - 1) * in_stride + c + j];
                    }
                }
            }
        }
    }
}

static int g_fail = 0;
static void check_bytes(const char* label, const void* a, const void* b, size_t n) {
    if (std::memcmp(a, b, n) != 0) {
        std::printf("FAIL %s (%zu bytes differ)\n", label, n);
        g_fail++;
    }
}

static void run_qkv_case(int dq, int dk, int dv, int T, int dd, int dg, int db, uint32_t seed) {
    QkvCase c = make_case(dq, dk, dv, T, dg, dd, db, seed);
    const int fused_d = dq + dk + dv + dg + dd + db;
    const bf16* qin = c.fused.data();
    const bf16* kin = qin + dq;
    const bf16* vin = qin + dq + dk;
    auto run_ref = [&](std::vector<bf16>& oq, std::vector<bf16>& ok, std::vector<bf16>& ov,
                       std::vector<bf16>& sq_out, std::vector<bf16>& sk_out, std::vector<bf16>& sv_out,
                       std::vector<bf16>* hq, std::vector<bf16>* hk, std::vector<bf16>* hv, bool hist) {
        oq.assign((size_t)T * dq, 0); ok.assign((size_t)T * dk, 0); ov.assign((size_t)T * dv, 0);
        sq_out = c.sq; sk_out = c.sk; sv_out = c.sv;
        if (hist) {
            hq->assign((size_t)T * dq * 3, 0); hk->assign((size_t)T * dk * 3, 0); hv->assign((size_t)T * dv * 3, 0);
        }
        conv_ref(qin, oq.data(), sq_out.data(), c.wq.data(), dq, T, fused_d, hist ? hq->data() : nullptr);
        conv_ref(kin, ok.data(), sk_out.data(), c.wk.data(), dk, T, fused_d, hist ? hk->data() : nullptr);
        conv_ref(vin, ov.data(), sv_out.data(), c.wv.data(), dv, T, fused_d, hist ? hv->data() : nullptr);
    };
    auto run_v2 = [&](bool vec2, std::vector<bf16>& oq, std::vector<bf16>& ok, std::vector<bf16>& ov,
                      std::vector<bf16>& sq_out, std::vector<bf16>& sk_out, std::vector<bf16>& sv_out,
                      std::vector<bf16>* hq, std::vector<bf16>* hk, std::vector<bf16>* hv, bool hist, bool rev) {
        oq.assign((size_t)T * dq, 0); ok.assign((size_t)T * dk, 0); ov.assign((size_t)T * dv, 0);
        sq_out = c.sq; sk_out = c.sk; sv_out = c.sv;
        if (hist) {
            hq->assign((size_t)T * dq * 3, 0); hk->assign((size_t)T * dk * 3, 0); hv->assign((size_t)T * dv * 3, 0);
        }
        if (vec2) {
            if ((dq & 1) || (dk & 1) || (dv & 1)) return; // host wrapper picks scalar
            conv_v2_sim<true>(qin, oq.data(), sq_out.data(), c.wq.data(), dq, T, fused_d, hist ? hq->data() : nullptr, rev);
            conv_v2_sim<true>(kin, ok.data(), sk_out.data(), c.wk.data(), dk, T, fused_d, hist ? hk->data() : nullptr, rev);
            conv_v2_sim<true>(vin, ov.data(), sv_out.data(), c.wv.data(), dv, T, fused_d, hist ? hv->data() : nullptr, rev);
        } else {
            conv_v2_sim<false>(qin, oq.data(), sq_out.data(), c.wq.data(), dq, T, fused_d, hist ? hq->data() : nullptr, rev);
            conv_v2_sim<false>(kin, ok.data(), sk_out.data(), c.wk.data(), dk, T, fused_d, hist ? hk->data() : nullptr, rev);
            conv_v2_sim<false>(vin, ov.data(), sv_out.data(), c.wv.data(), dv, T, fused_d, hist ? hv->data() : nullptr, rev);
        }
    };
    for (int mode = 0; mode < 3; ++mode) { // 0=scalar v2, 1=vec2 v2, 2=vec2 v2 reversed chunks
        bool vec2 = mode != 0;
        bool rev = mode == 2;
        if (vec2 && ((dq & 1) || (dk & 1) || (dv & 1))) continue;
        std::vector<bf16> oq, ok, ov, sq, sk, sv, hq, hk, hv, rq, rk, rv, rsq, rsk, rsv, rhq, rhk, rhv;
        run_ref(rq, rk, rv, rsq, rsk, rsv, &rhq, &rhk, &rhv, false);
        run_v2(vec2, oq, ok, ov, sq, sk, sv, &hq, &hk, &hv, false, rev);
        check_bytes("q out", oq.data(), rq.data(), oq.size() * 2);
        check_bytes("k out", ok.data(), rk.data(), ok.size() * 2);
        check_bytes("v out", ov.data(), rv.data(), ov.size() * 2);
        check_bytes("q state", sq.data(), rsq.data(), sq.size() * 2);
        check_bytes("k state", sk.data(), rsk.data(), sk.size() * 2);
        check_bytes("v state", sv.data(), rsv.data(), sv.size() * 2);
        // hist path (used only for T<=6 by the engine; V2 itself still matches if exercised)
        if (T <= 6) {
            run_ref(rq, rk, rv, rsq, rsk, rsv, &rhq, &rhk, &rhv, true);
            run_v2(vec2, oq, ok, ov, sq, sk, sv, &hq, &hk, &hv, true, rev);
            check_bytes("q hist", hq.data(), rhq.data(), hq.size() * 2);
            check_bytes("k hist", hk.data(), rhk.data(), hk.size() * 2);
            check_bytes("v hist", hv.data(), rhv.data(), hv.size() * 2);
            check_bytes("q state hist", sq.data(), rsq.data(), sq.size() * 2);
            check_bytes("k state hist", sk.data(), rsk.data(), sk.size() * 2);
            check_bytes("v state hist", sv.data(), rsv.data(), sv.size() * 2);
        }
    }
}

static void run_multistep_case(int dq, int dk, int dv, int T1, int T2, int seed) {
    // Two consecutive calls: state from call 1 feeds call 2 (prefill -> prefill/decode).
    const int dg = 16, dd = 8, db = 16;
    QkvCase c1 = make_case(dq, dk, dv, T1, dg, dd, db, seed);
    const int fused_d = dq + dk + dv + dg + dd + db;
    std::vector<bf16> oq1( (size_t)T1*dq ), ok1((size_t)T1*dk), ov1((size_t)T1*dv);
    std::vector<bf16> sq1 = c1.sq, sk1 = c1.sk, sv1 = c1.sv;
    conv_ref(c1.fused.data(), oq1.data(), sq1.data(), c1.wq.data(), dq, T1, fused_d, nullptr);
    conv_ref(c1.fused.data()+dq, ok1.data(), sk1.data(), c1.wk.data(), dk, T1, fused_d, nullptr);
    conv_ref(c1.fused.data()+dq+dk, ov1.data(), sv1.data(), c1.wv.data(), dv, T1, fused_d, nullptr);
    std::vector<bf16> oq2((size_t)T2*dq), ok2((size_t)T2*dk), ov2((size_t)T2*dv);
    std::vector<bf16> sq2 = sq1, sk2 = sk1, sv2 = sv1;
    conv_ref(c1.fused.data(), oq2.data(), sq2.data(), c1.wq.data(), dq, T2, fused_d, nullptr);
    conv_ref(c1.fused.data()+dq, ok2.data(), sk2.data(), c1.wk.data(), dk, T2, fused_d, nullptr);
    conv_ref(c1.fused.data()+dq+dk, ov2.data(), sv2.data(), c1.wv.data(), dv, T2, fused_d, nullptr);

    auto v2 = [&](bool vec2) {
        std::vector<bf16> oq1v((size_t)T1*dq), ok1v((size_t)T1*dk), ov1v((size_t)T1*dv);
        std::vector<bf16> sq = c1.sq, sk = c1.sk, sv = c1.sv;
        if (vec2) {
            conv_v2_sim<true>(c1.fused.data(), oq1v.data(), sq.data(), c1.wq.data(), dq, T1, fused_d, nullptr, false);
            conv_v2_sim<true>(c1.fused.data()+dq, ok1v.data(), sk.data(), c1.wk.data(), dk, T1, fused_d, nullptr, false);
            conv_v2_sim<true>(c1.fused.data()+dq+dk, ov1v.data(), sv.data(), c1.wv.data(), dv, T1, fused_d, nullptr, false);
        } else {
            conv_v2_sim<false>(c1.fused.data(), oq1v.data(), sq.data(), c1.wq.data(), dq, T1, fused_d, nullptr, false);
            conv_v2_sim<false>(c1.fused.data()+dq, ok1v.data(), sk.data(), c1.wk.data(), dk, T1, fused_d, nullptr, false);
            conv_v2_sim<false>(c1.fused.data()+dq+dk, ov1v.data(), sv.data(), c1.wv.data(), dv, T1, fused_d, nullptr, false);
        }
        check_bytes("multi call1 q out", oq1v.data(), oq1.data(), oq1v.size()*2);
        check_bytes("multi call1 k out", ok1v.data(), ok1.data(), ok1v.size()*2);
        check_bytes("multi call1 v out", ov1v.data(), ov1.data(), ov1v.size()*2);
        check_bytes("multi call1 q st", sq.data(), sq1.data(), sq.size()*2);
        check_bytes("multi call1 k st", sk.data(), sk1.data(), sk.size()*2);
        check_bytes("multi call1 v st", sv.data(), sv1.data(), sv.size()*2);
        std::vector<bf16> oq2v((size_t)T2*dq), ok2v((size_t)T2*dk), ov2v((size_t)T2*dv);
        if (vec2) {
            conv_v2_sim<true>(c1.fused.data(), oq2v.data(), sq.data(), c1.wq.data(), dq, T2, fused_d, nullptr, false);
            conv_v2_sim<true>(c1.fused.data()+dq, ok2v.data(), sk.data(), c1.wk.data(), dk, T2, fused_d, nullptr, false);
            conv_v2_sim<true>(c1.fused.data()+dq+dk, ov2v.data(), sv.data(), c1.wv.data(), dv, T2, fused_d, nullptr, false);
        } else {
            conv_v2_sim<false>(c1.fused.data(), oq2v.data(), sq.data(), c1.wq.data(), dq, T2, fused_d, nullptr, false);
            conv_v2_sim<false>(c1.fused.data()+dq, ok2v.data(), sk.data(), c1.wk.data(), dk, T2, fused_d, nullptr, false);
            conv_v2_sim<false>(c1.fused.data()+dq+dk, ov2v.data(), sv.data(), c1.wv.data(), dv, T2, fused_d, nullptr, false);
        }
        check_bytes("multi call2 q out", oq2v.data(), oq2.data(), oq2v.size()*2);
        check_bytes("multi call2 k out", ok2v.data(), ok2.data(), ok2v.size()*2);
        check_bytes("multi call2 v out", ov2v.data(), ov2.data(), ov2v.size()*2);
        check_bytes("multi call2 q st", sq.data(), sq2.data(), sq.size()*2);
        check_bytes("multi call2 k st", sk.data(), sk2.data(), sk.size()*2);
        check_bytes("multi call2 v st", sv.data(), sv2.data(), sv.size()*2);
    };
    if (((dq | dk | dv) & 1) == 0) v2(true);
    v2(false);
}

// ---- split checks ----
static std::vector<std::vector<bf16>> split_ref(const std::vector<bf16>& fused, int T, int d0, int d1, int d2, int d3, int d4, int d5) {
    int ds[6] = {d0, d1, d2, d3, d4, d5};
    int total = d0 + d1 + d2 + d3 + d4 + d5;
    std::vector<std::vector<bf16>> outs(6);
    for (int s = 0; s < 6; ++s) outs[s].assign((size_t)T * ds[s], 0);
    for (int t = 0; t < T; ++t) {
        int off = 0;
        for (int s = 0; s < 6; ++s) {
            for (int c = 0; c < ds[s]; ++c) outs[s][(size_t)t * ds[s] + c] = fused[(size_t)t * total + off + c];
            off += ds[s];
        }
    }
    return outs;
}
static std::vector<std::vector<bf16>> split_v2_sim(const std::vector<bf16>& fused, int T,
                                                   int d0, int d1, int d2, int d3, int d4, int d5) {
    int ds[6] = {d0, d1, d2, d3, d4, d5};
    int total = d0 + d1 + d2 + d3 + d4 + d5;
    std::vector<std::vector<bf16>> outs(6);
    for (int s = 0; s < 6; ++s) outs[s].assign((size_t)T * ds[s], 0);
    int v0 = d0 >> 3, v1 = v0 + (d1 >> 3), v2 = v1 + (d2 >> 3), v3 = v2 + (d3 >> 3), v4 = v3 + (d4 >> 3);
    int row_vecs = total >> 3;
    const int ITERS = 4, BLOCK = 256;
    int tiles = (row_vecs + BLOCK * ITERS - 1) / (BLOCK * ITERS);
    // Simulate actual kernel indexing: t in blockIdx.x, tile in blockIdx.y.
    for (int t = 0; t < T; ++t) {
        for (int tile = 0; tile < tiles; ++tile) {
            for (int tid = 0; tid < BLOCK; ++tid) {
                int base_v = tile * BLOCK * ITERS + tid;
                for (int j = 0; j < ITERS; ++j) {
                    int v = base_v + j * BLOCK;
                    if (v >= row_vecs) break;
                    const bf16* src = &fused[(size_t)t * total + (size_t)v * 8];
                    bf16* dst = nullptr;
                    if (v < v0) dst = &outs[0][(size_t)t * ds[0] + (size_t)v * 8];
                    else if (v < v1) dst = &outs[1][(size_t)t * ds[1] + (size_t)(v - v0) * 8];
                    else if (v < v2) dst = &outs[2][(size_t)t * ds[2] + (size_t)(v - v1) * 8];
                    else if (v < v3) dst = &outs[3][(size_t)t * ds[3] + (size_t)(v - v2) * 8];
                    else if (v < v4) dst = &outs[4][(size_t)t * ds[4] + (size_t)(v - v3) * 8];
                    else dst = &outs[5][(size_t)t * ds[5] + (size_t)(v - v4) * 8];
                    std::memcpy(dst, src, 16);
                }
            }
        }
    }
    return outs;
}
static std::vector<std::vector<bf16>> tail_split_v2_sim(const std::vector<bf16>& fused, int T,
                                                        int qkv_off, int row_stride,
                                                        int dg, int dd, int db) {
    std::vector<std::vector<bf16>> outs;
    outs.assign(3, {});
    outs[0].assign((size_t)T * dg, 0); outs[1].assign((size_t)T * dd, 0); outs[2].assign((size_t)T * db, 0);
    int vg = dg >> 3, vgd = vg + (dd >> 3), total_v = vgd + (db >> 3);
    for (int t = 0; t < T; ++t) {
        for (int v = 0; v < total_v; ++v) { // thread loop equivalent
            const bf16* src = &fused[(size_t)t * row_stride + qkv_off + (size_t)v * 8];
            bf16* dst;
            if (v < vg) dst = &outs[0][(size_t)t * dg + (size_t)v * 8];
            else if (v < vgd) dst = &outs[1][(size_t)t * dd + (size_t)(v - vg) * 8];
            else dst = &outs[2][(size_t)t * db + (size_t)(v - vgd) * 8];
            std::memcpy(dst, src, 16);
        }
    }
    return outs;
}

int main() {
    // 1) Conv v2 (scalar + vec2, chunk-boundary state, hist) across T=1..2048.
    const int Ts[] = {1, 2, 3, 4, 5, 6, 15, 16, 31, 32, 33, 63, 64, 65, 96, 97, 137, 512, 2048};
    for (int T : Ts) {
        run_qkv_case(64, 96, 32, T, 16, 32, 16, 100 + (uint32_t)T);   // even dims -> VEC2 + scalar
        if (T <= 137) run_qkv_case(13, 7, 5, T, 5, 9, 3, 200 + (uint32_t)T); // odd dims -> scalar only
    }
    // Model dims at a representative chunk size (tests real offset/stride sizes).
    run_qkv_case(3072, 9216, 4608, 64, 24, 1536, 72, 777);
    run_qkv_case(3072, 9216, 4608, 2048, 24, 1536, 72, 778);
    // Cross-call state (prefill -> prefill/decode) for edge sizes.
    run_multistep_case(64, 96, 32, 35, 1, 301);
    run_multistep_case(64, 96, 32, 70, 33, 302);
    run_multistep_case(64, 96, 32, 2048, 2, 303);
    run_multistep_case(13, 7, 5, 35, 5, 304);
    // 2) split_6 v2 vector mapping.
    {
        struct Dim { int d0, d1, d2, d3, d4, d5; };
        Dim dims[] = {{3072, 9216, 4608, 1536, 24, 72}, {64, 96, 32, 32, 16, 16}, {8, 16, 24, 8, 8, 8}};
        for (auto& d : dims) {
            int total = d.d0 + d.d1 + d.d2 + d.d3 + d.d4 + d.d5;
            for (int T : {2, 16, 33}) {
                std::mt19937 rng(500 + T + total);
                std::vector<bf16> fused((size_t)T * total);
                for (auto& x : fused) x = (bf16)(rng() & 0xFFFF);
                auto v2 = split_v2_sim(fused, T, d.d0, d.d1, d.d2, d.d3, d.d4, d.d5);
                auto ref2 = split_ref(fused, T, d.d0, d.d1, d.d2, d.d3, d.d4, d.d5);
                for (int s = 0; s < 6; ++s) check_bytes("split_6 v2 segment", v2[s].data(), ref2[s].data(), v2[s].size() * 2);
                // tail-only split (gate/decay/beta) from qkv_off
                int qkv_off = d.d0 + d.d1 + d.d2;
                auto tail = tail_split_v2_sim(fused, T, qkv_off, total, d.d3, d.d4, d.d5);
                check_bytes("tail gate", tail[0].data(), ref2[3].data(), tail[0].size() * 2);
                check_bytes("tail decay", tail[1].data(), ref2[4].data(), tail[1].size() * 2);
                check_bytes("tail beta", tail[2].data(), ref2[5].data(), tail[2].size() * 2);
            }
        }
    }
    if (g_fail == 0) {
        std::printf("PASS: all CPU simulation checks match bitwise (conv v2 scalar+vec2, state, hist, split_6, tail split)\n");
        return 0;
    }
    std::printf("FAILED: %d checks\n", g_fail);
    return 1;
}

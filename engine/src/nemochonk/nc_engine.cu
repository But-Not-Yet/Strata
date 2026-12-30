// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_mtp_adaptive.hpp"
#include "nc_elastic.hpp"
#define NC_MMPROJ_STB_IMPL
#include "nc_mmproj.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "nc_prof.hpp"
#include "nc_eprof.hpp"
#include "nc_adapt.hpp"
#include "nc_slot_alloc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace strata::nemochonk {

// Tensor-core (nvcuda::wmma) kernels exist only for NVIDIA sm_80+. HIP reports gfx906 as "sm_90" (major 9), so a plain
// sm_version >= 80 check would select kernels that are compiled out (empty bodies) on HIP: always false there.
static inline bool nc_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 80;
#endif
}


#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

// Opt-in per-layer expert cache counters (NC_EPROF_STATS / NC_PROF). Kept in MoeLayerWeights so the
// router/dispatch paths in sync_and_dispatch_moe / finish_moe_routed can update them without extra lookups.
struct MoeCacheStats {
    uint64_t lookups = 0;             // total valid expert lookups in this MoE layer
    uint64_t vram_hits = 0;           // hits served from GPU0 VRAM slots
    uint64_t vram_static_hits = 0;    // GPU0 hits whose slot still holds its initial load-time occupant
    uint64_t vram_promoted_hits = 0;  // GPU0 hits whose slot was overwritten by a dynamic LRU promotion
    uint64_t peer_hits = 0;           // hits served from peer GPU slots (always initial/static placement)
    uint64_t init_set_hits = 0;       // hits on any expert placed at load time (eprof/load-order initial set)
    uint64_t cpu_misses = 0;          // lookups served by CPU host arena (cold)
    uint64_t promote_candidates = 0;  // candidate entries queued for LRU promotion
    uint64_t promotions_launched = 0; // promotion copies actually launched
    uint64_t promotions_completed = 0;// promotion copies committed (slot_to_expert updated)
    uint64_t evictions = 0;           // promotions that replaced a resident expert
    uint64_t empty_slot_fills = 0;    // promotions that filled a non-resident slot
};

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, or Strata S_K!)
    ExpertBytes eb;
    bool is_kquant = false;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
    std::unique_ptr<uint8_t[]> host_arena;
    size_t host_arena_bytes = 0;
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (each slot = m.eb.total() bytes)
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;
    // v20 Keep-A: keep the prefill pool as segment 1 and append a second pool segment for decode
    uint8_t* d_expert_pool2 = nullptr;
    int vram_slots1 = 0;
    int vram_slots2 = 0;
    std::vector<uint8_t> slot_ready;
    int restore_phase1_slots = 0;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0; permanently pinned, no host RAM copy)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> profile_hits;
    uint64_t lru_clock = 0;
    uint64_t heat_rows = 0;

    // Opt-in adaptive expert cache (NC_EXPERT_ADAPT=1): decayed per-expert routing usage kept independent of
    // profile_hits (eprof save semantics remain lookup counts), plus per-slot pin / current-chunk protection.
    std::vector<float> expert_usage;
    std::vector<uint8_t> slot_pinned;
    std::vector<uint32_t> slot_used_chunk;
    bool adapt_active = false;
    uint64_t last_sync_epoch = 0;  // adapt chunk epoch in which this layer's router sync completed

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    static constexpr int MAX_PROMO_PENDING = 256; // adaptive rounds may queue up to NC_ADAPT_SWAPS per layer
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_PENDING] = {};
    int  promo_slots[MAX_PROMO_PENDING] = {};
    cudaEvent_t promo_ev = nullptr;

    // Per-layer expert cache stats (default off; zero overhead path: single bool check).
    MoeCacheStats cache_stats;
    bool cache_stats_on = false;
    std::vector<uint8_t> slot_is_static;      // [vram_slots] 1 = initial load-time occupant still resident
    std::vector<uint8_t> expert_in_init_set;  // [E] 1 = expert was placed at load time (GPU0 or peer)
    int moe_layer_index = -1;                 // block MoE layer index, -1 for MTP
    bool hot_placed = false;                  // initial VRAM slots ordered by non-zero eprof hot counts

    void init_cache_stats(const std::vector<bool>& in_vram, const std::vector<bool>& in_peer, int E) {
        cache_stats = MoeCacheStats{};
        cache_stats_on = nc_eprof_stats_enabled();
        if (!cache_stats_on) return;
        slot_is_static.assign((size_t)vram_slots, 1);
        expert_in_init_set.assign((size_t)E, 0);
        for (int e = 0; e < E; ++e) {
            const bool in_v = (size_t)e < in_vram.size() && in_vram[(size_t)e];
            const bool in_p = (size_t)e < in_peer.size() && in_peer[(size_t)e];
            if (in_v || in_p) expert_in_init_set[(size_t)e] = 1;
        }
    }
    void note_vram_hit(int slot, int e) {
        cache_stats.vram_hits++;
        if (slot >= 0 && (size_t)slot < slot_is_static.size() && slot_is_static[(size_t)slot])
            cache_stats.vram_static_hits++;
        else
            cache_stats.vram_promoted_hits++;
        if (e >= 0 && (size_t)e < expert_in_init_set.size() && expert_in_init_set[(size_t)e])
            cache_stats.init_set_hits++;
    }
    void note_peer_hit(int e) {
        cache_stats.peer_hits++;
        (void)e;
        cache_stats.init_set_hits++;  // peer slots are load-time static placement by construction
    }

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const {
        if (slot < vram_slots1) return d_expert_pool + (size_t)slot * eb.total();
        return d_expert_pool2 + (size_t)(slot - vram_slots1) * eb.total();
    }
    bool gpu_slot_ready(int slot) const {
        return slot >= 0 && slot < vram_slots && (size_t)slot < slot_ready.size() && slot_ready[(size_t)slot] != 0;
    }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType kv_type = NcKvType::BF16;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    __nv_bfloat16* idx_k_cache = nullptr;
    NcVmmRange k_vmm;
    NcVmmRange v_vmm;
    NcVmmRange idx_vmm;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    int pos = 0;
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
};

struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_TASKS = 64;
    GpuExpertGroup groups[MAX_TASKS];
    int32_t        tok_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

struct GpuCtx {
    static constexpr int PROMO_RING    = 64;
    static constexpr int SINGLE_D2H_MAX_T = 6;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;
    int dev_id = 0;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    void* d_cublas_ws = nullptr;
    std::vector<void*> allocs;
    uint32_t router_sync_epoch = 0;  // adapt chunk epoch whose ev_router sync flushed prior work on this GPU

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    void*          d_gdp_wy = nullptr;       // Exact FP32 WY chunked GDP prefill scratch (aliased to d_fp8_deq when large enough)
    size_t         gdp_wy_bytes = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=4 DP4A)
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;

    // Ping-pong PCIe staging buffers for GPU prefill of cold host-RAM experts (sm_80+, auto-gated by H2D BW)
    static constexpr int COLD_STAGE_BUFS = 2;
    int             cold_stage_slots = 0;
    int             cold_stage_cur = 0;
    int             cold_stage_min_t = 512;
    uint8_t*        h_cold_stage[COLD_STAGE_BUFS] = {};
    uint8_t*        d_cold_stage[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* h_cold_groups[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* d_cold_groups[COLD_STAGE_BUFS] = {};
    int32_t*        h_cold_tok[COLD_STAGE_BUFS] = {};
    int32_t*        d_cold_tok[COLD_STAGE_BUFS] = {};
    float*          h_cold_wt[COLD_STAGE_BUFS] = {};
    float*          d_cold_wt[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_copy[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_compute[COLD_STAGE_BUFS] = {};

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;
    float*         d_gdp_opt = nullptr;      // NC_GDP_OPT=1/2 GDP precompute scratch (aliased to d_fp8_deq when it fits)
    size_t         gdp_opt_bytes = 0;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    uint32_t*      d_idx_topk_scratch = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & H2D task/group packet rings!)
    uint8_t*        d_router_d2h = nullptr;
    uint8_t*        h_router_d2h = nullptr;
    GpuTaskPacket*  d_task_pkt = nullptr;
    GpuTaskPacket*  h_task_pkt = nullptr;
    int             task_pkt_cur = 0;
    GpuGroupPacket* d_group_pkt = nullptr;
    GpuGroupPacket* h_group_pkt = nullptr;
    int             group_pkt_cur = 0;
    cudaEvent_t     ev_router = nullptr;
    cudaEvent_t     adapt_done_ev = nullptr;  // marks end of current chunk's compute for copy_stream swap waits

    // --cuda-graph: one executable graph per (block, T, GDP-history, q8) decode / verify segment; keys whose capture
    // failed run eagerly from then on.
    std::unordered_map<uint64_t, cudaGraphExec_t> seg_graphs;
    std::unordered_set<uint64_t> seg_graph_bad;
    // MTP verify rollback descriptors of this GPU's GDP blocks (built on the first rollback)
    NcRollbackDesc* d_rb_desc = nullptr;
    int    n_rb_desc = 0;
    size_t rb_max_bytes = 0;
    cudaEvent_t     ev_h2d_groups = nullptr;
    bool            h2d_groups_pending = false;
    float*         h_latent_cpu_ring[CPU_OUT_RING] = {};
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_saved_last_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    float*         d_logits = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_val = nullptr;
    int32_t*       d_cand_id = nullptr;

    // Elastic VRAM (--elastic): per-GPU VMM expert pool & DSA KV tracking
    NcVmmRange elastic_exp_vmm;
    std::vector<MoeLayerWeights*> elastic_moes;
    std::vector<size_t> elastic_moe_off;
    std::vector<int> elastic_moe_max_slots;
    std::vector<DsaCache*> elastic_dsas;
    int kv_mapped_tokens = 0;

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void dev_free(void* p) {
        if (!p) return;
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        cudaFree(p);
        auto it = std::find(allocs.begin(), allocs.end(), p);
        if (it != allocs.end()) allocs.erase(it);
    }

    void free_all() {
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for (int i = 0; i < COLD_STAGE_BUFS; ++i) {
            if (ev_cold_copy[i])    { cudaEventDestroy(ev_cold_copy[i]); ev_cold_copy[i] = nullptr; }
            if (ev_cold_compute[i]) { cudaEventDestroy(ev_cold_compute[i]); ev_cold_compute[i] = nullptr; }
            if (h_cold_stage[i])    { cudaFreeHost(h_cold_stage[i]); h_cold_stage[i] = nullptr; }
            if (h_cold_groups[i])   { cudaFreeHost(h_cold_groups[i]); h_cold_groups[i] = nullptr; }
            if (h_cold_tok[i])      { cudaFreeHost(h_cold_tok[i]); h_cold_tok[i] = nullptr; }
            if (h_cold_wt[i])       { cudaFreeHost(h_cold_wt[i]); h_cold_wt[i] = nullptr; }
            d_cold_stage[i] = nullptr; d_cold_groups[i] = nullptr;
            d_cold_tok[i] = nullptr; d_cold_wt[i] = nullptr;
        }
        cold_stage_slots = 0;
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        elastic_exp_vmm.release();
        elastic_moes.clear();
        elastic_moe_off.clear();
        elastic_moe_max_slots.clear();
        elastic_dsas.clear();
        kv_mapped_tokens = 0;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_task_pkt);
        free_host(h_group_pkt);
        free_host(h_router_d2h);
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; }
            cpu_ring_busy[i] = false;
        }
        for (auto& kv : seg_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        seg_graphs.clear();
        seg_graph_bad.clear();
        if (d_rb_desc) { cudaFree(d_rb_desc); d_rb_desc = nullptr; }
        n_rb_desc = 0;
        rb_max_bytes = 0;
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (adapt_done_ev) { cudaEventDestroy(adapt_done_ev); adapt_done_ev = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        h2d_groups_pending = false;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (d_cublas_ws) { cudaFree(d_cublas_ws); d_cublas_ws = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    GpuGroupPacket* d_group_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;
    GpuGroupPacket* h_group_pkt = nullptr;
    int group_pkt_cur = 0;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups); free_host(h_task_pkt); free_host(h_group_pkt);
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

// Host-side copies of one session's recurrent state. PrefixCheckpoint is the existing partial cache ring
// entry (GDP state + tokens + last hidden + MTP token tags); LiveSessionSnap is the whole-session snapshot
// used by --park-live (adds the DSA K/V/idx_k caches, MTP DSA cache, and the matching tracker/checkpoints).
struct NcGdpLayerSnap {
    std::vector<uint8_t> q_conv;
    std::vector<uint8_t> k_conv;
    std::vector<uint8_t> v_conv;
    std::vector<uint8_t> ssm;
};
struct NcPrefixCheckpoint {
    int pos = 0;
    int mtp_pos = 0;
    std::vector<int> tokens;
    std::vector<int> mtp_tokens;
    std::vector<NcGdpLayerSnap> gdp;
    std::vector<uint16_t> saved_last_h;
};
struct NcLiveDsaSnap {
    std::vector<uint8_t> k;
    std::vector<uint8_t> v;
    std::vector<uint8_t> idx;   // idx_k_cache bytes (dsa_head_dim bf16 per position)
};
struct NcLiveSessionSnap {
    bool valid = false;
    int pos = 0;
    int mtp_pos = 0;
    int kv_type = -1;           // NcKvType at capture time (layout check on restore)
    int max_ctx = 0;            // --ctx at capture time (KV allocation bound check on restore)
    int dim = 0;
    int num_dsa_layers = 0;
    int num_gdp_layers = 0;
    bool mtp_loaded = false;
    std::vector<int> tokens;
    std::vector<int> kv_tokens;      // prefix_kv.kv_tokens[0..pos)
    std::vector<int> mtp_tokens;     // prefix_kv.mtp_kv_tokens[0..mtp_pos)
    std::vector<NcGdpLayerSnap> gdp;
    std::vector<uint16_t> saved_last_h;
    std::vector<NcLiveDsaSnap> dsa;  // [num_dsa_layers], only [0, pos) saved
    NcLiveDsaSnap mtp_cache;         // only [0, mtp_pos) saved
    std::vector<NcPrefixCheckpoint> checkpoints;
};

struct NcEngine::Impl {
    SafetensorsDir st;
    NcGgufDir gguf;
    NcGgufDir mtp_gguf;
    NcMmprojEncoder mmproj;
    bool is_gguf = false;
    bool has_mtp_gguf = false;
    std::string mtp_gguf_bpref;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    std::vector<GdpState> gdp_states;
    std::vector<DsaCache> dsa_caches;
    MtpWeights mtp;

    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    std::vector<float> tok_emb_f32_tmp;
    uint16_t* h_emb_stage = nullptr;       // pinned
    float*    h_streams_bridge = nullptr;  // pinned
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool record_gdp_hist = false;
    bool seg_graphs_on = false;     // --cuda-graph / STRATA_NC_CUDA_GRAPH
    bool capturing = false;         // a segment is being captured on the current GPU's stream
    bool defer_final_sync = false;  // MTP verify: forward_tokens leaves the last stream sync to the caller
    // v18 dynamic workspace profiles (single GPU / GGUF / no MTP / host arena enabled)
    bool dyn_workspace = false;
    int  dyn_prefill_chunk = 0;
    int  dyn_decode_tmax = 0;
    int  workspace_tmax = 0;
    int  workspace_mode = 0;        // 0 = decode profile, 1 = prefill profile
    bool dyn_restore_async = false;
    cudaEvent_t dyn_restore_ev1 = nullptr;
    cudaEvent_t dyn_restore_ev2 = nullptr;
    bool dyn_restore_ev1_done = false;
    bool dyn_restore_ev2_done = false;
    std::thread dyn_restore_thread;
    std::atomic<bool> dyn_restore_cancel{false};
    std::atomic<bool> dyn_restore_ev2_ready{false};
    std::atomic<bool> dyn_restore_failed{false};

    // Run `body` (work enqueued on g.stream only, no host waits) as a CUDA graph keyed by `key`: captured on first
    // use, replayed after. A capture that fails (an op that cannot be captured) marks the key and runs eagerly.
    // False only when a graph launch fails: the segment did not run and the caller must stop.
    template <class F>
    bool run_segment(GpuCtx& g, uint64_t key, F&& body, std::string& err) {
        auto it = g.seg_graphs.find(key);
        if (it == g.seg_graphs.end()) {
            if (g.seg_graph_bad.count(key)) { body(); return true; }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cudaError_t e = cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal);
            if (e == cudaSuccess) {
                capturing = true;
                body();
                capturing = false;
                e = cudaStreamEndCapture(g.stream, &graph);
            }
            if (e == cudaSuccess && graph != nullptr) e = cudaGraphInstantiateWithFlags(&exec, graph, 0);   // CUDA 11.8+
            if (graph) cudaGraphDestroy(graph);
            if (e != cudaSuccess || exec == nullptr) {
                cudaGetLastError();
                if (exec) cudaGraphExecDestroy(exec);
                g.seg_graph_bad.insert(key);
                std::fprintf(stderr, "[nc] --cuda-graph: segment %llx not capturable (%s), runs without a graph\n",
                             (unsigned long long)key, cudaGetErrorString(e));
                body();
                return true;
            }
            it = g.seg_graphs.emplace(key, exec).first;
        }
        const cudaError_t le = cudaGraphLaunch(it->second, g.stream);
        if (le != cudaSuccess) {
            err = std::string("--cuda-graph: segment launch failed: ") + cudaGetErrorString(le);
            return false;
        }
        return true;
    }
    std::vector<float> h_spec_logits;      // one verify row of logits for MTP speculative sampling
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    int kquant_expert_count = 0;
    int sk_expert_count = 0;
    std::string eprof_path;
    std::vector<uint64_t> eprof_counts; // [num_moe_layers * num_experts]
    std::vector<uint64_t> eprof_mtp_counts; // [num_experts] optional MTP row from NCEPROF2
    NcAdaptConfig adapt;                 // NC_EXPERT_ADAPT opt-in adaptive expert cache config
    uint32_t adapt_chunk_epoch = 0;      // increments once per forward chunk (slot_used_chunk tagging)
    uint64_t adapt_rows_since_round = 0;
    uint64_t adapt_round = 0;

    static std::string resolve_eprof_path(const NcEngineOpts& opts) {
        if (opts.expert_profile == "off" || opts.expert_profile == "0" || opts.expert_profile == "none") return {};
        if (!opts.expert_profile.empty() && opts.expert_profile != "auto") return opts.expert_profile;
        std::error_code ec;
        if (std::filesystem::is_directory(opts.model_dir, ec)) {
            return (std::filesystem::path(opts.model_dir) / "nemochonk.eprof").string();
        }
        return opts.model_dir + ".eprof";
    }

    static bool read_eprof_file(const std::string& path, int n_layers, int n_exp, std::vector<uint64_t>& out,
                                std::vector<uint64_t>* mtp_out = nullptr) {
        return nc_eprof_read(path, n_layers, n_exp, out, mtp_out);
    }

    static void write_eprof_file(const std::string& path, int n_layers, int n_exp, const std::vector<uint64_t>& data,
                                 const uint64_t* mtp_row = nullptr) {
        (void)nc_eprof_write(path, n_layers, n_exp, data, mtp_row);
    }

    using GdpLayerSnap = NcGdpLayerSnap;
    using PrefixCheckpoint = NcPrefixCheckpoint;
    // ---- Elastic VRAM helpers (per-GPU VMM KV <-> MoE expert borrowing) ----
    static int64_t kv_chunks_for_bytes(int tokens, size_t row_bytes, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)tokens * (uint64_t)row_bytes;
        return (int64_t)((bytes + gran - 1) / gran);
    }

    static void sync_elastic_moe_slots(GpuCtx& g) {
        const uint64_t mapped_b = g.elastic_exp_vmm.mapped_bytes();
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            const size_t off_b = g.elastic_moe_off[i];
            const int max_sl = g.elastic_moe_max_slots[i];
            const size_t eb_tot = mp->eb.total();
            int new_sl = 0;
            if (mapped_b > off_b && eb_tot > 0) {
                new_sl = (int)std::min<uint64_t>((uint64_t)max_sl, (mapped_b - off_b) / eb_tot);
            }
            if (new_sl < mp->vram_slots) {
                for (int s = new_sl; s < mp->vram_slots; ++s) {
                    const int e = mp->slot_to_expert[(size_t)s];
                    if (e >= 0) {
                        mp->expert_to_slot[(size_t)e] = -1;
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->slot_last_use[(size_t)s] = 0;
                    if (mp->cache_stats_on && (size_t)s < mp->slot_is_static.size())
                        mp->slot_is_static[(size_t)s] = 0;
                }
            }
            mp->vram_slots = new_sl;
        }
    }

    static uint64_t borrow_expert_chunk(GpuCtx& g, NcStats& stats) {
        const int64_t mapped_n = g.elastic_exp_vmm.mapped_prefix();
        if (mapped_n <= 0) return 0;
        const uint64_t h = g.elastic_exp_vmm.unmap(mapped_n - 1);
        if (h == 0) return 0;
        sync_elastic_moe_slots(g);
        stats.elastic_borrows += 1;
        return h;
    }

    static bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens,
                                  NcStats* stats, size_t reserve_bytes, std::string& err) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const int64_t ck = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t cv = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t ci = kv_chunks_for_bytes(tokens, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16), gran);
        auto take_fn = [&]() -> uint64_t {
            // During runtime elastic KV growth (stats != nullptr), preserve --vram-reserve-gb headroom
            // for cuBLAS / CUDA runtime by borrowing from elastic_exp_vmm BEFORE draining free VRAM to zero (#10711).
            if (stats != nullptr && reserve_bytes > 0) {
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < reserve_bytes + (size_t)gran) {
                    uint64_t bh = borrow_expert_chunk(g, *stats);
                    if (bh != 0) return bh;
                }
            }
            uint64_t h = nc_vmm_chunk_new(g.dev_id, gran);
            if (h != 0) return h;
            return stats ? borrow_expert_chunk(g, *stats) : 0;
        };
        if (!dc.k_vmm.map_range(0, ck, take_fn) ||
            !dc.v_vmm.map_range(0, cv, take_fn) ||
            !dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        return true;
    }

    bool alloc_dsa_cache(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, const NcEngineOpts& opts, std::string& err) {
        dc.kv_type = opts.kv_type;
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        if (!opts.elastic) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg.dsa_head_dim, err))) return false;
            return true;
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic) is not supported on GPU " + std::to_string(g.dev_id);
            return false;
        }
        if (!dc.k_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.v_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.idx_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * cfg.dsa_head_dim * 2)) {
            err = "CUDA VMM reserve failed for DSA KV cache on GPU " + std::to_string(g.dev_id);
            return false;
        }
        dc.k_cache     = reinterpret_cast<void*>(dc.k_vmm.base());
        dc.v_cache     = reinterpret_cast<void*>(dc.v_vmm.base());
        dc.idx_k_cache = reinterpret_cast<__nv_bfloat16*>(dc.idx_vmm.base());
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, nullptr, 0, err)) return false;
        g.elastic_dsas.push_back(&dc);
        g.kv_mapped_tokens = std::max(g.kv_mapped_tokens, init_tok);
        return true;
    }

    static void drain_elastic_gpu(GpuCtx& g) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        for (MoeLayerWeights* mp : g.elastic_moes) {
            if (mp->promo_in_flight) {
                for (int pi = 0; pi < mp->promo_count; ++pi) {
                    const int c = mp->promo_cands[pi];
                    const int sl = mp->promo_slots[pi];
                    if (sl >= 0 && sl < mp->vram_slots && c >= 0 && c < (int)mp->expert_to_slot.size()) {
                        mp->expert_to_slot[(size_t)c] = sl;
                        mp->slot_to_expert[(size_t)sl] = c;
                        mp->slot_last_use[(size_t)sl] = ++mp->lru_clock;
                        if (mp->cache_stats_on) {
                            if ((size_t)sl < mp->slot_is_static.size()) mp->slot_is_static[(size_t)sl] = 0;
                            mp->cache_stats.promotions_completed++;
                        }
                    }
                }
                mp->promo_in_flight = false;
                mp->promo_count = 0;
            }
        }
    }

    bool ensure_kv_mapped(int need_tokens, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, std::string& err) {
        if (!opts.elastic) return true;
        const int step = std::max(1024, opts.kv_init_tokens);
        const int target = std::min(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        const size_t reserve_bytes = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || target <= g.kv_mapped_tokens) continue;
            drain_elastic_gpu(g);
            for (DsaCache* dc : g.elastic_dsas) {
                if (!map_dsa_to_tokens(g, *dc, cfg, target, &stats, reserve_bytes, err)) return false;
            }
            g.kv_mapped_tokens = target;
        }
        return true;
    }

    void shrink_kv_to_init(const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (!opts.elastic) return;
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        bool any_shrunk = false;
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || g.kv_mapped_tokens <= init_tok) continue;
            any_shrunk = true;
            drain_elastic_gpu(g);
            std::vector<uint64_t> freed;
            for (DsaCache* dc : g.elastic_dsas) {
                const uint64_t gran = dc->k_vmm.granularity();
                const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc->kv_type);
                auto shrink_one = [&](NcVmmRange& r, size_t row_bytes) {
                    const int64_t keep = kv_chunks_for_bytes(init_tok, row_bytes, gran);
                    for (int64_t c = r.chunks() - 1; c >= keep; --c) {
                        uint64_t h = r.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                };
                shrink_one(dc->k_vmm, kv_row_b);
                shrink_one(dc->v_vmm, kv_row_b);
                shrink_one(dc->idx_vmm, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16));
            }
            g.kv_mapped_tokens = init_tok;
            if (!freed.empty() && g.elastic_exp_vmm.chunks() > 0) {
                size_t fi = 0;
                const int64_t cur_mapped = g.elastic_exp_vmm.mapped_prefix();
                const int64_t want = std::min<int64_t>(g.elastic_exp_vmm.chunks(), cur_mapped + (int64_t)freed.size());
                g.elastic_exp_vmm.map_range(cur_mapped, want, [&]() -> uint64_t {
                    return (fi < freed.size()) ? freed[fi++] : 0;
                });
                for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
                sync_elastic_moe_slots(g);
                stats.elastic_returns += (uint64_t)fi;
            } else {
                for (uint64_t h : freed) nc_vmm_chunk_free(h);
            }
        }
        if (any_shrunk) {
            if ((int)prefix_kv.kv_tokens.size() > init_tok) prefix_kv.kv_tokens.resize((size_t)init_tok);
            if ((int)prefix_kv.mtp_kv_tokens.size() > init_tok) prefix_kv.mtp_kv_tokens.resize((size_t)init_tok);
            checkpoints.erase(
                std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const PrefixCheckpoint& c) {
                    return c.pos > init_tok || c.mtp_pos > init_tok;
                }),
                checkpoints.end());
        }
    }

    static constexpr size_t kMaxCheckpoints = 4;
    std::vector<PrefixCheckpoint> checkpoints;
    NcLiveSessionSnap parked_session;   // --park-live single host slot (not tied to physical KV)
    NcPrefixKvTracker prefix_kv;
    std::unique_ptr<strata::spec::SuffixDrafter> suffix_drafter;
    size_t suffix_synced_len = 0;
    NcMtpAdaptiveState mtp_adapt;

    void sync_suffix_and_append(const std::vector<int>& committed, int pending_token) {
        if (!suffix_drafter) return;
        if (committed.size() < suffix_synced_len) {
            suffix_drafter->reset();
            suffix_synced_len = 0;
        }
        for (size_t i = suffix_synced_len; i < committed.size(); ++i) {
            if (committed[i] >= 0) suffix_drafter->append((int32_t)committed[i]);
        }
        suffix_synced_len = committed.size();
        if (pending_token >= 0) {
            suffix_drafter->append((int32_t)pending_token);
            suffix_synced_len += 1;
        }
    }

    void stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16) {
        if (tok_emb_qtype == NcQuantType::BF16) {
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                std::memcpy(dst_bf16 + (size_t)t * H,
                            tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                            (size_t)H * 2);
            }
        } else {
            if ((int)tok_emb_f32_tmp.size() < H) tok_emb_f32_tmp.resize((size_t)H);
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                nc_dq::dequant_row_f32(tok_emb_qtype,
                                       tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                       tok_emb_f32_tmp.data(), H);
                uint16_t* out = dst_bf16 + (size_t)t * H;
                for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(tok_emb_f32_tmp[(size_t)i]);
            }
        }
    }

    // Reusable prefill expert buckets (zero per-layer heap allocs!)
    PeerCtx peer;
    bool peer_direct_signal = false;
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;

    ~Impl() {
        if (dyn_restore_thread.joinable()) {
            dyn_restore_cancel.store(true);
            dyn_restore_thread.join();
        }
        if (dyn_restore_ev1) { cudaEventDestroy(dyn_restore_ev1); dyn_restore_ev1 = nullptr; }
        if (dyn_restore_ev2) { cudaEventDestroy(dyn_restore_ev2); dyn_restore_ev2 = nullptr; }
        if (h_emb_stage) cudaFreeHost(h_emb_stage);
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    const TensorLoc* find_qscale_tensor(const std::string& weight_name) const {
        std::string base = weight_name;
        if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
            base = base.substr(0, base.size() - 7);
        }
        return st.find(base + ".qscale_weight");
    }

    bool apply_qscale_if_present(const std::string& weight_name, int N, int K, uint16_t* w_bf16, std::string& err) {
        if ((K & 31) != 0) return true;
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc) return true;
        if (sloc->dtype != "F32") {
            err = weight_name + ": unsupported qscale_weight dtype " + sloc->dtype;
            return false;
        }
        const int blocks_per_row = K / 32;
        const size_t s_elems = (size_t)N * (size_t)blocks_per_row;
        std::vector<float> scales(s_elems);
        if (!st.read_into(*sloc, scales.data(), s_elems * sizeof(float), err)) return false;
        for (int r = 0; r < N; ++r) {
            const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
            uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const float s = rs[blk];
                if (s <= 0.0f) {
                    std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                    continue;
                }
                const float inv_s = 1.0f / s;
                for (int j = 0; j < 32; ++j) {
                    float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                    float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                    rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
                }
            }
        }
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            if (find_qscale_tensor(weight_name)) {
                const size_t elems = (size_t)N * (size_t)K;
                std::vector<uint16_t> buf(elems);
                if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                return true;
            }
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                uint16_t* dst = buf.data() + row_off * (size_t)K;
                if (!st.read_bf16(it.first, dst, elems, err)) return false;
                if (!apply_qscale_if_present(it.first, it.second, K, dst, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on large mixed-precision MoE checkpoints and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }
        if (hot_counts) {
            bool any_hot = false;
            for (int e = 0; e < E; ++e) { if (hot_counts[e] > 0) { any_hot = true; break; } }
            if (any_hot) {
                std::stable_sort(mxfp4_ids.begin(), mxfp4_ids.end(),
                                 [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
                m.hot_placed = true;
            }
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_ready.assign((size_t)m.vram_slots, 1);
        m.restore_phase1_slots = 0;
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled (unless elastic!)
        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) ||
             (promote_thresh <= 0 && !adapt.enabled));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        m.expert_to_slot.assign((size_t)E, -1);
        m.peer_expert_to_slot.assign((size_t)E, -1);
        nc_assign_vram_peer_slots(mxfp4_ids, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.init_cache_stats(in_vram, in_peer, E);
        m.lru_clock = 1;

        if (m.d_expert_pool2) { g.dev_free((void*)m.d_expert_pool2); m.d_expert_pool2 = nullptr; }
        m.vram_slots1 = m.vram_slots;
        m.vram_slots2 = 0;
        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, eb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            uint8_t* dst = stage.data() + (size_t)j * eb.total();
                            std::string lerr;
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                             (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                        uint8_t* dst = stage.data() + (size_t)j * eb.total();
                        std::string lerr;
                        if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }


    // ---- Native GGUF loaders (weights kept quantized in VRAM) ----
    bool gguf_upload_bf16(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        return gguf_upload_bf16(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_f32(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        return gguf_upload_f32(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err) {
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    bool gguf_upload_linear(const NcGgufDir& src, GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }

        if (qt == NcQuantType::BF16) {
            out.qtype = NcQuantType::BF16;
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!src.read_tensor(name, buf.data(), nb, err)) return false;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!src.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            out.qtype = NcQuantType::BF16;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!src.read_tensor(name, buf.data(), nb, err)) return false;
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }
    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        return gguf_upload_linear(gguf, g, name, N, K, out, err, track_prefill_deq);
    }

    bool gguf_try_upload_linear_stacked(const NcGgufDir& src, GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = src.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = src.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!src.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (qt == NcQuantType::BF16) {
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), total_b, cudaMemcpyHostToDevice));
        } else {
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }
    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        return gguf_try_upload_linear_stacked(gguf, g, items, K, out, stacked, err);
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items6 = {
            {bpref + ".attn_q.weight", dq},
            {bpref + ".attn_k.weight", dk},
            {bpref + ".attn_v.weight", dv},
            {bpref + ".attn_gate.weight", dg},
            {bpref + ".ssm_alpha.weight", dd},
            {bpref + ".ssm_beta.weight", db},
        };
        if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
        if (stacked) {
            w.fused_in_mode = 6;
        } else {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                w.fused_in_mode = 0;
                if (!gguf_upload_linear(g, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        if (!gguf_upload_f32(g, bpref + ".ssm_a.weight", (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (!gguf_upload_linear(g, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool gguf_load_dsa(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items5 = {
            {bpref + ".attn_q.weight", q_dim},
            {bpref + ".attn_k.weight", kv_dim},
            {bpref + ".attn_v.weight", kv_dim},
            {bpref + ".indexer.attn_k.weight", idx_k_dim},
            {bpref + ".indexer.proj.weight", idx_w_dim},
        };
        if (!gguf_try_upload_linear_stacked(src, g, items5, H, d.w_fused_in, stacked, err)) return false;
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            std::vector<std::pair<std::string, int>> items4 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(src, g, items4, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 4;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            } else {
                d.fused_in_mode = 0;
                if (!gguf_upload_linear(src, g, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            }
        }
        if (!gguf_upload_linear(src, g, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }
    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        return gguf_load_dsa(gguf, g, bpref, cfg, d, err);
    }

    bool gguf_load_moe_dense_only(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;

        if (wide_shortcut) {
            if (!gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
        }
        if ((wide_shortcut || cfg.mtp_shortcut_moe) && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
        if (!gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_src       = &src;
        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.is_kquant = false;
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            m.eb = eb;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if ((nc_qtype_is_kquant(q1) || q1 == NcQuantType::MXFP4_BLK) &&
                   (nc_qtype_is_kquant(q2) || q2 == NcQuantType::MXFP4_BLK)) {
            m.is_kquant = true;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4;
            m.slices[(size_t)e].nbytes = m.eb.total();
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        return gguf_load_moe_dense_only(gguf, g, bpref, cfg, m, err, wide_shortcut);
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err) const {
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        if (m.is_kquant) {
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        } else {
            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, err)) return false;
            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + m.eb.w1_packed,
                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
            nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                            dst + m.eb.w1_packed + m.eb.w1_scale,
                                            dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                            cfg.expert_latent_dim, cfg.expert_hidden_dim);
            return true;
        }
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        std::vector<int> exp_order((size_t)E);
        std::iota(exp_order.begin(), exp_order.end(), 0);
        if (hot_counts) {
            bool any_hot = false;
            for (int e = 0; e < E; ++e) { if (hot_counts[e] > 0) { any_hot = true; break; } }
            if (any_hot) {
                std::stable_sort(exp_order.begin(), exp_order.end(),
                                 [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
                m.hot_placed = true;
            }
        }
        m.vram_slots = std::min(slots, E);
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_ready.assign((size_t)m.vram_slots, 1);
        m.restore_phase1_slots = 0;
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0 && !adapt.enabled));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        m.expert_to_slot.assign((size_t)E, -1);
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.promo_in_flight = false;
        m.promo_count = 0;
        nc_assign_vram_peer_slots(exp_order, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.init_cache_stats(in_vram, in_peer, E);
        m.lru_clock = 1;

        if (m.d_expert_pool2) { g.dev_free((void*)m.d_expert_pool2); m.d_expert_pool2 = nullptr; }
        m.vram_slots1 = m.vram_slots;
        m.vram_slots2 = 0;
        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            sl.w1_off = cur_off;
            sl.s1_off = cur_off + m.eb.w1_packed;
            sl.w2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale;
            sl.s2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
            cur_off = (cur_off + m.eb.total() + 63u) & ~size_t(63);
        }
        const size_t old_host_bytes = m.host_arena_bytes;
        const bool had_host_arena = (m.host_arena != nullptr);
        m.host_arena_bytes = cur_off;
        const bool reuse_host_arena = (!skip_host_for_vram && had_host_arena && cur_off > 0 &&
                                       old_host_bytes == cur_off);
        if (!reuse_host_arena) {
            if (cur_off > 0) m.host_arena.reset(new uint8_t[cur_off]);
            else m.host_arena.reset();
        }

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (cur_off > 0 && !reuse_host_arena) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream);

        const int32_t* sparse_ptr = nullptr;
        if (pos_start + T > cfg.dsa_topk) {
            if (d.fused_in_mode == 0) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T <= 6 && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            for (int t0 = 0; t0 < T; t0 += GpuCtx::IDX_TILE) {
                const int tc = std::min(GpuCtx::IDX_TILE, T - t0);
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                    p_iw + (size_t)t0 * idx_w_dim,
                                    c.idx_k_cache,
                                    g.d_idx_scores,
                                    g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                    pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                    g.stream, g.d_idx_topk_scratch, nc_tc_ok(g.sm_version));
            }
            sparse_ptr = g.d_idx_topk;
        }

        const int mqa_max_kv = sparse_ptr ? cfg.dsa_topk : (pos_start + T);
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 512);
        uint8_t* wo_q8 = (T == 1 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, c.kv_type,
                         nc_tc_ok(g.sm_version));
        nc_prof_mark(NC_PROF_ATTENTION, g.stream);
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;
        const bool gdp_parts = nc_prof_gdp_parts_enabled();
        const bool gdp_v2 = nc_gdp_conv_v2_enabled();
        const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
        const int fused_d = dq + dk + dv + dg + dd + db;
        bool fused_qkv_in = false;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                if (gdp_v2 && !rec && T >= NC_GDP_CONV_V2_MIN_T) {
                    // NC_GDP_CONV_V2: q/k/v are consumed straight from the fused row by conv v2; only the
                    // gate/decay/beta tail is split out for o_norm and recurrence.
                    nc_split_gdp_gdb_bf16(g.d_gdp_fused, dq + dk + dv, fused_d,
                                          g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
                    p_q = g.d_gdp_fused;
                    p_k = p_q + dq;
                    p_v = p_k + dk;
                    fused_qkv_in = true;
                } else {
                    nc_split_6_bf16(g.d_gdp_fused,
                                    g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                    g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
                }
                if (gdp_parts) nc_prof_mark(NC_PROF_GDP_SPLIT, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
                if (gdp_parts) nc_prof_mark(NC_PROF_GDP_SPLIT, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        if (fused_qkv_in) {
            nc_gdp_conv1d_silu_qkv_v2_strided(
                p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq, fused_d,
                p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk, fused_d,
                p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv, fused_d,
                T, g.stream, nullptr, nullptr, nullptr);
        } else {
            nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                                   p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                                   p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                                   T, g.stream,
                                   rec ? st.q_conv_hist : nullptr,
                                   rec ? st.k_conv_hist : nullptr,
                                   rec ? st.v_conv_hist : nullptr);
        }
        if (gdp_parts) nc_prof_mark(NC_PROF_GDP_CONV, g.stream);

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        static const int env_gdp_opt = []() {
            const char* e = std::getenv("NC_GDP_OPT");
            if (!e || !*e) return 0;
            if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 ||
                std::strcmp(e, "false") == 0 || std::strcmp(e, "no") == 0) return 0;
            return std::strcmp(e, "2") == 0 ? 2 : 1;
        }();
        static const int env_gdp_opt_min_t = []() {
            const char* e = std::getenv("NC_GDP_OPT_MIN_T");
            const int v = (e && *e) ? std::atoi(e) : 16;
            return v < 1 ? 1 : v;
        }();
        // After warp-vectorized k_gdp_recurrence_warp128x8, register-resident recurrence beats chunked WY
        // on Turing/Ampere/Ada up through 1024-token chunks (+5.0% pp512, +1.0% pp4096 on RTX 3090).
        // On AMD HIP/RDNA the chunked WY prefill (hipBLAS strided sgemm) is much slower than the per-token
        // recurrence kernel (ncx/ncx_arch.hpp: all RDNA classes set gdp_wy=false; gfx1100 0.128 vs 0.087 ms/tok),
        // and HIP reports gfx1100 as compute capability sm_110, which the CUDA sm>=90 threshold would misread as
        // Hopper. Default WY off on HIP (env STRATA_NC_GDP_WY_MIN_T still overrides); the CUDA thresholds stay as before.
#if defined(STRATA_USE_HIP)
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : 0x7fffffff;
#else
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : (g.sm_version >= 90 ? 512 : 2048);
#endif
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                             cfg.gdp_num_householder == 3);
        const bool use_opt = (env_gdp_opt > 0) && !rec && !use_wy &&
                             T >= env_gdp_opt_min_t && g.d_gdp_opt != nullptr &&
                             cfg.gdp_qk_head_dim == 128 && (cfg.gdp_v_head_dim & 7) == 0;
        const bool did_wy = use_wy &&
            nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                              g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                              p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                              cfg.is_gguf, cfg.gdp_hh_outer);
        if (!did_wy) {
            if (use_opt) {
                nc_gdp_precompute(g.d_gdp_q_c, g.d_gdp_k_c, p_d, p_b,
                                  w.A_log, w.dt_bias, g.d_gdp_opt,
                                  T, cfg.gdp_n_v_heads, cfg.gdp_num_householder,
                                  cfg.gdp_decay_lower_bound, g.stream, cfg.is_gguf, cfg.gdp_hh_outer);
                if (gdp_parts) nc_prof_mark(NC_PROF_GDP_PRECOMP, g.stream);
                nc_gdp_recurrence_precomp(g.d_gdp_opt, g.d_gdp_v_c, st.ssm, g.d_gdp_o,
                                          T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.gdp_num_householder,
                                          env_gdp_opt, g.stream, rec ? st.ssm_hist : nullptr, cfg.gdp_hh_outer);
            } else {
                nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                                  p_d, p_b,
                                  w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                                  T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                                  cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                                  rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
            }
        }
        if (gdp_parts) nc_prof_mark(NC_PROF_GDP_RECUR, g.stream);
        else nc_prof_mark(NC_PROF_GDP, g.stream);

        uint8_t* onorm_q8 = (T <= 6 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);
        if (gdp_parts) nc_prof_mark(NC_PROF_GDP_ONORM, g.stream);
        else nc_prof_mark(NC_PROF_GDP, g.stream);

        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    struct MoeDispatchPlan {
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
        int  pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_grp_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool use_group_pkt = false;
        bool use_peer_group_pkt = false;
        bool cpu_async_started = false;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<std::pair<int, std::vector<std::pair<int32_t, float>>>> cold_pcie;
        std::vector<int> promote_candidates;
        uint64_t pre_chunk_lru = 0;
    };

    static size_t single_d2h_ids_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(int32_t)) + 63u) & ~63u;
    }
    static size_t single_d2h_wts_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(float)) + 63u) & ~63u;
    }

    // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
    void commit_moe_promotions(MoeLayerWeights& m) {
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            for (int pi = 0; pi < m.promo_count; ++pi) {
                int c = m.promo_cands[pi];
                int sl = m.promo_slots[pi];
                if (c < 0 || c >= (int)m.expert_to_slot.size() || sl < 0 ||
                    sl >= m.vram_slots || (size_t)sl >= m.slot_to_expert.size() ||
                    (size_t)sl >= m.slot_last_use.size()) {
                    continue; // stale promotion from a previous workspace profile
                }
                m.expert_to_slot[(size_t)c] = sl;
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
                if (m.cache_stats_on) {
                    if (sl >= 0 && (size_t)sl < m.slot_is_static.size()) m.slot_is_static[(size_t)sl] = 0;
                    m.cache_stats.promotions_completed++;
                }
            }
            m.promo_in_flight = false;
            m.promo_count = 0;
        }
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          const uint8_t* shortcut_q8 = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Host-side; inside a --cuda-graph capture the caller commits before the graph launch (a capture may not query events).
        if (!capturing) commit_moe_promotions(m);

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b) : g.d_topk_wts;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b + wts_b) : g.d_latent_in_f32;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_prof_mark(NC_PROF_MOE_ROUTER, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* lat_q8_out = (T <= 6 && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
        nc_bf16_to_f32(g.d_latent_in, d_latf, (int64_t)T * L, g.stream, lat_q8_out, L);

        if (single_d2h) {
            cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, ids_b + wts_b + (size_t)T * (size_t)L * sizeof(float),
                            cudaMemcpyDeviceToHost, g.stream);
        } else {
            cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        }
        // Inside a --cuda-graph capture the event must be an external node, or the host wait below would not see it.
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        cudaEventRecord(g.ev_router, g.stream);
#else
        cudaEventRecordWithFlags(g.ev_router, g.stream, capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
    }

    // Queue shared FFN (independent of router output; runs on GPU while CPU syncs ev_router!)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int I = cfg.expert_hidden_dim;
        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* sh_q8 = (T <= 6 && nc_qtype_is_kquant(m.shared_w2.qtype)) ? g.d_act_q8 : nullptr;
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8, I);
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream, sh_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_prof_mark(NC_PROF_MOE_SHARED, g.stream);
    }

    // Phase 2: sync ONLY ev_router (GPU is busy with mixer + shared FFN!), build plan, kick off CPU pool + single H2D packet
    void sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
                               MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;
        const bool adapt_on = adapt.enabled;

        {
            NcProfHostTimer prof_router_wait(NC_PROF_ROUTER_WAIT);
            cudaEventSynchronize(g.ev_router);
            prof_router_wait.stop();
        }
        if (adapt_on) { g.router_sync_epoch = adapt_chunk_epoch; m.last_sync_epoch = adapt_chunk_epoch; }

        plan.cpu_groups.clear();
        plan.cold_pcie.clear();
        plan.promote_candidates.clear();
        plan.pre_chunk_lru = m.lru_clock;
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.grp_pkt_slot = -1;
        plan.peer_grp_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > 1);
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);
        plan.use_group_pkt = false;
        plan.use_peer_group_pkt = false;

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b) : g.h_topk_wts;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b + wts_b) : g.h_latent_in;

        if (T <= GpuCtx::SINGLE_D2H_MAX_T && promote_thresh > 0 && !m.expert_hits.empty()) {
            if ((m.heat_rows / 128u) != ((m.heat_rows + (uint64_t)T) / 128u)) {
                for (auto& h : m.expert_hits) h >>= 1;
            }
            m.heat_rows += (uint64_t)T;
        }

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            const int pkt_slot = g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                if (e < 0 || e >= E) continue;
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                if (m.cache_stats_on) m.cache_stats.lookups++;
                m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                if (adapt_on && (size_t)e < m.expert_usage.size()) m.expert_usage[(size_t)e] += 1.0f;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0 && slot < m.vram_slots && (size_t)slot < m.slot_to_expert.size() && m.gpu_slot_ready(slot)) {
                    stats.vram_expert_hits++;
                    if (m.cache_stats_on) m.note_vram_hit(slot, e);
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    if (adapt_on && (size_t)slot < m.slot_used_chunk.size())
                        m.slot_used_chunk[(size_t)slot] = adapt_chunk_epoch;
                    if (hp) {
                        hp->w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        hp->s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        hp->w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        hp->s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        hp->tok_idx[gcnt] = 0;
                        hp->weights[gcnt] = wt;
                    } else {
                        g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (m.cache_stats_on) m.note_peer_hit(e);
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    if (m.cache_stats_on) m.cache_stats.cpu_misses++;
                    CpuExpertGroup cg;
                    cg.fmt       = m.slices[(size_t)e].fmt;
                    cg.w1_qtype  = m.w1_qtype;
                    cg.w2_qtype  = m.w2_qtype;
                    cg.w1_packed = m.host_w1_p(e);
                    cg.w1_scale  = m.host_w1_s(e);
                    cg.w2_packed = m.host_w2_p(e);
                    cg.w2_scale  = m.host_w2_s(e);
                    cg.count     = 1;
                    cg.token_idx[0] = 0;
                    cg.weight[0]    = wt;
                    plan.cpu_groups.push_back(cg);
                    if (!adapt_on && promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                        if (m.cache_stats_on) m.cache_stats.promote_candidates++;
                    }
                }
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            if (gcnt > 0) {
                if (hp) {
                    cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
        } else {
            const bool can_grp_pkt = (T <= GpuCtx::SINGLE_D2H_MAX_T && T * K <= GpuGroupPacket::MAX_TASKS && g.h_group_pkt != nullptr);
            if (!can_grp_pkt) {
                if (g.h2d_groups_pending) {
                    cudaEventSynchronize(g.ev_h2d_groups);
                    g.h2d_groups_pending = false;
                }
                if (peer.active() && peer.h2d_groups_pending) {
                    cudaSetDevice(peer.dev_id);
                    cudaEventSynchronize(peer.ev_h2d_groups);
                    peer.h2d_groups_pending = false;
                    cudaSetDevice(g.dev_id);
                }
            }
            for (int e = 0; e < E; ++e) {
                gpu_buckets[(size_t)e].clear();
                if (peer.active()) peer_buckets[(size_t)e].clear();
                cpu_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    if (e < 0 || e >= E) continue;
                    float wt = h_twts[t * K + k];
                    stats.total_expert_lookups++;
                    if (m.cache_stats_on) m.cache_stats.lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0 && slot < m.vram_slots && (size_t)slot < m.slot_to_expert.size() && m.gpu_slot_ready(slot)) {
                        stats.vram_expert_hits++;
                        if (m.cache_stats_on) m.note_vram_hit(slot, e);
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        if (adapt_on && (size_t)slot < m.slot_used_chunk.size())
                            m.slot_used_chunk[(size_t)slot] = adapt_chunk_epoch;
                        gpu_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        if (m.cache_stats_on) m.note_peer_hit(e);
                        peer_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        if (m.cache_stats_on) m.cache_stats.cpu_misses++;
                        cpu_buckets[(size_t)e].push_back({t, wt});
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            if (adapt_on && !m.expert_usage.empty()) {
                // Grouped prefill/verify: weight usage by the number of tokens routed to each expert, counting
                // GPU, peer, and CPU buckets alike (every routed lookup contributes one token unit).
                for (int e = 0; e < E; ++e) {
                    size_t cnt = gpu_buckets[(size_t)e].size() + cpu_buckets[(size_t)e].size();
                    if (peer.active()) cnt += peer_buckets[(size_t)e].size();
                    if (cnt != 0 && (size_t)e < m.expert_usage.size())
                        m.expert_usage[(size_t)e] += (float)cnt;
                }
            }
            if (!adapt_on && promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e = 0; e < E; ++e) {
                    if (!cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) {
                    plan.promote_candidates.push_back(kv.second);
                    if (m.cache_stats_on) m.cache_stats.promote_candidates++;
                }
            }
            const bool mxfp4_tc_shape = (!m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
            const size_t base_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            // T=3 MTP verify measured 82 tok/s with WMMA grouped vs 149 with scalar grouped; prefill T=2048
            // measured 1439 vs 1078.  Keep WMMA for prefill-sized batches, scalar for small verify windows.
            const bool hip_wmma_g32_req = nc_hip_wmma_grouped32_enabled();
            const bool hip_wmma_g64_req = nc_hip_wmma_grouped64_enabled();
            const bool kq_wmma_shape = m.is_kquant && (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0 &&
                                       nc_kquant_wmma_qtype_ok(m.w1_qtype) && nc_kquant_wmma_qtype_ok(m.w2_qtype);
            const bool hip_wmma_g = nc_hip_wmma_grouped_enabled() && T >= 16 && (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0 &&
                                    !m.slices.empty() && (m.slices[0].fmt == ExpertFmt::MXFP4 || kq_wmma_shape);
            const bool hip_wmma_g32 = hip_wmma_g && hip_wmma_g32_req;
            const bool hip_wmma_g64 = hip_wmma_g && hip_wmma_g64_req;
            const size_t hip_wmma_cap = hip_wmma_g64 ? 64 : (hip_wmma_g32 ? 32 : 16);
            const size_t max_gpu_g  = hip_wmma_g ? hip_wmma_cap : ((T >= 32 && nc_tc_ok(g.sm_version) && mxfp4_tc_shape) ? 64 : base_gpu_g);
            const size_t max_peer_g = hip_wmma_g ? hip_wmma_cap : ((T >= 32 && peer.active() && nc_tc_ok(peer.sm_version) && mxfp4_tc_shape) ? 64 : base_gpu_g);

            GpuGroupPacket* hgp = nullptr;
            GpuGroupPacket* php = nullptr;
            if (can_grp_pkt) {
                const int gslot = g.group_pkt_cur;
                g.group_pkt_cur = (gslot + 1) % GpuCtx::GROUP_PKT_RING;
                plan.grp_pkt_slot = gslot;
                plan.use_group_pkt = true;
                hgp = g.h_group_pkt + gslot;
                if (peer.active() && peer.h_group_pkt != nullptr) {
                    const int pslot_g = peer.group_pkt_cur;
                    peer.group_pkt_cur = (pslot_g + 1) % PeerCtx::GROUP_PKT_RING;
                    plan.peer_grp_pkt_slot = pslot_g;
                    plan.use_peer_group_pkt = true;
                    php = peer.h_group_pkt + pslot_g;
                }
            }
            GpuExpertGroup* g_grps_dst = hgp ? hgp->groups  : g.h_groups;
            int32_t*        g_toks_dst = hgp ? hgp->tok_idx : g.h_task_tok;
            float*          g_wts_dst  = hgp ? hgp->weights : g.h_task_wt;
            GpuExpertGroup* p_grps_dst = php ? php->groups  : peer.h_groups;
            int32_t*        p_toks_dst = php ? php->tok_idx : peer.h_task_tok;
            float*          p_wts_dst  = php ? php->weights : peer.h_task_wt;

            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            const bool use_pcie_cold =
                (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0 &&
                (nc_tc_ok(g.sm_version) || m.is_kquant) &&
                !m.pinned_mxfp4_no_host && !m.slices.empty() &&
                (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT);
            const char* pcf_env = std::getenv("STRATA_PREFILL_CPU_FRAC");
            const double pcf = pcf_env ? std::clamp(std::atof(pcf_env), 0.0, 1.0) : 0.0;
            const bool split_cold_cpu = use_pcie_cold && T >= 32 && pcf > 0.0;
            size_t total_cold_toks = 0;
            if (split_cold_cpu) {
                for (int e = 0; e < E; ++e) total_cold_toks += cpu_buckets[(size_t)e].size();
            }
            const size_t cpu_cold_target = (size_t)std::llround(pcf * (double)total_cold_toks);
            size_t cpu_cold_taken = 0;
            for (int e = 0; e < E; ++e) {
                const auto& gb = gpu_buckets[(size_t)e];
                int slot = m.expert_to_slot[(size_t)e];
                if (!gb.empty() && slot >= 0 && slot < m.vram_slots && (size_t)slot < m.slot_to_expert.size() && m.gpu_slot_ready(slot)) {
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        g_grps_dst[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g_toks_dst[tok_off + j] = gb[i + j].first;
                            g_wts_dst[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_peer_g) {
                            int c = (int)std::min<size_t>(max_peer_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            p_grps_dst[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                p_toks_dst[p_tok_off + j] = pb[i + j].first;
                                p_wts_dst[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                auto& cb = cpu_buckets[(size_t)e];
                if (!cb.empty()) {
                    const bool cold_fmt_ok = (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT);
                    bool route_cpu_pool = false;
                    if (use_pcie_cold && cold_fmt_ok) {
                        if (split_cold_cpu && cpu_cold_taken < cpu_cold_target) {
                            route_cpu_pool = true;
                            cpu_cold_taken += cb.size();
                        }
                    } else {
                        route_cpu_pool = true;
                    }
                    if (use_pcie_cold && cold_fmt_ok && !route_cpu_pool) {
                        plan.cold_pcie.push_back({e, std::move(cb)});
                    } else {
                        // CPU expert groups evaluate up to 32 tokens per weight pass (CpuExpertGroup holds 32).
                        for (size_t i = 0; i < cb.size(); i += 32) {
                            int c = (int)std::min<size_t>(32, cb.size() - i);
                            CpuExpertGroup cg;
                            cg.fmt       = m.slices[(size_t)e].fmt;
                            cg.w1_qtype  = m.w1_qtype;
                            cg.w2_qtype  = m.w2_qtype;
                            cg.w1_packed = m.host_w1_p(e);
                            cg.w1_scale  = m.host_w1_s(e);
                            cg.w2_packed = m.host_w2_p(e);
                            cg.w2_scale  = m.host_w2_s(e);
                            cg.count     = c;
                            for (int j = 0; j < c; ++j) {
                                cg.token_idx[j] = cb[i + j].first;
                                cg.weight[j]    = cb[i + j].second;
                            }
                            plan.cpu_groups.push_back(cg);
                        }
                    }
                }
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            if (grp_cnt > 0) {
                if (hgp) {
                    cudaMemcpyAsync(g.d_group_pkt + plan.grp_pkt_slot, hgp, sizeof(GpuGroupPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
        }

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            if (peer.in_ring_busy[islot]) {
                cudaEventSynchronize(peer.in_h2d_ev[islot]);
                peer.in_ring_busy[islot] = false;
            }
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
            nc_f32_to_bf16_cpu(h_latf, dst_bf16, (size_t)n_lat);

            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
            peer.in_ring_busy[islot] = true;

            if (!plan.use_grouped_gpu) {
                const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                const int32_t*        pp_tk = peer.d_task_tok;
                const float*          pp_wt = peer.d_task_wt;
                if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                    peer.h_task_pkt + plan.peer_pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                    pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                    pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                    pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                    pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                    pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                    pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                } else {
                    int pcnt = plan.n_peer_tasks;
                    cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                }
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                }
            } else {
                const GpuExpertGroup* p_grps = peer.d_groups;
                const int32_t*        p_toks = peer.d_task_tok;
                const float*          p_wts  = peer.d_task_wt;
                if (plan.use_peer_group_pkt && plan.peer_grp_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_group_pkt + plan.peer_grp_pkt_slot,
                                    peer.h_group_pkt + plan.peer_grp_pkt_slot,
                                    sizeof(GpuGroupPacket), cudaMemcpyHostToDevice, peer.stream);
                    p_grps = peer.d_group_pkt[plan.peer_grp_pkt_slot].groups;
                    p_toks = peer.d_group_pkt[plan.peer_grp_pkt_slot].tok_idx;
                    p_wts  = peer.d_group_pkt[plan.peer_grp_pkt_slot].weights;
                } else {
                    cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                    cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                    peer.h2d_groups_pending = true;
                }
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        p_grps, plan.n_peer_groups, plan.n_peer_tasks,
                        p_toks, p_wts, peer.d_moe_inter,
                        peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        peer.d_latent_in, p_grps, plan.n_peer_groups,
                        p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                        (T >= 32 && nc_tc_ok(peer.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4),
                        (nc_hip_wmma_grouped_enabled() && T >= 16 && (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0 && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
                }
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        plan.cpu_async_started = false;
        if (!plan.cpu_groups.empty()) {
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             h_latf, h_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale);
                plan.cpu_async_started = true;
            }
        }
    }

    // Phase 3: run GPU routed experts, merge CPU cold experts, latent RMSNorm -> up_proj, async LRU promotion
    void finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;

        // Host-side gap since the last GPU mark (planning / packet H2D) is separated from real GPU expert time.
        nc_prof_mark(NC_PROF_GPU_IDLE, g.stream);
        if (plan.n_gpu_tasks > 0) {
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_wt = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].weights : g.d_task_wt;

            const GpuExpertGroup* dg_grps = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].groups  : g.d_groups;
            const int32_t*        dg_toks = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
            const float*          dg_wts  = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].weights : g.d_task_wt;

                        if (m.is_kquant) {
                if (!plan.use_grouped_gpu) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, (T <= 6) ? nullptr : g.d_latent_in, T,
                        dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        dg_toks, dg_wts, g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                }
            } else if (!plan.use_grouped_gpu) {
                nc_mxfp4_experts_gpu_batched(
                    g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                    dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                    plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream);
            } else {
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, dg_grps, plan.n_gpu_groups,
                    dg_toks, dg_wts, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream,
                    (T >= 32 && nc_tc_ok(g.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4),
                    (nc_hip_wmma_grouped_enabled() && T >= 16 && (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0 && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
            }
            nc_prof_mark(NC_PROF_MOE_GPU_EXPERT, g.stream);
                    }

        // Stream cold host-RAM experts over PCIe into ping-pong GPU staging and run on WMMA TC (overlaps with Peer GPU!)
        if (!plan.cold_pcie.empty()) {
            const bool mxfp4_tc_shape = (!m.is_kquant && (L & 31) == 0 && (I & 31) == 0);
            const bool hip_wmma_cold = nc_hip_wmma_grouped_enabled() && T >= 16 && (L & 31) == 0 && (I & 31) == 0 && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4;
            const bool kq_wmma_cold = m.is_kquant && nc_hip_wmma_grouped_enabled() && T >= 16 && (L & 31) == 0 && (I & 31) == 0 &&
                                      nc_kquant_wmma_qtype_ok(m.w1_qtype) && nc_kquant_wmma_qtype_ok(m.w2_qtype);
            const size_t max_cg = m.is_kquant ? (kq_wmma_cold ? 64u : ((L > 1024) ? 4u : 8u))
                                              : (mxfp4_tc_shape ? (nc_hip_wmma_grouped_enabled() ? ((hip_wmma_cold && nc_hip_wmma_grouped64_enabled()) ? 64u : ((hip_wmma_cold && nc_hip_wmma_grouped32_enabled()) ? 32u : 16u)) : 64u) : 8u);
            const int n_total = (int)plan.cold_pcie.size();
            for (int base = 0; base < n_total; base += g.cold_stage_slots) {
                const int buf = g.cold_stage_cur;
                g.cold_stage_cur ^= 1;
                const int n_exp = std::min(g.cold_stage_slots, n_total - base);
                cudaEventSynchronize(g.ev_cold_compute[buf]);

                int c_grps = 0, c_toks = 0;
                uint8_t* h_stage_base = g.h_cold_stage[buf];
                uint8_t* d_stage_base = g.d_cold_stage[buf];
                for (int si = 0; si < n_exp; ++si) {
                    const int e = plan.cold_pcie[(size_t)(base + si)].first;
                    const auto& toks = plan.cold_pcie[(size_t)(base + si)].second;
                    const size_t off = (size_t)si * m.eb.total();
                    std::memcpy(h_stage_base + off, m.host_w1_p(e), m.eb.total());
                    const uint8_t* dw1_p = d_stage_base + off;
                    const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                    const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                    const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                    for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                        const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                        GpuExpertGroup grp;
                        grp.w1_packed  = dw1_p;
                        grp.w1_scale   = dw1_s;
                        grp.w2_packed  = dw2_p;
                        grp.w2_scale   = dw2_s;
                        grp.tok_offset = c_toks;
                        grp.count      = c;
                        g.h_cold_groups[buf][c_grps++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_cold_tok[buf][c_toks + j] = toks[ti + j].first;
                            g.h_cold_wt[buf][c_toks + j]  = toks[ti + j].second;
                        }
                        c_toks += c;
                    }
                }
                cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf], (size_t)n_exp * m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_groups[buf], g.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream);

                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                if (m.is_kquant) {
                    const __nv_bfloat16* kq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, g.d_cold_groups[buf], c_grps,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape,
                        (nc_hip_wmma_grouped_enabled() && T >= 16 && (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0 && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
                }
                nc_prof_mark(NC_PROF_MOE_GPU_EXPERT, g.stream);
                cudaEventRecord(g.ev_cold_compute[buf], g.stream);
            }
        }

        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                NcProfHostTimer prof_peer_wait(NC_PROF_PEER_WAIT);
                cudaEventSynchronize(peer.done_ev);
                prof_peer_wait.stop();
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        bool post_idle_marked = false;
        auto mark_post_idle = [&]() {
            if (!post_idle_marked) {
                nc_prof_mark(NC_PROF_GPU_IDLE, g.stream);
                post_idle_marked = true;
            }
        };
        if (!plan.cpu_groups.empty()) {
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            if (plan.cpu_async_started) {
                NcProfHostTimer prof_cpu_wait(NC_PROF_CPU_WAIT);
                cpu_pool->wait_groups_async();
                prof_cpu_wait.stop();
                mark_post_idle();
                plan.cpu_async_started = false;
            } else {
                const bool sd2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
                const size_t lat_off = sd2h ? (single_d2h_ids_bytes(T, cfg.num_experts_per_tok) + single_d2h_wts_bytes(T, cfg.num_experts_per_tok)) : 0u;
                const float* h_lat_sync = sd2h ? reinterpret_cast<const float*>(g.h_router_d2h + lat_off) : g.h_latent_in;
                NcProfHostTimer prof_cpu_run(NC_PROF_CPU_EXPERT_RUN);
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale);
                prof_cpu_run.stop();
                mark_post_idle();
            }
            cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                            cudaMemcpyHostToDevice, g.stream);
            cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
            g.cpu_ring_busy[plan.cpu_slot] = true;
            nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
        }
        mark_post_idle();
                uint8_t* lat_q8 = (T <= 6 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
                nc_prof_mark(NC_PROF_MOE_UP, g.stream);

        // Async non-blocking LRU promotion batch over pinned ring + g.copy_stream (zero g.stream compute stall!)
        if (!adapt.enabled && !plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            const int max_b = (T >= 32) ? std::min<int>((int)plan.promote_candidates.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? plan.pre_chunk_lru
                                                   : std::min(plan.pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int launched = 0;
            for (int ci = 0; ci < max_b; ++ci) {
                int cand = plan.promote_candidates[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                int ri = g.promo_ring_cur;
                if (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) break;
                int victim_slot = -1;
                uint64_t best_ts = UINT64_MAX;
                for (int sl = 0; sl < m.vram_slots; ++sl) {
                    if (m.slot_to_expert[(size_t)sl] < 0) {
                        bool already_claimed = false;
                        for (int pi = 0; pi < launched; ++pi) {
                            if (m.promo_slots[pi] == sl) { already_claimed = true; break; }
                        }
                        if (!already_claimed) { victim_slot = sl; break; }
                    }
                    if (m.slot_to_expert[(size_t)sl] >= 0 &&
                        m.slot_last_use[(size_t)sl] <= safe_ts_cap &&
                        m.slot_last_use[(size_t)sl] < best_ts) {
                        best_ts = m.slot_last_use[(size_t)sl];
                        victim_slot = sl;
                    }
                }
                if (victim_slot < 0) break;
                int old_e = m.slot_to_expert[(size_t)victim_slot];
                if (m.cache_stats_on) {
                    if (old_e >= 0) m.cache_stats.evictions++;
                    else m.cache_stats.empty_slot_fills++;
                    m.cache_stats.promotions_launched++;
                }
                if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                m.slot_to_expert[(size_t)victim_slot] = -1;
                std::memcpy(g.h_promo_ring[ri], m.host_w1_p(cand), m.eb.total());
                cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                g.h_promo_ring[ri], m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                m.promo_cands[launched] = cand;
                m.promo_slots[launched] = victim_slot;
                m.expert_hits[(size_t)cand] = 0;
                ++launched;
                stats.lru_promotions++;
            }
            if (launched > 0) {
                cudaEventRecord(m.promo_ev, g.copy_stream);
                m.promo_count = launched;
                m.promo_in_flight = true;
            }
        }
    }

    // Opt-in adaptive expert cache round (NC_EXPERT_ADAPT=1), called once at the end of each forward chunk.
    // Usage was accumulated by sync_and_dispatch_moe; this method waits for any previous pending copies, decays
    // usage, selects gain-ranked candidate/victim swaps across all MoE layers (including MTP), and launches async
    // H2D copies through the existing g.copy_stream / promo ring. Pinned slots and slots used by the current chunk
    // are never evicted; a GPU with no MoE router sync this chunk is skipped.
    void update_dyn_restore_ready() {
        if (!dyn_restore_async) return;
        if (!dyn_restore_ev1_done && dyn_restore_ev1 && cudaEventQuery(dyn_restore_ev1) == cudaSuccess) {
            dyn_restore_ev1_done = true;
            for (auto& bw : blocks) {
                if (bw.spec.ffn != FfnKind::MOE) continue;
                auto& m = bw.moe;
                const int end = std::min(m.vram_slots, m.vram_slots1 + std::min(m.restore_phase1_slots, m.vram_slots2));
                for (int sl = m.vram_slots1; sl < end && (size_t)sl < m.slot_ready.size(); ++sl)
                    m.slot_ready[(size_t)sl] = 1;
            }
        }
        if (!dyn_restore_ev2_done && dyn_restore_ev2 && dyn_restore_ev2_ready.load(std::memory_order_acquire) &&
            cudaEventQuery(dyn_restore_ev2) == cudaSuccess) {
            dyn_restore_ev2_done = true;
            for (auto& bw : blocks) {
                if (bw.spec.ffn != FfnKind::MOE) continue;
                auto& m = bw.moe;
                for (int sl = m.vram_slots1; sl < m.vram_slots && (size_t)sl < m.slot_ready.size(); ++sl)
                    m.slot_ready[(size_t)sl] = 1;
            }
        }
        if (dyn_restore_ev2_done) dyn_restore_ev1_done = true;
        if (dyn_restore_failed.load(std::memory_order_acquire)) dyn_restore_ev2_done = true;
        if (dyn_restore_ev1_done && dyn_restore_ev2_done) {
            dyn_restore_async = false;
            if (dyn_restore_thread.joinable()) dyn_restore_thread.join();
            if (dyn_restore_ev1) { cudaEventDestroy(dyn_restore_ev1); dyn_restore_ev1 = nullptr; }
            if (dyn_restore_ev2) { cudaEventDestroy(dyn_restore_ev2); dyn_restore_ev2 = nullptr; }
        }
    }

    void maybe_adapt_experts(uint64_t rows, NcStats& stats) {
        if (dyn_restore_async) {
            update_dyn_restore_ready();
            if (dyn_restore_async) return;
        }
        if (!adapt.enabled) return;
        adapt_rows_since_round += rows;
        if (adapt_rows_since_round < (uint64_t)adapt.every) return;
        const uint64_t rows_round = adapt_rows_since_round;
        adapt_rows_since_round = 0;
        const uint64_t round_id = ++adapt_round;

        int prev_dev = 0;
        if (cudaGetDevice(&prev_dev) != cudaSuccess) {
            cudaGetLastError();
            prev_dev = gpus.empty() ? 0 : gpus[0].dev_id;
        }

        struct AdaptLayer {
            MoeLayerWeights* m = nullptr;
            int gpu_slot = -1;
            bool busy = false;
        };
        std::vector<AdaptLayer> layers;
        layers.reserve(blocks.size() + 1);
        for (auto& bw : blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            AdaptLayer al;
            al.m = &bw.moe;
            al.gpu_slot = bw.gpu_slot;
            layers.push_back(al);
        }
        if (!mtp.moe.expert_usage.empty() || mtp.moe.adapt_active) {
            AdaptLayer al;
            al.m = &mtp.moe;
            al.gpu_slot = mtp.gpu_slot;
            layers.push_back(al);
        }

        // 1) Drain any copies still in flight per layer so mappings are consistent, snapshot usage
        // (selection uses pre-decay snapshot, Qwen4 semantics), then decay every layer's usage.
        std::vector<std::vector<float>> usage_snaps(layers.size());
        for (size_t li = 0; li < layers.size(); ++li) {
            auto& al = layers[li];
            auto& m = *al.m;
            if (m.promo_in_flight && m.promo_ev != nullptr && al.gpu_slot >= 0 &&
                al.gpu_slot < (int)gpus.size()) {
                cudaSetDevice(gpus[(size_t)al.gpu_slot].dev_id);
                cudaError_t we = cudaEventSynchronize(m.promo_ev);
                if (we == cudaSuccess) {
                    commit_moe_promotions(m);
                } else {
                    std::fprintf(stderr, "[nc adapt] pending copy wait failed (layer %d): %s\n",
                                 (int)(&al - layers.data()), cudaGetErrorString(we));
                    cudaGetLastError();
                }
            }
            al.busy = m.promo_in_flight;
            if (!m.expert_usage.empty()) {
                usage_snaps[li] = m.expert_usage;
                for (float& u : m.expert_usage) u *= adapt.decay;
            }
        }

        // 2) Build per-layer swaps (pure planner in nc_adapt.hpp), then order globally by gain and cap.
        std::vector<NcAdaptSwap> selected;
        for (size_t li = 0; li < layers.size(); ++li) {
            AdaptLayer& al = layers[li];
            MoeLayerWeights& m = *al.m;
            if (al.busy || !m.adapt_active || m.vram_slots <= 0 || m.pinned_mxfp4_no_host) continue;
            if (al.gpu_slot < 0 || al.gpu_slot >= (int)gpus.size()) continue;
            if (m.last_sync_epoch != adapt_chunk_epoch) continue;
            if (m.host_arena == nullptr || m.eb.total() == 0) continue;
            const int E = (int)m.slices.size();
            if (E <= 0 || (int)m.expert_usage.size() != E) continue;
            if (usage_snaps[li].size() != (size_t)E) continue;
            if ((int)m.expert_to_slot.size() != E || (int)m.slot_to_expert.size() != m.vram_slots) continue;
            std::vector<uint8_t> blocked((size_t)m.vram_slots, 0);
            for (int s = 0; s < m.vram_slots; ++s) {
                const bool pinned = (size_t)s < m.slot_pinned.size() && m.slot_pinned[(size_t)s];
                // NOTE: do not block slots merely because they were routed in this chunk. At T=2048 every
                // resident slot is touched in a chunk, which would starve the adaptive tier forever.
                // We synchronize g.stream below before launching any overwrite, so every victim slot is
                // safe to replace once the current chunk's kernels have completed.
                blocked[(size_t)s] = (uint8_t)pinned;
            }
            std::vector<uint8_t> promotable((size_t)E, 0);
            for (int e = 0; e < E; ++e) {
                const auto& sl = m.slices[(size_t)e];
                if ((sl.fmt == ExpertFmt::MXFP4 || sl.fmt == ExpertFmt::KQUANT) &&
                    sl.nbytes >= m.eb.total()) {
                    promotable[(size_t)e] = 1;
                }
            }
            const std::vector<int>* peer_map = m.peer_expert_to_slot.empty() ? nullptr : &m.peer_expert_to_slot;
            nc_adapt_select_layer_swaps((int)li, al.gpu_slot, E, m.vram_slots, m.expert_to_slot,
                                        m.slot_to_expert, peer_map, usage_snaps[li], blocked, promotable,
                                        &m.slot_last_use, adapt.min_usage, adapt.min_gain, selected);
        }
        nc_adapt_order_swaps(selected, adapt.swaps);

        // 2b) The current chunk's kernels may still be reading a victim slot. Record an event on each
        // involved GPU's compute stream and make copy_stream wait on it; the host stays non-blocking.
        {
            std::vector<int> gsync;
            for (const auto& sw : selected) {
                if (sw.gpu_slot >= 0 && sw.gpu_slot < (int)gpus.size()) {
                    bool seen = false;
                    for (int x : gsync) if (x == sw.gpu_slot) { seen = true; break; }
                    if (!seen) gsync.push_back(sw.gpu_slot);
                }
            }
            for (int gi : gsync) {
                auto& g = gpus[(size_t)gi];
                cudaSetDevice(g.dev_id);
                if (g.adapt_done_ev == nullptr) { selected.clear(); break; }
                cudaError_t re = cudaEventRecord(g.adapt_done_ev, g.stream);
                cudaError_t we = (re == cudaSuccess) ? cudaStreamWaitEvent(g.copy_stream, g.adapt_done_ev, 0) : re;
                if (re != cudaSuccess || we != cudaSuccess) {
                    std::fprintf(stderr, "[nc adapt] adapt fence failed: %s\n",
                                 cudaGetErrorString(re != cudaSuccess ? re : we));
                    cudaGetLastError();
                    selected.clear();
                    break;
                }
            }
        }

        // 3) Launch the selected swaps asynchronously on each GPU's copy_stream through the pinned promo ring.
        int launched = 0;
        std::vector<size_t> touched;
        for (const auto& sw : selected) {
            if (sw.layer < 0 || sw.layer >= (int)layers.size()) continue;
            AdaptLayer& al = layers[(size_t)sw.layer];
            MoeLayerWeights& m = *al.m;
            if (al.busy || al.gpu_slot < 0 || al.gpu_slot >= (int)gpus.size()) continue;
            if (m.promo_in_flight || m.promo_ev == nullptr || m.promo_count >= MoeLayerWeights::MAX_PROMO_PENDING) continue;
            if (sw.cand < 0 || sw.cand >= (int)m.expert_to_slot.size() || sw.cand >= (int)m.slices.size()) continue;
            if (sw.victim_slot < 0 || sw.victim_slot >= m.vram_slots) continue;
            if (m.expert_to_slot[(size_t)sw.cand] >= 0) continue;
            if (sw.old_expert >= 0 && m.slot_to_expert[(size_t)sw.victim_slot] != sw.old_expert) continue;
            if (sw.old_expert < 0 && m.slot_to_expert[(size_t)sw.victim_slot] >= 0) continue;
            if (m.slot_pinned.size() > (size_t)sw.victim_slot && m.slot_pinned[(size_t)sw.victim_slot]) continue;
            auto& g = gpus[(size_t)al.gpu_slot];
            cudaSetDevice(g.dev_id);
            int ri = g.promo_ring_cur;
            if (g.h_promo_ring[ri] == nullptr) continue;
            if (cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess) {
                // Ring is full: stop launching this round rather than blocking the request thread.
                break;
            }
            std::memcpy(g.h_promo_ring[ri], m.host_w1_p(sw.cand), m.eb.total());
            cudaError_t ce = cudaMemcpyAsync(m.gpu_slot_base(sw.victim_slot, m.eb), g.h_promo_ring[ri],
                                             m.eb.total(), cudaMemcpyHostToDevice, g.copy_stream);
            if (ce != cudaSuccess) {
                std::fprintf(stderr, "[nc adapt] H2D swap copy failed: %s\n", cudaGetErrorString(ce));
                cudaGetLastError();
                continue;
            }
            cudaError_t rre = cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
            if (rre != cudaSuccess) {
                // Event record failed: wait for this copy and commit the swap synchronously; do not reuse
                // the ring slot until the copy has definitely completed.
                std::fprintf(stderr, "[nc adapt] promo ring event record failed: %s\n", cudaGetErrorString(rre));
                cudaGetLastError();
                cudaError_t se = cudaStreamSynchronize(g.copy_stream);
                if (se != cudaSuccess) {
                    std::fprintf(stderr, "[nc adapt] copy stream sync failed after ring event error: %s\n",
                                 cudaGetErrorString(se));
                    cudaGetLastError();
                    const int old_e = m.slot_to_expert[(size_t)sw.victim_slot];
                    if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                    m.slot_to_expert[(size_t)sw.victim_slot] = -1;
                    continue;
                }
                const int old_e = m.slot_to_expert[(size_t)sw.victim_slot];
                if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                m.slot_to_expert[(size_t)sw.victim_slot] = sw.cand;
                m.expert_to_slot[(size_t)sw.cand] = sw.victim_slot;
                m.slot_last_use[(size_t)sw.victim_slot] = ++m.lru_clock;
                if ((size_t)sw.victim_slot < m.slot_is_static.size()) m.slot_is_static[(size_t)sw.victim_slot] = 0;
                if (m.cache_stats_on) {
                    if (old_e >= 0) m.cache_stats.evictions++;
                    else m.cache_stats.empty_slot_fills++;
                    m.cache_stats.promotions_completed++;
                }
                stats.lru_promotions++;
                ++launched;
                bool seen = false;
                for (size_t ti : touched) if (ti == sw.layer) { seen = true; break; }
                if (!seen) touched.push_back((size_t)sw.layer);
                continue;
            }
            g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;

            const int old_e = m.slot_to_expert[(size_t)sw.victim_slot];
            if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
            m.slot_to_expert[(size_t)sw.victim_slot] = -1;
            const int pi = m.promo_count;
            m.promo_cands[pi] = sw.cand;
            m.promo_slots[pi] = sw.victim_slot;
            m.promo_count = pi + 1;
            if (m.cache_stats_on) {
                if (old_e >= 0) m.cache_stats.evictions++;
                else m.cache_stats.empty_slot_fills++;
                m.cache_stats.promotions_launched++;
            }
            stats.lru_promotions++;
            ++launched;
            bool seen = false;
            for (size_t ti : touched) if (ti == sw.layer) { seen = true; break; }
            if (!seen) touched.push_back((size_t)sw.layer);
        }
        for (size_t li : touched) {
            AdaptLayer& al = layers[li];
            MoeLayerWeights& m = *al.m;
            if (m.promo_count <= 0) continue;
            auto& g = gpus[(size_t)al.gpu_slot];
            cudaSetDevice(g.dev_id);
            cudaError_t re = cudaEventRecord(m.promo_ev, g.copy_stream);
            if (re == cudaSuccess) {
                m.promo_in_flight = true;
            } else {
                // Event record failed: wait for the copies and commit the mappings synchronously.
                std::fprintf(stderr, "[nc adapt] promo event record failed: %s\n", cudaGetErrorString(re));
                cudaGetLastError();
                cudaStreamSynchronize(g.copy_stream);
                for (int pi = 0; pi < m.promo_count; ++pi) {
                    const int c = m.promo_cands[pi];
                    const int sl = m.promo_slots[pi];
                    if (c < 0 || c >= (int)m.expert_to_slot.size() || sl < 0 ||
                        sl >= m.vram_slots || (size_t)sl >= m.slot_to_expert.size() ||
                        (size_t)sl >= m.slot_last_use.size()) {
                        continue;
                    }
                    m.expert_to_slot[(size_t)c] = sl;
                    m.slot_to_expert[(size_t)sl] = c;
                    m.slot_last_use[(size_t)sl] = ++m.lru_clock;
                    if (m.cache_stats_on) {
                        if (sl >= 0 && (size_t)sl < m.slot_is_static.size()) m.slot_is_static[(size_t)sl] = 0;
                        m.cache_stats.promotions_completed++;
                    }
                }
                m.promo_count = 0;
                m.promo_in_flight = false;
            }
        }

        if (adapt.log_rounds) {
            std::fprintf(stderr, "[nc adapt] round=%llu rows=%llu swaps=%d\n",
                         (unsigned long long)round_id, (unsigned long long)rows_round, launched);
            std::fflush(stderr);
        }
        cudaSetDevice(prev_dev);
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       bool is_speculative_draft = false) {
        if (T <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, h_emb_stage);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T);
        }

        prefix_kv.on_mtp_write(m.pos, tok_ids, T, is_speculative_draft, checkpoints);
        run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T);
        m.pos += T;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        if (!has_sc) {
            queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T);
        sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan);
        finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        if (out_h != nullptr) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        }
    }

    void run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                      bool is_speculative_draft = false) {
        run_mtp_batch(gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, is_speculative_draft);
    }

    void reset_moe_cache_stats() {
        for (auto& bw : blocks) {
            if (bw.spec.ffn == FfnKind::MOE) bw.moe.cache_stats = MoeCacheStats{};
        }
        if (mtp.loaded) mtp.moe.cache_stats = MoeCacheStats{};
    }

    void print_expert_cache_stats(bool eprof_loaded, bool reset, bool eprof_mtp_loaded = false) {
        if (!nc_eprof_stats_enabled()) return;
        auto has_activity = [](const MoeCacheStats& cs) {
            return cs.lookups || cs.promote_candidates || cs.promotions_launched ||
                   cs.promotions_completed || cs.evictions || cs.empty_slot_fills;
        };
        bool any = false;
        int n_moe_rows = 0;
        for (auto& bw : blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            n_moe_rows++;
            if (has_activity(bw.moe.cache_stats)) any = true;
        }
        if (mtp.loaded) {
            n_moe_rows++;
            if (has_activity(mtp.moe.cache_stats)) any = true;
        }
        if (!any) {
            if (reset) reset_moe_cache_stats();
            return;
        }
        std::fprintf(stderr,
                     "[nc eprof] per-layer expert cache stats: %d MoE layer(s), eprof_loaded=%d, "
                     "eprof_mtp_loaded=%d "
                     "(static_hit = GPU0 slot still holding initial load-time occupant; promoted_hit = GPU0 slot "
                     "overwritten by dynamic LRU promotion; peer_hit = peer GPU static slots; init_hit = hit on "
                     "any expert placed at load time; hot = initial slots ordered by non-zero eprof hot counts)\n",
                     n_moe_rows, (int)eprof_loaded, (int)eprof_mtp_loaded);
        std::fprintf(stderr,
                     "  %-6s %10s %10s %10s %12s %9s %9s %10s %7s %16s %12s %11s %4s\n",
                     "layer", "lookups", "vram_hit", "static_hit", "promoted_hit", "peer_hit", "cpu_miss",
                     "init_hit", "hit%", "cand/launch/done", "evict/fill", "gpu/peer_slots", "hot");
        uint64_t tl = 0, tv = 0, tvs = 0, tvp = 0, tp = 0, ti = 0, tc = 0;
        uint64_t tpc = 0, tpl = 0, tpd = 0, te = 0, tf = 0;
        auto print_row = [&](const char* label, const MoeLayerWeights& m) {
            const MoeCacheStats& cs = m.cache_stats;
            const double hit_pct = cs.lookups > 0
                ? (100.0 * (double)(cs.vram_hits + cs.peer_hits) / (double)cs.lookups) : 0.0;
            std::fprintf(stderr,
                         "  %-6s %10llu %10llu %10llu %12llu %9llu %9llu %10llu %6.1f%% %5llu/%-5llu/%-5llu %5llu/%-5llu %5d/%-5d %4d\n",
                         label, (unsigned long long)cs.lookups, (unsigned long long)cs.vram_hits,
                         (unsigned long long)cs.vram_static_hits, (unsigned long long)cs.vram_promoted_hits,
                         (unsigned long long)cs.peer_hits, (unsigned long long)cs.cpu_misses,
                         (unsigned long long)cs.init_set_hits, hit_pct,
                         (unsigned long long)cs.promote_candidates, (unsigned long long)cs.promotions_launched,
                         (unsigned long long)cs.promotions_completed,
                         (unsigned long long)cs.evictions, (unsigned long long)cs.empty_slot_fills,
                         m.vram_slots, m.peer_vram_slots, (int)m.hot_placed);
            tl += cs.lookups; tv += cs.vram_hits; tvs += cs.vram_static_hits; tvp += cs.vram_promoted_hits;
            tp += cs.peer_hits; ti += cs.init_set_hits; tc += cs.cpu_misses;
            tpc += cs.promote_candidates; tpl += cs.promotions_launched; tpd += cs.promotions_completed;
            te += cs.evictions; tf += cs.empty_slot_fills;
        };
        int moe_idx = 0;
        for (auto& bw : blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            char lab[16];
            std::snprintf(lab, sizeof(lab), "L%02d", moe_idx);
            print_row(lab, bw.moe);
            moe_idx++;
        }
        if (mtp.loaded) print_row("MTP", mtp.moe);
        const double thit = tl > 0 ? (100.0 * (double)(tv + tp) / (double)tl) : 0.0;
        std::fprintf(stderr,
                     "  %-6s %10llu %10llu %10llu %12llu %9llu %9llu %10llu %6.1f%% %5llu/%-5llu/%-5llu %5llu/%-5llu %4s\n",
                     "TOTAL", (unsigned long long)tl, (unsigned long long)tv, (unsigned long long)tvs,
                     (unsigned long long)tvp, (unsigned long long)tp, (unsigned long long)tc,
                     (unsigned long long)ti, thit,
                     (unsigned long long)tpc, (unsigned long long)tpl, (unsigned long long)tpd,
                     (unsigned long long)te, (unsigned long long)tf, "-");
        std::fflush(stderr);
        if (reset) reset_moe_cache_stats();
    }

};


// Build and write the Qwen4-style learned ranking sidecar next to an eprof file:
// resident first -> heat (profile_hits since last save) desc -> prior eprof count rank asc -> index.
static void nc_write_learned_profile(const std::string& eprof_path, int n_layers, int n_exp,
                                     bool has_mtp,
                                     const std::vector<uint8_t>& resident,
                                     const std::vector<uint64_t>& heat,
                                     const std::vector<uint64_t>& prior_trunk,
                                     const std::vector<uint64_t>& prior_mtp) {
    if (eprof_path.empty() || n_layers <= 0 || n_exp <= 0) return;
    const int rows = n_layers + (has_mtp ? 1 : 0);
    const size_t total = (size_t)rows * (size_t)n_exp;
    if (resident.size() != total || heat.size() != total) return;
    std::vector<uint64_t> prior(total, 0);
    for (int l = 0; l < n_layers; ++l) {
        if (prior_trunk.size() < (size_t)(l + 1) * (size_t)n_exp) break;
        for (int e = 0; e < n_exp; ++e)
            prior[(size_t)l * (size_t)n_exp + (size_t)e] = prior_trunk[(size_t)l * (size_t)n_exp + (size_t)e];
    }
    if (has_mtp && prior_mtp.size() == (size_t)n_exp) {
        for (int e = 0; e < n_exp; ++e)
            prior[(size_t)n_layers * (size_t)n_exp + (size_t)e] = prior_mtp[(size_t)e];
    }
    std::vector<size_t> order(total);
    for (size_t i = 0; i < total; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (prior[a] != prior[b]) return prior[a] > prior[b];
        return a < b;
    });
    std::vector<uint32_t> prior_rank(total, 0);
    for (size_t r = 0; r < total; ++r) prior_rank[order[r]] = (uint32_t)r;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (resident[a] != resident[b]) return resident[a] > resident[b];
        if (heat[a] != heat[b]) return heat[a] > heat[b];
        if (prior_rank[a] != prior_rank[b]) return prior_rank[a] < prior_rank[b];
        return a < b;
    });
    std::vector<std::pair<uint16_t, uint16_t>> ranked;
    ranked.reserve(total);
    for (size_t i : order) {
        ranked.emplace_back((uint16_t)(i / (size_t)n_exp), (uint16_t)(i % (size_t)n_exp));
    }
    nc_learned_write(eprof_path + ".learned", n_layers, n_exp, has_mtp, ranked);
}


// ===================== v18 dynamic workspace =====================
void NcEngine::free_dyn_scratch() {
    if (!impl_ || impl_->gpus.empty()) return;
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        if (g.stream) cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        for (int i = 0; i < GpuCtx::COLD_STAGE_BUFS; ++i) {
            if (g.ev_cold_copy[i])    { cudaEventDestroy(g.ev_cold_copy[i]);    g.ev_cold_copy[i] = nullptr; }
            if (g.ev_cold_compute[i]) { cudaEventDestroy(g.ev_cold_compute[i]); g.ev_cold_compute[i] = nullptr; }
            if (g.h_cold_stage[i])    { cudaFreeHost(g.h_cold_stage[i]);    g.h_cold_stage[i] = nullptr; }
            if (g.h_cold_groups[i])   { cudaFreeHost(g.h_cold_groups[i]);   g.h_cold_groups[i] = nullptr; }
            if (g.h_cold_tok[i])      { cudaFreeHost(g.h_cold_tok[i]);      g.h_cold_tok[i] = nullptr; }
            if (g.h_cold_wt[i])       { cudaFreeHost(g.h_cold_wt[i]);       g.h_cold_wt[i] = nullptr; }
            if (g.d_cold_stage[i])    { g.dev_free(g.d_cold_stage[i]);      g.d_cold_stage[i] = nullptr; }
            if (g.d_cold_groups[i])   { g.dev_free(g.d_cold_groups[i]);     g.d_cold_groups[i] = nullptr; }
            if (g.d_cold_tok[i])      { g.dev_free(g.d_cold_tok[i]);        g.d_cold_tok[i] = nullptr; }
            if (g.d_cold_wt[i])       { g.dev_free(g.d_cold_wt[i]);         g.d_cold_wt[i] = nullptr; }
        }
        g.cold_stage_slots = 0;
        g.cold_stage_min_t = 512;
        g.cold_stage_cur = 0;

        const void* fp8_base = (const void*)g.d_fp8_deq;
        const void* idx_scores_base = (const void*)g.d_idx_scores;
        auto dfree = [&](auto*& p) {
            if (p) { g.dev_free((void*)p); p = nullptr; }
        };
        auto hfree = [&](auto*& p) {
            if (p) { cudaFreeHost((void*)p); p = nullptr; }
        };
        dfree(g.d_streams);
        dfree(g.d_emb_in);
        dfree(g.d_normed);
        dfree(g.d_shortcut);
        dfree(g.d_mixer_out);
        dfree(g.d_ffn_in);
        dfree(g.d_ffn_out);
        dfree(g.d_shared_out);
        dfree(g.d_routed_out);
        dfree(g.d_gdp_fused);
        dfree(g.d_dsa_fused);
        dfree(g.d_gdp_q);
        dfree(g.d_gdp_k);
        dfree(g.d_gdp_v);
        dfree(g.d_gdp_q_c);
        dfree(g.d_gdp_k_c);
        dfree(g.d_gdp_v_c);
        dfree(g.d_gdp_gate);
        dfree(g.d_gdp_decay);
        dfree(g.d_gdp_beta);
        dfree(g.d_gdp_o);
        dfree(g.d_gdp_onorm);
        dfree(g.d_dsa_q);
        dfree(g.d_dsa_k);
        dfree(g.d_dsa_v);
        dfree(g.d_dsa_o);
        dfree(g.d_idx_qin);
        dfree(g.d_idx_q);
        dfree(g.d_idx_k);
        dfree(g.d_idx_kn);
        dfree(g.d_idx_w);
        dfree(g.d_idx_scores);
        dfree(g.d_idx_topk);
        dfree(g.d_attn_split_o);
        dfree(g.d_attn_split_ml);
        dfree(g.d_dense_inter);
        dfree(g.d_shared_inter);
        dfree(g.d_router_logits);
        dfree(g.d_topk_ids);
        dfree(g.d_topk_wts);
        dfree(g.d_latent_in);
        dfree(g.d_latent_in_f32);
        dfree(g.d_latent_accum);
        dfree(g.d_latent_cpu_in);
        dfree(g.d_latent_normed);
        dfree(g.d_moe_inter);
        dfree(g.d_w1_ptrs);
        dfree(g.d_s1_ptrs);
        dfree(g.d_w2_ptrs);
        dfree(g.d_s2_ptrs);
        dfree(g.d_task_tok);
        dfree(g.d_task_wt);
        dfree(g.d_groups);
        dfree(g.d_moe_lat_q8);
        dfree(g.d_moe_glat_q8);
        dfree(g.d_moe_inter_q8);
        dfree(g.d_fp8_deq);
        dfree(g.d_final_h);
        if (g.d_gdp_wy && (const void*)g.d_gdp_wy != fp8_base && (const void*)g.d_gdp_wy != idx_scores_base) {
            g.dev_free(g.d_gdp_wy);
        }
        g.d_gdp_wy = nullptr;
        g.gdp_wy_bytes = 0;
        if (g.d_gdp_opt && (const void*)g.d_gdp_opt != fp8_base) {
            g.dev_free(g.d_gdp_opt);
        }
        g.d_gdp_opt = nullptr;
        g.gdp_opt_bytes = 0;
        g.fp8_deq_elems = 0;

        hfree(g.h_topk_ids);
        hfree(g.h_topk_wts);
        hfree(g.h_latent_in);
        hfree(g.h_latent_cpu);
        hfree(g.h_w1_ptrs);
        hfree(g.h_s1_ptrs);
        hfree(g.h_w2_ptrs);
        hfree(g.h_s2_ptrs);
        hfree(g.h_task_tok);
        hfree(g.h_task_wt);
        hfree(g.h_groups);
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) hfree(g.h_latent_cpu_ring[ri]);
        if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
        if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    }
}

bool NcEngine::alloc_dyn_scratch(int T, int mode, std::string& err) {
    if (!impl_ || impl_->gpus.size() != 1) { err = "dynamic workspace requires one GPU"; return false; }
    free_dyn_scratch();
    auto& g = impl_->gpus[0];
    cudaSetDevice(g.dev_id);
    auto dm = [&](size_t bytes, void*& out) -> bool {
        out = nullptr;
        if (bytes == 0) return true;
        cudaError_t e = cudaMalloc(&out, bytes);
        if (e != cudaSuccess) {
            err = "dynamic scratch cudaMalloc(" + std::to_string(bytes / (1024 * 1024)) + " MiB) failed: " + cudaGetErrorString(e);
            return false;
        }
        return true;
    };
    auto hm = [&](size_t bytes, void*& out) -> bool {
        out = nullptr;
        if (bytes == 0) return true;
        cudaError_t e = cudaMallocHost(&out, bytes);
        if (e != cudaSuccess) {
            err = "dynamic scratch cudaMallocHost(" + std::to_string(bytes / (1024 * 1024)) + " MiB) failed: " + cudaGetErrorString(e);
            return false;
        }
        return true;
    };
#define NC_DYN_DA(field, TY, count) do { void* _p = nullptr; if (!dm((size_t)(count) * sizeof(TY), _p)) return false; g.field = (TY*)_p; } while (0)
#define NC_DYN_HA(field, TY, count) do { void* _p = nullptr; if (!hm((size_t)(count) * sizeof(TY), _p)) return false; g.field = (TY*)_p; } while (0)

    const int H = cfg_.dim, R = cfg_.num_residuals, L = cfg_.expert_latent_dim, I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;
    const size_t l_cs = nc_act_img_col_bytes(L);
    const bool direct_gather_lat = ((size_t)8 * l_cs <= 8192u) && ((l_cs & 15u) == 0u);
    bool all_moe_kq_wmma = impl_->is_gguf && nc_hip_wmma_grouped_enabled() &&
                           ((L & 31) == 0) && ((I & 31) == 0);
    if (all_moe_kq_wmma) {
        bool any_moe = false;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            any_moe = true;
            if (!(nc_kquant_wmma_qtype_ok(bw.moe.w1_qtype) && nc_kquant_wmma_qtype_ok(bw.moe.w2_qtype))) {
                all_moe_kq_wmma = false;
                break;
            }
        }
        if (!any_moe) all_moe_kq_wmma = false;
    }
    const size_t inter_q8_rows = all_moe_kq_wmma ? std::min<size_t>((size_t)T, 16u) : (size_t)T;
    {
        void* p = nullptr;
        if (!hm((size_t)T * H * sizeof(uint16_t), p)) return false;
        impl_->h_emb_stage = (uint16_t*)p;
        if (!hm((size_t)T * R * H * sizeof(float), p)) return false;
        impl_->h_streams_bridge = (float*)p;
    }
    NC_DYN_DA(d_streams, float, (size_t)T * R * H);
    NC_DYN_DA(d_emb_in, __nv_bfloat16, (size_t)T * H);
    NC_DYN_DA(d_normed, __nv_bfloat16, (size_t)T * H);
    NC_DYN_DA(d_shortcut, __nv_bfloat16, (size_t)T * H);
    NC_DYN_DA(d_mixer_out, __nv_bfloat16, (size_t)T * H);
    NC_DYN_DA(d_ffn_in, __nv_bfloat16, (size_t)T * H);
    NC_DYN_DA(d_ffn_out, __nv_bfloat16, (size_t)T * H);
    NC_DYN_DA(d_shared_out, __nv_bfloat16, (size_t)T * H);
    NC_DYN_DA(d_routed_out, __nv_bfloat16, (size_t)T * H);
    const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                            + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
    const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                            + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
    NC_DYN_DA(d_gdp_fused, __nv_bfloat16, (size_t)T * gdp_fused_dim);
    NC_DYN_DA(d_dsa_fused, __nv_bfloat16, (size_t)T * dsa_fused_dim);
    NC_DYN_DA(d_gdp_q, __nv_bfloat16, (size_t)T * cfg_.gdp_q_dim());
    NC_DYN_DA(d_gdp_k, __nv_bfloat16, (size_t)T * cfg_.gdp_k_dim());
    NC_DYN_DA(d_gdp_v, __nv_bfloat16, (size_t)T * cfg_.gdp_v_dim());
    NC_DYN_DA(d_gdp_q_c, __nv_bfloat16, (size_t)T * cfg_.gdp_q_dim());
    NC_DYN_DA(d_gdp_k_c, __nv_bfloat16, (size_t)T * cfg_.gdp_k_dim());
    NC_DYN_DA(d_gdp_v_c, __nv_bfloat16, (size_t)T * cfg_.gdp_v_dim());
    NC_DYN_DA(d_gdp_gate, __nv_bfloat16, (size_t)T * cfg_.gdp_o_dim());
    NC_DYN_DA(d_gdp_decay, __nv_bfloat16, (size_t)T * cfg_.gdp_n_v_heads);
    NC_DYN_DA(d_gdp_beta, __nv_bfloat16, (size_t)T * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder);
    NC_DYN_DA(d_gdp_o, __nv_bfloat16, (size_t)T * cfg_.gdp_o_dim());
    NC_DYN_DA(d_gdp_onorm, __nv_bfloat16, (size_t)T * cfg_.gdp_o_dim());
    NC_DYN_DA(d_dsa_q, __nv_bfloat16, (size_t)T * cfg_.n_heads * cfg_.head_dim);
    NC_DYN_DA(d_dsa_k, __nv_bfloat16, (size_t)T * cfg_.head_dim);
    NC_DYN_DA(d_dsa_v, __nv_bfloat16, (size_t)T * cfg_.head_dim);
    NC_DYN_DA(d_dsa_o, __nv_bfloat16, (size_t)T * cfg_.n_heads * cfg_.head_dim);
    NC_DYN_DA(d_idx_qin, __nv_bfloat16, (size_t)T * H);
    NC_DYN_DA(d_idx_q, __nv_bfloat16, (size_t)T * cfg_.dsa_n_heads * cfg_.dsa_head_dim);
    NC_DYN_DA(d_idx_k, __nv_bfloat16, (size_t)T * cfg_.dsa_head_dim);
    NC_DYN_DA(d_idx_kn, __nv_bfloat16, (size_t)T * cfg_.dsa_head_dim);
    NC_DYN_DA(d_idx_w, __nv_bfloat16, (size_t)T * cfg_.dsa_n_heads);
    NC_DYN_DA(d_idx_scores, float, (size_t)std::min(T, GpuCtx::IDX_TILE) * (size_t)opts_.max_ctx);
    NC_DYN_DA(d_idx_topk, int32_t, (size_t)T * cfg_.dsa_topk);
    // MQA split scratch is used only for T <= 16; the largest split count is 32 at T <= 8,
    // so T*n_splits is at most 8*32 = 256.  Allocating Tmax rows here wasted 254 MiB at T=16384.
    const size_t max_split_slots = 256u;
    NC_DYN_DA(d_attn_split_o, float, max_split_slots * cfg_.n_heads * cfg_.head_dim);
    NC_DYN_DA(d_attn_split_ml, float, max_split_slots * cfg_.n_heads * 2);
    NC_DYN_DA(d_dense_inter, __nv_bfloat16, (size_t)T * cfg_.hidden_dim);
    NC_DYN_DA(d_shared_inter, __nv_bfloat16, (size_t)T * I);
    NC_DYN_DA(d_router_logits, float, (size_t)T * cfg_.num_experts);
    NC_DYN_DA(d_topk_ids, int32_t, (size_t)T * K);
    NC_DYN_DA(d_topk_wts, float, (size_t)T * K);
    NC_DYN_DA(d_latent_in, __nv_bfloat16, (size_t)T * L);
    NC_DYN_DA(d_latent_in_f32, float, (size_t)T * L);
    NC_DYN_DA(d_latent_accum, float, (size_t)T * L);
    NC_DYN_DA(d_latent_cpu_in, float, (size_t)T * L);
    NC_DYN_DA(d_latent_normed, __nv_bfloat16, (size_t)T * L);
    NC_DYN_DA(d_moe_inter, __nv_bfloat16, (size_t)T * K * I);
    NC_DYN_DA(d_w1_ptrs, const uint8_t*, (size_t)T * K);
    NC_DYN_DA(d_s1_ptrs, const uint8_t*, (size_t)T * K);
    NC_DYN_DA(d_w2_ptrs, const uint8_t*, (size_t)T * K);
    NC_DYN_DA(d_s2_ptrs, const uint8_t*, (size_t)T * K);
    NC_DYN_DA(d_task_tok, int32_t, (size_t)T * K);
    NC_DYN_DA(d_task_wt, float, (size_t)T * K);
    NC_DYN_DA(d_groups, GpuExpertGroup, (size_t)T * K);
    if (impl_->is_gguf) {
        NC_DYN_DA(d_moe_lat_q8, uint8_t, (size_t)T * nc_act_img_col_bytes(L));
        NC_DYN_DA(d_moe_glat_q8, uint8_t, direct_gather_lat ? 0u : (size_t)T * K * nc_act_img_col_bytes(L));
        NC_DYN_DA(d_moe_inter_q8, uint8_t, inter_q8_rows * K * nc_act_img_col_bytes(I));
    }
    NC_DYN_HA(h_topk_ids, int32_t, (size_t)T * K);
    NC_DYN_HA(h_topk_wts, float, (size_t)T * K);
    NC_DYN_HA(h_latent_in, float, (size_t)T * L);
    NC_DYN_HA(h_latent_cpu, float, (size_t)T * L);
    NC_DYN_HA(h_w1_ptrs, const uint8_t*, (size_t)T * K);
    NC_DYN_HA(h_s1_ptrs, const uint8_t*, (size_t)T * K);
    NC_DYN_HA(h_w2_ptrs, const uint8_t*, (size_t)T * K);
    NC_DYN_HA(h_s2_ptrs, const uint8_t*, (size_t)T * K);
    NC_DYN_HA(h_task_tok, int32_t, (size_t)T * K);
    NC_DYN_HA(h_task_wt, float, (size_t)T * K);
    NC_DYN_HA(h_groups, GpuExpertGroup, (size_t)T * K);
    for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
        void* p = nullptr;
        if (!hm((size_t)T * L * sizeof(float), p)) return false;
        g.h_latent_cpu_ring[ri] = (float*)p;
        g.cpu_ring_busy[ri] = false;
    }
    NC_DYN_DA(d_final_h, __nv_bfloat16, (size_t)T * H);

    // Dense dequant scratch + GDP aliases (same rules as load()).
    const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
    const size_t f32_io_need = (size_t)2 * (size_t)T * g.max_linear_io;
    size_t need = 0;
    if (nc_use_fp32_prefill(g.dev_id)) {
        need = (std::max(g.max_linear_elems, max_q) + (size_t)T * g.max_linear_io) * 2u;
    } else if (!g.has_bf16_tc) {
        need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)T * g.max_linear_io, f32_io_need);
    } else if (max_q > 0) {
        need = std::max(max_q, f32_io_need);
    }
    g.fp8_deq_elems = 0;
    if (need > 0) {
        NC_DYN_DA(d_fp8_deq, __nv_bfloat16, need);
        g.fp8_deq_elems = need;
    }
    g.d_gdp_wy = nullptr;
    g.gdp_wy_bytes = 0;
    if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
        const size_t wy_min = nc_gdp_wy_workspace_bytes(32, cfg_.gdp_n_v_heads);
        const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, cfg_.gdp_n_v_heads);
        const size_t idx_bytes = (size_t)std::min(T, GpuCtx::IDX_TILE) * (size_t)opts_.max_ctx * sizeof(float);
        if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
            g.d_gdp_wy = g.d_fp8_deq;
            g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
        } else if (g.d_idx_scores != nullptr && idx_bytes >= wy_min) {
            g.d_gdp_wy = g.d_idx_scores;
            g.gdp_wy_bytes = idx_bytes;
        } else {
            void* p = nullptr;
            if (!dm(wy_compact, p)) return false;
            g.d_gdp_wy = p;
            g.gdp_wy_bytes = wy_compact;
        }
    }
    g.d_gdp_opt = nullptr;
    g.gdp_opt_bytes = 0;
    {
        const char* opt_env = std::getenv("NC_GDP_OPT");
        const bool opt_on = opt_env && *opt_env &&
            std::strcmp(opt_env, "0") != 0 && std::strcmp(opt_env, "off") != 0 &&
            std::strcmp(opt_env, "false") != 0 && std::strcmp(opt_env, "no") != 0;
        if (opt_on && cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && (cfg_.gdp_v_head_dim & 7) == 0) {
            const size_t opt_floats = nc_gdp_opt_scratch_floats(T, cfg_.gdp_n_v_heads, cfg_.gdp_num_householder);
            const size_t opt_bytes = opt_floats * sizeof(float);
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= opt_bytes) {
                g.d_gdp_opt = reinterpret_cast<float*>(g.d_fp8_deq);
                g.gdp_opt_bytes = opt_bytes;
            } else {
                void* p = nullptr;
                if (!dm(opt_bytes, p)) return false;
                g.d_gdp_opt = (float*)p;
                g.gdp_opt_bytes = opt_bytes;
            }
        }
    }
    if (mode == 1) {
        const char* pcie_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        const int pcie_mode = pcie_env ? std::atoi(pcie_env) : 1;
        if (pcie_mode != 0) {
            const int cslots = std::clamp((int)((32ULL << 20) / std::max<size_t>(1, impl_->max_eb_total)), 4, 32);
            const size_t max_tk = (size_t)T * (size_t)K;
            const char* min_env = std::getenv("STRATA_PCIE_COLD_MIN_T");
            int cold_min_t = (min_env && *min_env) ? std::atoi(min_env) : 512;
            bool ok_cold = true;
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
                void *ps = nullptr, *pg = nullptr, *pt = nullptr, *pw = nullptr;
                void *ds = nullptr, *dg = nullptr, *dt = nullptr, *dw = nullptr;
                ok_cold = ok_cold && hm((size_t)cslots * impl_->max_eb_total, ps);
                ok_cold = ok_cold && hm(max_tk * sizeof(GpuExpertGroup), pg);
                ok_cold = ok_cold && hm(max_tk * sizeof(int32_t), pt);
                ok_cold = ok_cold && hm(max_tk * sizeof(float), pw);
                ok_cold = ok_cold && dm((size_t)cslots * impl_->max_eb_total, ds);
                ok_cold = ok_cold && dm(max_tk * sizeof(GpuExpertGroup), dg);
                ok_cold = ok_cold && dm(max_tk * sizeof(int32_t), dt);
                ok_cold = ok_cold && dm(max_tk * sizeof(float), dw);
                g.h_cold_stage[bi] = (uint8_t*)ps;
                g.h_cold_groups[bi] = (GpuExpertGroup*)pg;
                g.h_cold_tok[bi] = (int32_t*)pt;
                g.h_cold_wt[bi] = (float*)pw;
                g.d_cold_stage[bi] = (uint8_t*)ds;
                g.d_cold_groups[bi] = (GpuExpertGroup*)dg;
                g.d_cold_tok[bi] = (int32_t*)dt;
                g.d_cold_wt[bi] = (float*)dw;
                if (ok_cold) {
                    ok_cold = (cudaEventCreateWithFlags(&g.ev_cold_copy[bi], cudaEventDisableTiming) == cudaSuccess) &&
                              (cudaEventCreateWithFlags(&g.ev_cold_compute[bi], cudaEventDisableTiming) == cudaSuccess);
                }
                if (ok_cold) cudaEventRecord(g.ev_cold_compute[bi], g.stream);
            }
            if (!ok_cold) {
                if (err.empty()) err = "dynamic cold-stage allocation failed";
                return false;
            }
            g.cold_stage_slots = cslots;
            g.cold_stage_min_t = cold_min_t;
            g.cold_stage_cur = 0;
        }
    }
        impl_->workspace_tmax = T;
    impl_->workspace_mode = mode;
#undef NC_DYN_DA
#undef NC_DYN_HA
    return true;
}

void NcEngine::free_dyn_expert_pools() {
    if (!impl_) return;
    if (impl_->dyn_restore_thread.joinable()) {
        impl_->dyn_restore_cancel.store(true, std::memory_order_release);
        impl_->dyn_restore_thread.join();
    }
    for (auto& bw : impl_->blocks) {
        if (bw.spec.ffn != FfnKind::MOE) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (g.stream) cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        auto& m = bw.moe;
        if (m.promo_ev) { cudaEventDestroy(m.promo_ev); m.promo_ev = nullptr; }
        if (m.d_expert_pool) { g.dev_free((void*)m.d_expert_pool); m.d_expert_pool = nullptr; }
        if (m.d_expert_pool2) { g.dev_free((void*)m.d_expert_pool2); m.d_expert_pool2 = nullptr; }
        m.vram_slots = 0;
        m.vram_slots1 = 0;
        m.vram_slots2 = 0;
        m.slot_ready.clear();
        m.restore_phase1_slots = 0;
        m.peer_vram_slots = 0;
        m.adapt_active = false;
        m.promo_in_flight = false;
        m.promo_count = 0;
    }
    impl_->dyn_restore_async = false;
    impl_->dyn_restore_ev1_done = false;
    impl_->dyn_restore_ev2_done = false;
    if (impl_->dyn_restore_ev1) { cudaEventDestroy(impl_->dyn_restore_ev1); impl_->dyn_restore_ev1 = nullptr; }
    if (impl_->dyn_restore_ev2) { cudaEventDestroy(impl_->dyn_restore_ev2); impl_->dyn_restore_ev2 = nullptr; }
}

bool NcEngine::alloc_dyn_expert_pools(std::string& err) {
    if (!impl_ || impl_->gpus.size() != 1) { err = "dynamic expert pools require one GPU"; return false; }
    auto& g = impl_->gpus[0];
    cudaSetDevice(g.dev_id);
    cudaError_t ce = cudaDeviceSynchronize();
    if (ce != cudaSuccess) { err = std::string("cudaDeviceSynchronize before expert rebuild: ") + cudaGetErrorString(ce); return false; }
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    size_t reserve_b = (size_t)(opts_.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
    size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
    if (opts_.vram_experts_cap_gib >= 0.0) {
        size_t cap_b = (size_t)(opts_.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
        avail_b = std::min(avail_b, cap_b);
    }
    std::vector<MoeLayerWeights*> moes;
    for (auto& bw : impl_->blocks) if (bw.spec.ffn == FfnKind::MOE) moes.push_back(&bw.moe);
    if (moes.empty()) { err = "no MoE layers for dynamic rebuild"; return false; }
    size_t sum_eb = 0;
    for (auto* mp : moes) sum_eb += mp->eb.total();
    if (sum_eb == 0) { err = "zero expert size"; return false; }
    int slots = (int)(avail_b / sum_eb);
    slots = std::min(slots, cfg_.num_experts);
    std::vector<int> layer_slots(moes.size(), slots);
    bool per_layer = false;
    if (slots > 0 && placement_.eprof_loaded && !opts_.elastic && !impl_->peer.active()) {
        bool same_eb = true;
        const size_t eb0 = moes[0]->eb.total();
        for (auto* mp : moes) if (mp->eb.total() != eb0) { same_eb = false; break; }
        if (same_eb) {
            std::vector<const uint64_t*> rows(moes.size(), nullptr);
            bool any = false;
            for (size_t i = 0; i < moes.size(); ++i) {
                int mi = moes[i]->moe_layer_index;
                if (mi >= 0 && mi < cfg_.num_moe_layers &&
                    impl_->eprof_counts.size() >= (size_t)(mi + 1) * (size_t)cfg_.num_experts) {
                    rows[i] = impl_->eprof_counts.data() + (size_t)mi * (size_t)cfg_.num_experts;
                    any = true;
                }
            }
            if (any) {
                const int total_slots = slots * (int)moes.size();
                auto alloc = nc_alloc_slots_by_layer(rows, cfg_.num_experts, total_slots, slots, 8);
                if (alloc.size() == moes.size()) { layer_slots = alloc; per_layer = true; }
            }
        }
    }
    placement_.vram_slots_per_moe[0] = slots;
    placement_.expert_vram_gib[0] = 0.0;
    long long total_slots = 0;
    double host_gib = 0.0;
    for (size_t i = 0; i < moes.size(); ++i) {
        MoeLayerWeights* mp = moes[i];
        int mi = mp->moe_layer_index;
        const uint64_t* hot_ptr = nullptr;
        if (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers &&
            impl_->eprof_counts.size() >= (size_t)(mi + 1) * (size_t)cfg_.num_experts) {
            hot_ptr = impl_->eprof_counts.data() + (size_t)mi * (size_t)cfg_.num_experts;
        }
        bool ok = impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, layer_slots[i], opts_.promote_thresh,
                                                      err, nullptr, 0, hot_ptr);
        if (!ok) return false;
        if ((opts_.promote_thresh > 0 || impl_->adapt.enabled) && !mp->pinned_mxfp4_no_host) {
            if (mp->promo_ev) { cudaEventDestroy(mp->promo_ev); mp->promo_ev = nullptr; }
            cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming);
        }
        if (impl_->adapt.enabled) {
            mp->expert_usage.assign((size_t)cfg_.num_experts, 0.0f);
            mp->slot_used_chunk.assign((size_t)mp->vram_slots, 0);
            mp->slot_pinned.assign((size_t)mp->vram_slots, 0);
            mp->adapt_active = mp->vram_slots > 0 && !mp->pinned_mxfp4_no_host && mp->promo_ev != nullptr;
            if (mp->adapt_active && hot_ptr != nullptr && impl_->adapt.pin_frac > 0.0f) {
                nc_adapt_compute_pinned_slots(hot_ptr, cfg_.num_experts, mp->slot_to_expert, mp->vram_slots,
                                              impl_->adapt.pin_frac, mp->slot_pinned);
            }
        }
        total_slots += mp->vram_slots;
        placement_.expert_vram_gib[0] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        host_gib += (double)mp->host_arena_bytes / (1024.0 * 1024.0 * 1024.0);
    }
    placement_.total_vram_experts = (int)total_slots;
    placement_.total_peer_experts = 0;
    placement_.total_moe_experts = cfg_.num_moe_layers * cfg_.num_experts;
    placement_.expert_ram_gib = host_gib;
    if (!opts_.quiet) {
        std::fprintf(stderr, "[nc dyn] expert rebuild: %d slots/MoE (%lld total), host arena %.2f GiB%s\n",
                     slots, total_slots, host_gib, per_layer ? " (eprof per-layer)" : "");
    }
    return true;
}

bool NcEngine::extend_dyn_decode_pool(std::string& err) {
    if (!impl_ || impl_->gpus.size() != 1) { err = "keep-A decode restore requires one GPU"; return false; }
    auto& g = impl_->gpus[0];
    cudaSetDevice(g.dev_id);

    // Drain/commit pending prefill adaptive promotions so the host map matches the physical A pool,
    // then drop the promotion event state before keeping the pool resident.
    for (auto& bw : impl_->blocks) {
        if (bw.spec.ffn != FfnKind::MOE) continue;
        auto& m = bw.moe;
        if (m.promo_in_flight && m.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaError_t we = cudaEventSynchronize(m.promo_ev);
            if (we == cudaSuccess) impl_->commit_moe_promotions(m);
            else { cudaGetLastError(); m.promo_in_flight = false; m.promo_count = 0; }
        } else {
            m.promo_in_flight = false;
            m.promo_count = 0;
        }
        if (m.promo_ev) { cudaEventDestroy(m.promo_ev); m.promo_ev = nullptr; }
    }
    for (auto& gp : impl_->gpus) {
        if (gp.stream) cudaStreamSynchronize(gp.stream);
        if (gp.copy_stream) cudaStreamSynchronize(gp.copy_stream);
    }

    free_dyn_scratch();
    if (!alloc_dyn_scratch(impl_->dyn_decode_tmax, 0, err)) return false;
    cudaError_t ce = cudaDeviceSynchronize();
    if (ce != cudaSuccess) { err = std::string("keep-A sync failed: ") + cudaGetErrorString(ce); return false; }

    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    size_t reserve_b = (size_t)(opts_.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
    size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
    if (opts_.vram_experts_cap_gib >= 0.0) {
        size_t cap_b = (size_t)(opts_.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
        avail_b = std::min(avail_b, cap_b);
    }
    std::vector<MoeLayerWeights*> moes;
    for (auto& bw : impl_->blocks) if (bw.spec.ffn == FfnKind::MOE) moes.push_back(&bw.moe);
    if (moes.empty()) { err = "keep-A: no MoE layers"; return false; }
    size_t sum_eb = 0;
    for (auto* mp : moes) sum_eb += mp->eb.total();
    if (sum_eb == 0) { err = "keep-A: zero expert size"; return false; }
    int extra = (int)(avail_b / sum_eb);
    extra = std::min(extra, cfg_.num_experts);
    if (extra <= 0) { err = "keep-A: no VRAM budget for B segment"; return false; }

    for (auto& gp : impl_->gpus) cudaSetDevice(gp.dev_id);
    placement_.expert_vram_gib[0] = 0.0;
    long long total_slots = 0;
    double host_gib = 0.0;
    std::vector<std::vector<int>> new_experts_by_layer(moes.size());
    for (size_t i = 0; i < moes.size(); ++i) {
        MoeLayerWeights* mp = moes[i];
        int mi = mp->moe_layer_index;
        const uint64_t* hot_ptr = nullptr;
        if (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers &&
            impl_->eprof_counts.size() >= (size_t)(mi + 1) * (size_t)cfg_.num_experts) {
            hot_ptr = impl_->eprof_counts.data() + (size_t)mi * (size_t)cfg_.num_experts;
        }
        const int s1 = mp->vram_slots;
        if (s1 <= 0 || mp->d_expert_pool == nullptr) {
            err = "keep-A: prefill A pool missing";
            return false;
        }
        mp->vram_slots1 = s1;
        mp->vram_slots2 = 0;
        std::vector<int> order((size_t)cfg_.num_experts);
        std::iota(order.begin(), order.end(), 0);
        if (hot_ptr) {
            std::stable_sort(order.begin(), order.end(),
                             [hot_ptr](int a, int b) { return hot_ptr[a] > hot_ptr[b]; });
        }
        std::vector<int>& new_experts = new_experts_by_layer[i];
        new_experts.reserve((size_t)extra);
        for (int e : order) {
            if ((int)new_experts.size() >= extra) break;
            if ((size_t)e >= mp->expert_to_slot.size() || mp->expert_to_slot[(size_t)e] >= 0) continue;
            new_experts.push_back(e);
        }
        const int add = (int)new_experts.size();
        if (add > 0) {
            cudaSetDevice(g.dev_id);
            mp->d_expert_pool2 = g.dev_alloc<uint8_t>((size_t)add * mp->eb.total(), err);
            if (!mp->d_expert_pool2) return false;
        }
        mp->vram_slots2 = add;
        mp->vram_slots = s1 + add;
        mp->slot_to_expert.resize((size_t)mp->vram_slots, -1);
        mp->slot_last_use.assign((size_t)mp->vram_slots, 0);
        mp->slot_ready.assign((size_t)mp->vram_slots, 1);
        const int phase1 = std::min(add, 16);
        mp->restore_phase1_slots = phase1;
        for (int j = 0; j < add; ++j) {
            const int e = new_experts[(size_t)j];
            const int slot = s1 + j;
            mp->slot_to_expert[(size_t)slot] = e;
            mp->expert_to_slot[(size_t)e] = slot;
            mp->slot_ready[(size_t)slot] = 0;
        }
        std::vector<bool> in_vram((size_t)cfg_.num_experts, false);
        std::vector<bool> in_peer((size_t)cfg_.num_experts, false);
        for (int s = 0; s < mp->vram_slots; ++s) {
            int e = mp->slot_to_expert[(size_t)s];
            if (e >= 0 && e < cfg_.num_experts) in_vram[(size_t)e] = true;
        }
        mp->init_cache_stats(in_vram, in_peer, cfg_.num_experts);
        mp->lru_clock = 1;
        if (impl_->adapt.enabled) {
            mp->expert_usage.assign((size_t)cfg_.num_experts, 0.0f);
            mp->slot_used_chunk.assign((size_t)mp->vram_slots, 0);
            mp->slot_pinned.assign((size_t)mp->vram_slots, 0);
            mp->adapt_active = mp->vram_slots > 0 && !mp->pinned_mxfp4_no_host;
            if (mp->adapt_active && hot_ptr != nullptr && impl_->adapt.pin_frac > 0.0f) {
                nc_adapt_compute_pinned_slots(hot_ptr, cfg_.num_experts, mp->slot_to_expert, mp->vram_slots,
                                              impl_->adapt.pin_frac, mp->slot_pinned);
            }
        }
        if ((opts_.promote_thresh > 0 || impl_->adapt.enabled) && !mp->pinned_mxfp4_no_host) {
            cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming);
        }
        if (impl_->adapt.enabled) mp->adapt_active = mp->adapt_active && mp->promo_ev != nullptr;
        total_slots += mp->vram_slots;
        placement_.expert_vram_gib[0] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        host_gib += (double)mp->host_arena_bytes / (1024.0 * 1024.0 * 1024.0);
    }
    if (impl_->dyn_restore_ev1) { cudaEventDestroy(impl_->dyn_restore_ev1); impl_->dyn_restore_ev1 = nullptr; }
    if (impl_->dyn_restore_ev2) { cudaEventDestroy(impl_->dyn_restore_ev2); impl_->dyn_restore_ev2 = nullptr; }
    if (cudaEventCreateWithFlags(&impl_->dyn_restore_ev1, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&impl_->dyn_restore_ev2, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "keep-A: restore event create failed";
        return false;
    }
    cudaSetDevice(g.dev_id);
    auto issue_copy = [&](size_t i, int j) -> bool {
        MoeLayerWeights* mp = moes[i];
        int e = new_experts_by_layer[i][(size_t)j];
        int slot = mp->vram_slots1 + j;
        cudaError_t he = cudaMemcpyAsync(mp->gpu_slot_base(slot, mp->eb), mp->host_w1_p(e),
                                         mp->eb.total(), cudaMemcpyHostToDevice, g.copy_stream);
        if (he != cudaSuccess) { err = std::string("keep-A async H2D failed: ") + cudaGetErrorString(he); return false; }
        return true;
    };
    // Phase 1: the hottest B slots of every layer first; the rest are queued by a worker thread so
    // decode can begin (using A+phase1, CPU fallback for not-yet-ready slots) while phase 2 copies run.
    for (size_t i = 0; i < moes.size(); ++i) {
        const int add = (int)new_experts_by_layer[i].size();
        const int phase1 = std::min(add, 16);
        for (int j = 0; j < phase1; ++j) if (!issue_copy(i, j)) return false;
    }
    cudaEventRecord(impl_->dyn_restore_ev1, g.copy_stream);
    impl_->dyn_restore_ev1_done = false;
    impl_->dyn_restore_ev2_done = false;
    impl_->dyn_restore_ev2_ready.store(false, std::memory_order_release);
    impl_->dyn_restore_failed.store(false, std::memory_order_release);
    impl_->dyn_restore_cancel.store(false, std::memory_order_release);
    if (impl_->dyn_restore_thread.joinable()) impl_->dyn_restore_thread.join();
    {
        NcEngine::Impl* im = impl_.get();
        const int dev_id = g.dev_id;
        cudaStream_t cstream = g.copy_stream;
        std::vector<MoeLayerWeights*> moes_copy = moes;
        std::vector<std::vector<int>> pending = std::move(new_experts_by_layer);
        impl_->dyn_restore_thread = std::thread([im, dev_id, cstream, moes_copy, pending = std::move(pending)]() mutable {
            cudaSetDevice(dev_id);
            for (size_t i = 0; i < moes_copy.size(); ++i) {
                MoeLayerWeights* mp = moes_copy[i];
                const int add = (int)pending[i].size();
                for (int j = 16; j < add; ++j) {
                    if (im->dyn_restore_cancel.load(std::memory_order_acquire)) break;
                    const int e = pending[i][(size_t)j];
                    const int slot = mp->vram_slots1 + j;
                    cudaError_t he = cudaMemcpyAsync(mp->gpu_slot_base(slot, mp->eb), mp->host_w1_p(e),
                                                     mp->eb.total(), cudaMemcpyHostToDevice, cstream);
                    if (he != cudaSuccess) {
                        im->dyn_restore_failed.store(true, std::memory_order_release);
                        cudaGetLastError();
                        break;
                    }
                }
                if (im->dyn_restore_cancel.load(std::memory_order_acquire) ||
                    im->dyn_restore_failed.load(std::memory_order_acquire)) break;
            }
            if (!im->dyn_restore_cancel.load(std::memory_order_acquire) &&
                !im->dyn_restore_failed.load(std::memory_order_acquire)) {
                cudaEventRecord(im->dyn_restore_ev2, cstream);
            }
            im->dyn_restore_ev2_ready.store(true, std::memory_order_release);
        });
    }
    impl_->dyn_restore_async = true;
    placement_.vram_slots_per_moe[0] = (int)(total_slots / (long long)moes.size());
    placement_.total_vram_experts = (int)total_slots;
    placement_.total_peer_experts = 0;
    placement_.total_moe_experts = cfg_.num_moe_layers * cfg_.num_experts;
    placement_.expert_ram_gib = host_gib;
    impl_->workspace_mode = 0;
    impl_->workspace_tmax = impl_->dyn_decode_tmax;
    std::fprintf(stderr, "[nc dyn] kept prefill A segment: decode total %lld slots, avg %.1f slots/MoE (B extra up to %d/MoE, phase1=16), host arena %.2f GiB, async restore launched\n",
                 total_slots, (double)total_slots / (double)moes.size(), extra, host_gib);
    return true;
    return true;
}

bool NcEngine::switch_dyn_workspace(bool prefill, std::string& err) {
    if (!impl_ || !impl_->dyn_workspace) return true;
    const int target = prefill ? 1 : 0;
    if (impl_->workspace_mode == target && impl_->workspace_tmax > 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    for (auto& g : impl_->gpus) {
        if (g.stream) cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
    }
    const char* rmode = std::getenv("STRATA_DYN_RESTORE_MODE");
    const bool keep_a_mode = rmode && (std::strcmp(rmode, "keep_a") == 0 || std::strcmp(rmode, "overlap") == 0);
    if (!prefill && keep_a_mode && impl_->workspace_mode == 1 && impl_->workspace_tmax > 0) {
        std::string kerr;
        if (extend_dyn_decode_pool(kerr)) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[nc dyn] switched to decode workspace (keep-A): Tmax=%d, slots/MoE=%d, %.1f ms\n",
                         impl_->dyn_decode_tmax, placement_.vram_slots_per_moe[0], ms);
            return true;
        }
        std::fprintf(stderr, "[nc dyn] keep-A decode restore failed (%s); falling back to full rebuild\n", kerr.c_str());
        free_dyn_expert_pools();
        free_dyn_scratch();
        impl_->workspace_mode = -1;
        impl_->workspace_tmax = 0;
    }
    free_dyn_expert_pools();
    const int T = prefill ? impl_->dyn_prefill_chunk : impl_->dyn_decode_tmax;
    if (!alloc_dyn_scratch(T, target, err)) {
        free_dyn_scratch();
        return false;
    }
    if (!alloc_dyn_expert_pools(err)) {
        free_dyn_expert_pools();
        free_dyn_scratch();
        impl_->workspace_tmax = 0;
        impl_->workspace_mode = -1;
        return false;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[nc dyn] switched to %s workspace: Tmax=%d, slots/MoE=%d, %.1f ms\n",
                 prefill ? "prefill" : "decode", T, placement_.vram_slots_per_moe[0], ms);
    return true;
}

bool NcEngine::prepare_for_prefill(int tokens, std::string& err) {
    if (!impl_ || !impl_->dyn_workspace) return true;
    const int target = (tokens > impl_->dyn_decode_tmax) ? 1 : 0;
    if (impl_->workspace_mode == target && impl_->workspace_tmax > 0) return true;
    return switch_dyn_workspace(target == 1, err);
}

bool NcEngine::prepare_for_decode(std::string& err) {
    if (!impl_ || !impl_->dyn_workspace) return true;
    if (impl_->workspace_mode == 0 && impl_->workspace_tmax > 0) return true;
    return switch_dyn_workspace(false, err);
}

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::unload() {
    if (!impl_) return;
    nc_prof_print_summary(true);
    impl_->print_expert_cache_stats(placement_.eprof_loaded, true, placement_.eprof_mtp_loaded);
    if (!impl_->eprof_path.empty() && cfg_.num_moe_layers > 0 && cfg_.num_experts > 0) {
        std::vector<uint64_t> merged((size_t)cfg_.num_moe_layers * cfg_.num_experts, 0);
        std::vector<uint64_t> merged_mtp;
        Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged, &merged_mtp);
        const std::vector<uint64_t> prior_trunk = merged;
        const std::vector<uint64_t> prior_mtp = merged_mtp;
        bool any_new = false;
        int moe_idx = 0;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    const uint64_t h = bw.moe.profile_hits[(size_t)e];
                    if (h > 0) any_new = true;
                    uint64_t& dst = merged[(size_t)moe_idx * cfg_.num_experts + e];
                    dst = (dst * 7u) / 8u + h;
                }
            }
            moe_idx++;
        }
        bool write_mtp = !merged_mtp.empty();
        if (impl_->mtp.loaded && impl_->mtp.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
            if (merged_mtp.size() != (size_t)cfg_.num_experts)
                merged_mtp.assign((size_t)cfg_.num_experts, 0);
            for (int e = 0; e < cfg_.num_experts; ++e) {
                const uint64_t h = impl_->mtp.moe.profile_hits[(size_t)e];
                if (h > 0) any_new = true;
                uint64_t& dst = merged_mtp[(size_t)e];
                dst = (dst * 7u) / 8u + h;
            }
            write_mtp = true;
        }
        if (any_new) {
            Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged,
                                   write_mtp ? merged_mtp.data() : nullptr);
            const int E = cfg_.num_experts;
            const int rows = cfg_.num_moe_layers + (write_mtp ? 1 : 0);
            const size_t total = (size_t)rows * (size_t)E;
            std::vector<uint8_t> resident(total, 0);
            std::vector<uint64_t> heat(total, 0);
            int mi = 0;
            for (const auto& bw : impl_->blocks) {
                if (bw.spec.ffn != FfnKind::MOE) continue;
                if (mi < cfg_.num_moe_layers) {
                    for (int e = 0; e < E; ++e) {
                        const size_t idx = (size_t)mi * (size_t)E + (size_t)e;
                        const bool r = (e < (int)bw.moe.expert_to_slot.size() && bw.moe.expert_to_slot[(size_t)e] >= 0) ||
                                       (!bw.moe.peer_expert_to_slot.empty() && e < (int)bw.moe.peer_expert_to_slot.size() &&
                                        bw.moe.peer_expert_to_slot[(size_t)e] >= 0);
                        resident[idx] = r ? 1 : 0;
                        if (e < (int)bw.moe.profile_hits.size()) heat[idx] = bw.moe.profile_hits[(size_t)e];
                    }
                }
                ++mi;
            }
            if (write_mtp && impl_->mtp.loaded) {
                for (int e = 0; e < E; ++e) {
                    const size_t idx = (size_t)cfg_.num_moe_layers * (size_t)E + (size_t)e;
                    const bool r = (e < (int)impl_->mtp.moe.expert_to_slot.size() && impl_->mtp.moe.expert_to_slot[(size_t)e] >= 0) ||
                                   (!impl_->mtp.moe.peer_expert_to_slot.empty() && e < (int)impl_->mtp.moe.peer_expert_to_slot.size() &&
                                    impl_->mtp.moe.peer_expert_to_slot[(size_t)e] >= 0);
                    resident[idx] = r ? 1 : 0;
                    if (e < (int)impl_->mtp.moe.profile_hits.size()) heat[idx] = impl_->mtp.moe.profile_hits[(size_t)e];
                }
            }
            nc_write_learned_profile(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, write_mtp,
                                     resident, heat, prior_trunk, prior_mtp);
        }
    }
    impl_->eprof_path.clear();
    impl_->eprof_counts.clear();
    impl_->eprof_mtp_counts.clear();
    for (auto& g : impl_->gpus) {
        if (g.copy_stream) { cudaSetDevice(g.dev_id); cudaStreamSynchronize(g.copy_stream); }
    }
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    if (impl_->dyn_workspace) {
        for (auto& g : impl_->gpus) {
            if (g.stream) cudaStreamSynchronize(g.stream);
            if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        }
        free_dyn_scratch();
    }
    for (auto& g : impl_->gpus) g.free_all();
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->dyn_workspace = false;
    impl_->workspace_tmax = 0;
    impl_->workspace_mode = 0;
    impl_->dyn_prefill_chunk = 0;
    impl_->dyn_decode_tmax = 0;
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_emb_raw.reset();
    impl_->tok_emb_f32_tmp.clear();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->mmproj.unload();
    impl_->is_gguf = false;
    impl_->has_mtp_gguf = false;
    impl_->mtp_gguf_bpref.clear();
    impl_->checkpoints.clear();
    impl_->parked_session = NcLiveSessionSnap{};
    impl_->prefix_kv.clear();
    cur_pos_ = 0;
    active_tokens_.clear();
}

void NcEngine::prof_request_begin() {
    if (!impl_) return;
    nc_prof_request_begin();
    if (nc_eprof_stats_each_enabled()) impl_->reset_moe_cache_stats();
}

// NCEPROF2 (29-row, uint64 per layer/expert) is a fixed frequency format shared with existing tools; it cannot
// carry Qwen4 rank_learned_profile's separate resident/heat/prior fields without breaking readers. Keep the
// existing profile_hits lookup counts and 7/8 merge semantics (including NC_EPROF_SAVE_EACH and the MTP row);
// online adaptation uses the independent decayed expert_usage counters in MoeLayerWeights instead.
void NcEngine::save_eprof_now(bool reset_hits) {
    if (!impl_) return;
    if (impl_->eprof_path.empty() || cfg_.num_moe_layers <= 0 || cfg_.num_experts <= 0) return;
    std::vector<uint64_t> merged((size_t)cfg_.num_moe_layers * cfg_.num_experts, 0);
    std::vector<uint64_t> merged_mtp;
    Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged, &merged_mtp);
    const std::vector<uint64_t> prior_trunk = merged;
    const std::vector<uint64_t> prior_mtp = merged_mtp;
    bool any_new = false;
    int moe_idx = 0;
    for (auto& bw : impl_->blocks) {
        if (bw.spec.ffn != FfnKind::MOE) continue;
        if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
            for (int e = 0; e < cfg_.num_experts; ++e) {
                const uint64_t h = bw.moe.profile_hits[(size_t)e];
                if (h > 0) any_new = true;
                uint64_t& dst = merged[(size_t)moe_idx * cfg_.num_experts + e];
                dst = (dst * 7u) / 8u + h;
            }
        }
        moe_idx++;
    }
    bool write_mtp = !merged_mtp.empty();
    if (impl_->mtp.loaded && impl_->mtp.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
        if (merged_mtp.size() != (size_t)cfg_.num_experts)
            merged_mtp.assign((size_t)cfg_.num_experts, 0);
        for (int e = 0; e < cfg_.num_experts; ++e) {
            const uint64_t h = impl_->mtp.moe.profile_hits[(size_t)e];
            if (h > 0) any_new = true;
            uint64_t& dst = merged_mtp[(size_t)e];
            dst = (dst * 7u) / 8u + h;
        }
        write_mtp = true;
    }
    if (any_new) {
        Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged,
                               write_mtp ? merged_mtp.data() : nullptr);
        // Learned ranking sidecar (resident -> heat -> prior), Qwen4 rank_learned_profile semantics.
        {
            const int E = cfg_.num_experts;
            const int rows = cfg_.num_moe_layers + (write_mtp ? 1 : 0);
            const size_t total = (size_t)rows * (size_t)E;
            std::vector<uint8_t> resident(total, 0);
            std::vector<uint64_t> heat(total, 0);
            int mi = 0;
            for (auto& bw : impl_->blocks) {
                if (bw.spec.ffn != FfnKind::MOE) continue;
                if (mi < cfg_.num_moe_layers) {
                    for (int e = 0; e < E; ++e) {
                        const size_t idx = (size_t)mi * (size_t)E + (size_t)e;
                        const bool r = (e < (int)bw.moe.expert_to_slot.size() && bw.moe.expert_to_slot[(size_t)e] >= 0) ||
                                       (!bw.moe.peer_expert_to_slot.empty() && e < (int)bw.moe.peer_expert_to_slot.size() &&
                                        bw.moe.peer_expert_to_slot[(size_t)e] >= 0);
                        resident[idx] = r ? 1 : 0;
                        if (e < (int)bw.moe.profile_hits.size()) heat[idx] = bw.moe.profile_hits[(size_t)e];
                    }
                }
                ++mi;
            }
            if (write_mtp && impl_->mtp.loaded) {
                for (int e = 0; e < E; ++e) {
                    const size_t idx = (size_t)cfg_.num_moe_layers * (size_t)E + (size_t)e;
                    const bool r = (e < (int)impl_->mtp.moe.expert_to_slot.size() && impl_->mtp.moe.expert_to_slot[(size_t)e] >= 0) ||
                                   (!impl_->mtp.moe.peer_expert_to_slot.empty() && e < (int)impl_->mtp.moe.peer_expert_to_slot.size() &&
                                    impl_->mtp.moe.peer_expert_to_slot[(size_t)e] >= 0);
                    resident[idx] = r ? 1 : 0;
                    if (e < (int)impl_->mtp.moe.profile_hits.size()) heat[idx] = impl_->mtp.moe.profile_hits[(size_t)e];
                }
            }
            nc_write_learned_profile(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, write_mtp,
                                     resident, heat, prior_trunk, prior_mtp);
        }
        std::fprintf(stderr, "[nc eprof] request-end profile save: %d trunk layers%s (+learned)\n",
                     cfg_.num_moe_layers, write_mtp ? " + MTP" : "");
        std::fflush(stderr);
    }
    if (reset_hits) {
        for (auto& bw : impl_->blocks) {
            if (bw.spec.ffn == FfnKind::MOE && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts)
                std::fill(bw.moe.profile_hits.begin(), bw.moe.profile_hits.end(), 0);
        }
        if (impl_->mtp.loaded && impl_->mtp.moe.profile_hits.size() == (size_t)cfg_.num_experts)
            std::fill(impl_->mtp.moe.profile_hits.begin(), impl_->mtp.moe.profile_hits.end(), 0);
    }
}

void NcEngine::prof_request_end(const char* label) {
    if (!impl_) return;
    if (impl_->dyn_workspace && impl_->workspace_mode == 1) {
        std::string werr;
        if (!switch_dyn_workspace(false, werr)) {
            std::fprintf(stderr, "[nc dyn] decode workspace restore failed at request end: %s\n", werr.c_str());
        }
    }
    nc_prof_request_end(label);
    if (nc_eprof_stats_each_enabled())
        impl_->print_expert_cache_stats(placement_.eprof_loaded, true, placement_.eprof_mtp_loaded);
    static const bool save_each = []() {
        const char* v = std::getenv("NC_EPROF_SAVE_EACH");
        if (!v || !*v) return false;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "no") != 0;
    }();
    if (save_each) save_eprof_now(true);
}

NcHostLink nc_probe_host_link(int dev) {
    NcHostLink r;
    if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return r; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        r.total_mem = prop.totalGlobalMem;
        r.sm_version = prop.major * 10 + prop.minor;
    }
    constexpr size_t kBig = 64ull << 20;
    constexpr size_t kSmall = 4096;
    void* h = nullptr;
    void* d = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = cudaMallocHost(&h, kBig) == cudaSuccess && cudaMalloc(&d, kBig) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    if (ok) {
        std::memset(h, 0, kBig);
        ok = cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;                                   // warm-up
        std::vector<float> ms_runs;
        for (int i = 0; ok && i < 3; ++i) {
            float ms = 0.0f;
            ok = cudaEventRecord(e0, s) == cudaSuccess &&
                 cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
            if (ok) ms_runs.push_back(ms);
        }
        std::vector<double> us;
        for (int i = 0; ok && i < 21; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(h, d, kSmall, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (ok && ms_runs.size() == 3 && !us.empty()) {
            std::sort(ms_runs.begin(), ms_runs.end());
            std::sort(us.begin(), us.end());
            if (ms_runs[1] > 0.0f) {
                r.h2d_gbs = (double)kBig / 1e9 / (ms_runs[1] / 1e3);
                r.d2h_small_us = us[us.size() / 2];
                r.ok = true;
            }
        }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (s) cudaStreamDestroy(s);
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    cudaGetLastError();
    return r;
}

bool NcEngine::load(const NcEngineOpts& opts, std::string& err) {
    unload();
    opts_ = opts;
    impl_->adapt = nc_adapt_config_from_env(opts.elastic);
    impl_->adapt_chunk_epoch = 0;
    impl_->adapt_rows_since_round = 0;
    impl_->adapt_round = 0;
    if (impl_->adapt.requested && opts.elastic) {
        std::fprintf(stderr, "[nc adapt] disabled: --elastic is not supported by the adaptive expert cache; "
                             "using the legacy promotion path\n");
    }
    {
        const char* eg = std::getenv("STRATA_NC_CUDA_GRAPH");   // used only when --cuda-graph is not given
        impl_->seg_graphs_on = opts.cuda_graph >= 0 ? opts.cuda_graph != 0 : (eg != nullptr && std::atoi(eg) != 0);
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        if (impl_->seg_graphs_on) {
            std::fprintf(stderr, "[nc] --cuda-graph requires ROCm 6.2+ (hipEventRecordExternal); disabled on this HIP build\n");
            impl_->seg_graphs_on = false;
        }
#endif
        if (impl_->seg_graphs_on) std::fprintf(stderr, "[nc] --cuda-graph: GDP decode / verify segments run as CUDA graphs\n");
    }
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    if (opts.kv_type != NcKvType::BF16 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if (opts.load_mtp && !opts.mtp_dir.empty()) {
        if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
            if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    impl_->max_eb_total = impl_->eb.total();
    impl_->gpu_buckets.resize((size_t)cfg_.num_experts);
    impl_->peer_buckets.resize((size_t)cfg_.num_experts);
    impl_->cpu_buckets.resize((size_t)cfg_.num_experts);
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->kquant_linear_count = 0;
    impl_->kquant_expert_count = 0;
    impl_->sk_expert_count = 0;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
#if !defined(STRATA_USE_HIP)
        // Reserve a fixed 32 MiB cuBLAS workspace up front so runtime elastic KV growth never causes
        // on-demand cuBLAS workspace cudaMalloc failures for new prefill shapes (#10711).
        if (cudaMalloc(&g.d_cublas_ws, 32u << 20) == cudaSuccess) {
            cublasSetWorkspace(g.cublas, g.d_cublas_ws, 32u << 20);
        } else {
            cudaGetLastError();
            g.d_cublas_ws = nullptr;
        }
#endif
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);

    if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        const int auto_split = (impl_->is_gguf && !(opts.load_mtp && cfg_.has_mtp)) ? 20 : 21;
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = auto_split;
        placement_.block_start[1] = auto_split;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     impl_->is_gguf ? "native GGUF" : "Safetensors",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    bool dyn_workspace = false;
    {
        const char* de = std::getenv("STRATA_DYNAMIC_WORKSPACE");
        dyn_workspace = de && *de && std::atoi(de) != 0;
    }
    int dyn_decode_tmax = 2048;
    {
        const char* dc = std::getenv("STRATA_DECODE_CHUNK");
        if (dc && *dc) { int v = std::atoi(dc); if (v >= 256) dyn_decode_tmax = v; }
    }
    int dyn_prefill_chunk = 0;
    if (dyn_workspace) {
        if (n_gpus != 1 || opts.peer_device >= 0 || opts.elastic || opts.load_mtp || !impl_->is_gguf ||
            !(opts.promote_thresh > 0 || impl_->adapt.enabled)) {
            std::fprintf(stderr, "[nc dyn] disabled: requires single GPU, GGUF, no peer/elastic/MTP, host expert arena enabled\n");
            dyn_workspace = false;
        }
    }
    int Tmax = opts.max_chunk;
    if (dyn_workspace) {
        dyn_prefill_chunk = (opts.max_chunk > dyn_decode_tmax) ? opts.max_chunk : 16384;
        Tmax = dyn_decode_tmax;
        impl_->dyn_workspace = true;
        impl_->dyn_decode_tmax = dyn_decode_tmax;
        impl_->dyn_prefill_chunk = dyn_prefill_chunk;
        impl_->workspace_tmax = Tmax;
        impl_->workspace_mode = 0;
        if (!opts.quiet) {
            std::fprintf(stderr, "[nc dyn] enabled: decode Tmax=%d, prefill chunk=%d\n", Tmax, dyn_prefill_chunk);
        }
    } else if (Tmax <= 0) {
        size_t sum_free_b = 0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[(size_t)gi]));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        const size_t main_free_b = sum_free_b;
        if (opts.peer_device >= 0) {
            NC_CUDA_CHECK(cudaSetDevice(opts.peer_device));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        // Dense weights only: routed experts (roughly 9/10 of the GGUF, kept in host RAM / streamed into
        // the leftover expert pool after dense+KV+scratch) are not a pre-load VRAM requirement. Counting
        // the whole model here made headroom 0 on a 24 GiB card and pinned auto-chunk to the allow_1024 tier.
        size_t model_bytes = 0;
        if (impl_->is_gguf) {
            for (const auto& kv : impl_->gguf.tensors()) {
                const std::string& nm = kv.first;
                if (nm.find(".ffn_up_exps.") != std::string::npos ||
                    nm.find(".ffn_down_exps.") != std::string::npos) continue;
                model_bytes += (size_t)kv.second.nbytes;
            }
        } else {
            for (const auto& kv : impl_->st.tensors) {
                if (kv.first.find(".experts.") != std::string::npos) continue;
                model_bytes += kv.second.nbytes;
            }
        }
        const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts.kv_type);
        const size_t kv_layers = (size_t)cfg_.num_dsa_layers + (opts.load_mtp ? 1u : 0u);
        const size_t kv_est = (size_t)opts.max_ctx * kv_layers *
                              (2u * kv_row_b + (size_t)cfg_.dsa_head_dim * 2u);
        // Tmax-scaled activation / dequant scratch estimate mirroring the allocations in load() below.
        const size_t Hc = (size_t)cfg_.dim, Rc = (size_t)cfg_.num_residuals;
        const size_t Lc = (size_t)cfg_.expert_latent_dim, Ic = (size_t)cfg_.expert_hidden_dim;
        const size_t Kc = (size_t)cfg_.num_experts_per_tok, Ec = (size_t)cfg_.num_experts;
        const size_t nh = (size_t)cfg_.n_heads, hd = (size_t)cfg_.head_dim;
        const size_t dh = (size_t)cfg_.dsa_head_dim, dnh = (size_t)cfg_.dsa_n_heads;
        const size_t gdp_fused_N = (size_t)(cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                            + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder);
        const size_t dsa_fused_N = nh * hd + 2u * (size_t)cfg_.n_kv_heads * hd + dh + dnh;
        size_t per_tok_b = 0;
        per_tok_b += Rc * Hc * 4u;                                              // d_streams
        per_tok_b += 8u * Hc * 2u;                                              // emb_in..routed_out
        per_tok_b += (gdp_fused_N + dsa_fused_N) * 2u;                          // fused staging
        per_tok_b += (2u * (size_t)cfg_.gdp_q_dim() + 2u * (size_t)cfg_.gdp_k_dim() + 2u * (size_t)cfg_.gdp_v_dim()
                      + 3u * (size_t)cfg_.gdp_o_dim() + (size_t)cfg_.gdp_n_v_heads
                      + (size_t)cfg_.gdp_n_v_heads * (size_t)cfg_.gdp_num_householder) * 2u;
        per_tok_b += (2u * nh * hd + 2u * hd + Hc + dnh * dh + 2u * dh + dnh) * 2u;
        per_tok_b += (size_t)cfg_.dsa_topk * 4u;
        per_tok_b += (nh * hd * 4u + nh * 2u * 4u) * 2u;                        // attn split O + max/den (>=64 rows)
        per_tok_b += (size_t)cfg_.hidden_dim * 2u + Ic * 2u;
        per_tok_b += Ec * 4u + Kc * 4u + Kc * 4u;
        per_tok_b += Lc * 2u + 3u * Lc * 4u + Lc * 2u;
        per_tok_b += Kc * Ic * 2u;                                              // d_moe_inter
        per_tok_b += Kc * (4u * sizeof(void*) + 4u + sizeof(GpuExpertGroup));
        if (impl_->is_gguf) {
            per_tok_b += nc_act_img_col_bytes((int)Lc);
            per_tok_b += Kc * nc_act_img_col_bytes((int)Lc);
            per_tok_b += Kc * nc_act_img_col_bytes((int)Ic);
        }
        per_tok_b += Hc * 2u;                                                   // d_final_h
        if (opts.load_mtp) per_tok_b += (2u * Hc + Hc + Hc) * 2u;              // d_mtp_concat/x/res
        size_t max_linear_N = std::max({(size_t)cfg_.hidden_dim, Ic, Ec, Lc,
                                        nh * hd, gdp_fused_N, dsa_fused_N});
        if (!impl_->is_gguf) max_linear_N = std::max(max_linear_N, (size_t)cfg_.vocab_size);
        const size_t max_nk = Hc * max_linear_N;
        const size_t linear_io_est = max_linear_N + Hc;
        auto est_scratch_b = [&](int T) -> size_t {
            const size_t t = (size_t)T;
            const size_t per_gpu = t * per_tok_b + 6u * (size_t)cfg_.vocab_size * 4u
                                 + (size_t)std::min(T, 32) * (size_t)opts.max_ctx * 4u
                                 + ((size_t)2052 + (size_t)opts.max_ctx) * 4u
                                 + std::max(2u * max_nk, 4u * t * linear_io_est);
            return (size_t)n_gpus * per_gpu;
        };
        const size_t safety_b = 1ULL << 30;
        auto fits_chunk = [&](int T) -> bool {
            const size_t need_b = model_bytes + kv_est + est_scratch_b(T) + safety_b;
            return main_free_b > need_b;
        };
        const bool allow_1024 = (opts.peer_device >= 0 || n_gpus > 1 || sum_free_b >= (20ULL << 30));
        // Auto picks 2048 / 1024; 4096 stays available through an explicit --chunk.
        if (fits_chunk(2048)) Tmax = 2048;
        else if (fits_chunk(1024)) Tmax = 1024;
        else if (allow_1024 && sum_free_b >= (12ULL << 30) && fits_chunk(256)) Tmax = 1024;
        else Tmax = 256;
    }
    opts_.max_chunk = dyn_workspace ? dyn_prefill_chunk : Tmax;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, (size_t)Tmax * H * sizeof(uint16_t)));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads, err))) return false;
        const size_t idx_tile_rows = (size_t)std::min(Tmax, GpuCtx::IDX_TILE);
        if (!(g.d_idx_scores       = g.dev_alloc<float>(idx_tile_rows * (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>((size_t)2052 + (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk         = g.dev_alloc<int32_t>((size_t)Tmax * cfg_.dsa_topk, err))) return false;
        const size_t max_split_slots = std::max<size_t>((size_t)Tmax, 256u);
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.hidden_dim, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * I, err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (impl_->is_gguf) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            if (!(g.d_act_q8       = g.dev_alloc<uint8_t>((size_t)6 * nc_act_img_col_bytes(max_act_k), err))) return false;
            if (!(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        const size_t sd2h_cap = Impl::single_d2h_ids_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + Impl::single_d2h_wts_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + (size_t)GpuCtx::SINGLE_D2H_MAX_T * (size_t)L * sizeof(float);
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(sd2h_cap, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_router_d2h, sd2h_cap));
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        if (!(g.d_group_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.adapt_done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->gdp_states.resize((size_t)cfg_.num_gdp_layers);
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err, true)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                bool stacked = false;
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (opts.load_mtp || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_gguf) {
            if (!impl_->gguf_upload_f32(gl, "hc_head_read.weight", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        }
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(gl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)6 * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(64, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>(64, err))) return false;
        if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>(1, err))) return false;
        if (!(gl.d_cand_val     = gl.dev_alloc<float>(1024, err))) return false;
        if (!(gl.d_cand_id      = gl.dev_alloc<int32_t>(1024 + 64, err))) return false;

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool use_gguf_mtp = impl_->has_mtp_gguf || embedded_mtp;
        if (opts.load_mtp && cfg_.has_mtp && (use_gguf_mtp || impl_->st.find("mtp_linear.weight"))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (use_gguf_mtp) {
                const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
                const std::string bp = impl_->has_mtp_gguf
                    ? impl_->mtp_gguf_bpref
                    : ("blk." + std::to_string(cfg_.gguf_mtp_block));
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->gguf_upload_linear(msrc, gl, bp + ".nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_load_dsa(msrc, gl, bp, cfg_, m.dsa, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(msrc, gl, bp, cfg_, m.moe, err, false)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            if (!impl_->alloc_dsa_cache(gl, m.cache, cfg_, opts, err)) return false;
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate reusable FP8/K-quant prefill dequant scratch (sm_80+), Turing sm_75 FP16-TC scratch, or Pascal sm_61 FP32-SIMT scratch + promo ring
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        const size_t f32_io_need = (size_t)2 * (size_t)Tmax * g.max_linear_io;
        if (nc_use_fp32_prefill(g.dev_id)) {
            need = (std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io) * 2u;
        } else if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            need = std::max(max_q, f32_io_need);
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        // Exact FP32 WY chunked GDP prefill scratch: reuse d_fp8_deq or d_idx_scores at 0 extra VRAM when large enough,
        // else allocate a compact 64-tok sub-batch workspace (~18 MiB for Nano, ~30 MiB for Flash).
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, cfg_.gdp_n_v_heads);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, cfg_.gdp_n_v_heads);
            const size_t idx_bytes = (size_t)std::min(Tmax, GpuCtx::IDX_TILE) * (size_t)opts.max_ctx * sizeof(float);
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
            } else if (g.d_idx_scores != nullptr && idx_bytes >= wy_min) {
                g.d_gdp_wy = g.d_idx_scores;
                g.gdp_wy_bytes = idx_bytes;
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
            } else {
                err.clear(); // non-fatal: fall back seamlessly to sequential k_gdp_recurrence_128x8
            }
            // Warm cuBLAS strided-batched FP32 SGEMM handle once at load so first pp512 never pays ~50ms cold init!
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr) {
                float* wf = static_cast<float*>(g.d_gdp_wy);
                const float one = 1.0f, zero = 0.0f;
                cudaMemsetAsync(wf, 0, 768u * sizeof(float), g.stream);
                cublasSetStream(g.cublas, g.stream);
                cublasSgemmStridedBatched(g.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          16, 16, 16, &one,
                                          wf, 16, 256,
                                          wf + 256, 16, 256,
                                          &zero,
                                          wf + 512, 16, 256, 1);
                cudaStreamSynchronize(g.stream);
            }
        }
        // NC_GDP_OPT=1/2 opt-in GDP precompute scratch (q_hat + k_hat + decay_f + beta_f, all f32):
        // 4 * Tmax * n_v_heads * (128 * (1 + n_hh) + (1 + n_hh)) bytes = 49,536 B/token for H=24, n_hh=3
        // (96.75 MiB at Tmax=2048). Aliased onto d_fp8_deq when it is large enough: d_fp8_deq is dead between the
        // GDP input linears / split and the final wo linear, and is >= m*Tmax*(N+K) bf16 bytes (>=177 MiB at
        // Tmax=2048 for this model), so the normal path adds 0 VRAM. Otherwise falls back to a dedicated alloc;
        // if that also fails the opt-in path simply stays disabled (baseline recurrence).
        {
            const char* opt_env = std::getenv("NC_GDP_OPT");
            const bool opt_on = opt_env && *opt_env &&
                std::strcmp(opt_env, "0") != 0 && std::strcmp(opt_env, "off") != 0 &&
                std::strcmp(opt_env, "false") != 0 && std::strcmp(opt_env, "no") != 0;
            if (opt_on && cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && (cfg_.gdp_v_head_dim & 7) == 0) {
                const size_t opt_floats = nc_gdp_opt_scratch_floats(Tmax, cfg_.gdp_n_v_heads, cfg_.gdp_num_householder);
                const size_t opt_bytes = opt_floats * sizeof(float);
                if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= opt_bytes) {
                    g.d_gdp_opt = reinterpret_cast<float*>(g.d_fp8_deq);
                    g.gdp_opt_bytes = opt_bytes;
                    std::fprintf(stderr, "[nc] GDP opt precompute scratch: %.2f MiB aliased onto d_fp8_deq (0 extra VRAM)\n",
                                 (double)opt_bytes / (1024.0 * 1024.0));
                } else if ((g.d_gdp_opt = g.dev_alloc<float>(opt_floats, err)) != nullptr) {
                    g.gdp_opt_bytes = opt_bytes;
                    std::fprintf(stderr, "[nc] GDP opt precompute scratch: %.2f MiB dedicated allocation\n",
                                 (double)opt_bytes / (1024.0 * 1024.0));
                } else {
                    err.clear();
                    std::fprintf(stderr, "[nc] GDP opt disabled: precompute scratch allocation failed\n");
                }
            }
        }
        if ((opts.promote_thresh > 0 || impl_->adapt.enabled) && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
        const char* pcie_cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        const int pcie_cold_mode = pcie_cold_env ? std::atoi(pcie_cold_env) : -1; // -1=auto, 0=off, 1=force
        const char* cold_min_env = std::getenv("STRATA_PCIE_COLD_MIN_T");
        const int cold_min_override = cold_min_env ? std::atoi(cold_min_env) : -1;
        bool enable_cold_stage = false;
        int cold_min_t = 32;
        if (Tmax >= 32 && (nc_tc_ok(g.sm_version) || impl_->kquant_expert_count > 0) && impl_->max_eb_total > 0 && !impl_->blocks.empty()) {
            const int eff_cpu_thr = (opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads();
            if (pcie_cold_mode > 0) {
                enable_cold_stage = true;
                cold_min_t = (impl_->kquant_expert_count > 0 && !nc_tc_ok(g.sm_version)) ? 1 : 32;
                std::fprintf(stderr, "[nc]   GPU %d cold-expert GPU prefill FORCED ON (STRATA_PCIE_COLD_PREFILL=%d, min_t=%d, CPU=%d thr)\n",
                             g.dev_id, pcie_cold_mode, cold_min_t, eff_cpu_thr);
            } else if (pcie_cold_mode == 0) {
                std::fprintf(stderr, "[nc]   GPU %d cold-expert GPU prefill FORCED OFF (STRATA_PCIE_COLD_PREFILL=0, CPU=%d thr)\n",
                             g.dev_id, eff_cpu_thr);
            } else if (pcie_cold_mode < 0 && opts.peer_device < 0) {
                // Stabilized pinned H2D PCIe bandwidth probe (#11477): warmup + best of 5 x 32 MiB copies so transient
                // scheduler/PCIe-power-state jitter does not flip cold-expert GPU prefill ON/OFF between starts.
                constexpr size_t PROBE_B = 32ULL << 20;
                constexpr int PROBE_REPS = 5;
                void *h_pr = nullptr, *d_pr = nullptr;
                if (cudaMallocHost(&h_pr, PROBE_B) == cudaSuccess && cudaMalloc(&d_pr, PROBE_B) == cudaSuccess) {
                    std::memset(h_pr, 0, PROBE_B);
                    cudaEvent_t pe0 = nullptr, pe1 = nullptr;
                    cudaEventCreate(&pe0);
                    cudaEventCreate(&pe1);
                    // Warmup copy to wake PCIe link from L0s/L1 power saving
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    (void)cudaStreamSynchronize(g.copy_stream);
                    double best_gbps = 0.0;
                    for (int rep = 0; rep < PROBE_REPS; ++rep) {
#if defined(STRATA_USE_HIP)
                        const auto t0 = std::chrono::steady_clock::now();
                        cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const double ms_rep = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
#else
                        cudaEventRecord(pe0, g.copy_stream);
                        cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                        cudaEventRecord(pe1, g.copy_stream);
                        cudaEventSynchronize(pe1);
                        float ms_f = 0.0f;
                        cudaEventElapsedTime(&ms_f, pe0, pe1);
                        const double ms_rep = (double)ms_f;
#endif
                        if (ms_rep > 1e-3) {
                            const double cur = (double)PROBE_B / (ms_rep * 1e6);
                            if (cur > best_gbps) best_gbps = cur;
                        }
                    }
                    const double gbps = best_gbps;
                    cudaEventDestroy(pe0);
                    cudaEventDestroy(pe1);
                    if (gbps >= 36.0) {
                        enable_cold_stage = true;
                        cold_min_t = 32;
                    } else if (gbps >= 22.0 && Tmax >= 512 && eff_cpu_thr <= 12) {
                        enable_cold_stage = true;
                        cold_min_t = 512;
                    }
                    std::fprintf(stderr, "[nc]   GPU %d PCIe H2D probe: %.1f GB/s (best of %dx32 MiB, CPU=%d thr) -> cold-expert GPU prefill %s\n",
                                 g.dev_id, gbps, PROBE_REPS, eff_cpu_thr, enable_cold_stage ? "ON" : "OFF (CPU AVX2)");
                }
                if (d_pr) cudaFree(d_pr);
                if (h_pr) cudaFreeHost(h_pr);
            }
        }
        if (enable_cold_stage && cold_min_override >= 0) cold_min_t = cold_min_override;
        if (enable_cold_stage) {
            const int cslots = std::clamp((int)((32ULL << 20) / impl_->max_eb_total), 4, 32);
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            bool ok_cold = true;
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
                if (cudaMallocHost(&g.h_cold_stage[bi], (size_t)cslots * impl_->max_eb_total) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_groups[bi], max_tk * sizeof(GpuExpertGroup)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_tok[bi], max_tk * sizeof(int32_t)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_wt[bi], max_tk * sizeof(float)) != cudaSuccess ||
                    !(g.d_cold_stage[bi]  = g.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total, err)) ||
                    !(g.d_cold_groups[bi] = g.dev_alloc<GpuExpertGroup>(max_tk, err)) ||
                    !(g.d_cold_tok[bi]    = g.dev_alloc<int32_t>(max_tk, err)) ||
                    !(g.d_cold_wt[bi]     = g.dev_alloc<float>(max_tk, err))) {
                    ok_cold = false;
                    err.clear();
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_copy[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_compute[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_compute[bi], g.stream));
            }
            if (ok_cold) {
                g.cold_stage_slots = cslots;
                g.cold_stage_min_t = cold_min_t;
            }
        }
    }

    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_group_pkt       = p.dev_alloc<GpuGroupPacket>(PeerCtx::GROUP_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_group_pkt, (size_t)PeerCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    if (impl_->dyn_workspace) {
        if (!alloc_dyn_scratch(Tmax, 0, err)) return false;
    }
    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts,
                                                    impl_->eprof_counts, &impl_->eprof_mtp_counts);
    // Prefer the learned ranked sidecar (resident -> heat -> prior) when present; NCEPROF2 remains the
    // count-merge file for saving/backward compatibility.
    if (placement_.eprof_loaded && !impl_->eprof_path.empty()) {
        std::vector<uint64_t> learned_trunk, learned_mtp;
        bool learned_has_mtp = false;
        if (nc_learned_read(impl_->eprof_path + ".learned", cfg_.num_moe_layers, cfg_.num_experts,
                            learned_trunk, &learned_mtp, &learned_has_mtp)) {
            impl_->eprof_counts = std::move(learned_trunk);
            impl_->eprof_mtp_counts = std::move(learned_mtp);
            placement_.eprof_loaded = true;
            std::fprintf(stderr, "[nc eprof] learned profile loaded (resident->heat->prior, rows=%d)\n",
                         cfg_.num_moe_layers + (learned_has_mtp ? 1 : 0));
        }
    }
    placement_.eprof_mtp_loaded = impl_->mtp.loaded && placement_.eprof_loaded &&
        impl_->eprof_mtp_counts.size() == (size_t)cfg_.num_experts;
    if (placement_.eprof_mtp_loaded) {
        // A newly-created MTP eprof row may contain only a few requests while the trunk rows
        // still hold old counts.  Do not let the per-layer slot allocator starve MTP: treat a
        // row whose total is < 5% of the average trunk row as not ready and keep uniform MTP slots.
        unsigned long long mtp_sum = 0;
        for (uint64_t c : impl_->eprof_mtp_counts) mtp_sum += c;
        unsigned long long trunk_sum = 0;
        for (uint64_t c : impl_->eprof_counts) trunk_sum += c;
        const unsigned long long trunk_avg = cfg_.num_moe_layers > 0 ? trunk_sum / (unsigned long long)cfg_.num_moe_layers : 0;
        if (trunk_avg > 0 && mtp_sum * 20ULL < trunk_avg) {
            std::fprintf(stderr, "[nc eprof] MTP profile too small (%llu vs avg trunk %llu); uniform MTP slots this run\n",
                         mtp_sum, trunk_avg);
            placement_.eprof_mtp_loaded = false;
        }
    }

    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int pinned_slots_total = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) gpu_moes.push_back({&impl_->mtp.moe, -1});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_granularity(g.dev_id);
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        int slots_per_layer = 0;
        if (!gpu_moes.empty()) {
            size_t sum_eb = 0;
            for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
            if (sum_eb > 0) slots_per_layer = (int)(avail_b / sum_eb);
            slots_per_layer = std::min(slots_per_layer, cfg_.num_experts);
        }
        // Per-layer slot table: uniform by default; with eprof loaded and a single
        // homogeneous, non-elastic, non-peer placement, redistribute the same total
        // GPU slot budget across layers by marginal expert frequency.
        std::vector<int> layer_slots(gpu_moes.size(), slots_per_layer);
        bool per_layer_eprof_slots = false;
        if (!gpu_moes.empty() && slots_per_layer > 0 && placement_.eprof_loaded &&
            !opts.elastic && !impl_->peer.active()) {
            bool same_eb = true;
            const size_t eb0 = gpu_moes[0].first->eb.total();
            for (const auto& pr : gpu_moes) {
                if (pr.first->eb.total() != eb0) { same_eb = false; break; }
            }
            if (same_eb) {
                std::vector<const uint64_t*> rows(gpu_moes.size(), nullptr);
                bool any_row = false;
                for (size_t i = 0; i < gpu_moes.size(); ++i) {
                    const int mi = gpu_moes[i].second;
                    if (mi >= 0 && mi < cfg_.num_moe_layers &&
                        impl_->eprof_counts.size() >= (size_t)(mi + 1) * (size_t)cfg_.num_experts) {
                        rows[i] = impl_->eprof_counts.data() + (size_t)mi * (size_t)cfg_.num_experts;
                        any_row = true;
                    } else if (mi < 0 && placement_.eprof_mtp_loaded &&
                               impl_->eprof_mtp_counts.size() == (size_t)cfg_.num_experts) {
                        rows[i] = impl_->eprof_mtp_counts.data();
                        any_row = true;
                    }
                }
                if (any_row) {
                    const int total_slots = slots_per_layer * (int)gpu_moes.size();
                    auto alloc = nc_alloc_slots_by_layer(rows, cfg_.num_experts, total_slots,
                                                         slots_per_layer, /*min_slots=*/8);
                    if (alloc.size() == gpu_moes.size()) {
                        layer_slots = alloc;
                        per_layer_eprof_slots = true;
                    }
                }
            }
        }
        if (per_layer_eprof_slots && !opts.quiet) {
            int mn = layer_slots[0], mx = layer_slots[0];
            long long sum = 0;
            for (int sl : layer_slots) { mn = std::min(mn, sl); mx = std::max(mx, sl); sum += sl; }
            std::fprintf(stderr,
                         "[nc eprof] GPU %d per-layer expert slots: %zu layer(s), total=%lld, min=%d, avg=%.1f, max=%d (uniform=%d, min_slots=8)\n",
                         g.dev_id, layer_slots.size(), sum, mn,
                         (double)sum / (double)layer_slots.size(), mx, slots_per_layer);
        }
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            size_t total_exp_bytes = 0;
            for (auto& pr : gpu_moes) {
                MoeLayerWeights* mp = pr.first;
                g.elastic_moes.push_back(mp);
                g.elastic_moe_off.push_back(total_exp_bytes);
                g.elastic_moe_max_slots.push_back(slots_per_layer);
                total_exp_bytes += (size_t)slots_per_layer * mp->eb.total();
            }
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
        }
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        for (size_t li = 0; li < gpu_moes.size(); ++li) {
            auto& pr = gpu_moes[li];
            MoeLayerWeights* mp = pr.first;
            const int mi = pr.second;
            const int slots_this_layer = layer_slots[li];
            mp->moe_layer_index = mi;
            const uint64_t* hot_ptr = nullptr;
            if (placement_.eprof_loaded) {
                if (mi >= 0 && mi < cfg_.num_moe_layers &&
                    impl_->eprof_counts.size() >= (size_t)(mi + 1) * (size_t)cfg_.num_experts) {
                    hot_ptr = impl_->eprof_counts.data() + (size_t)mi * (size_t)cfg_.num_experts;
                } else if (mi < 0 && placement_.eprof_mtp_loaded) {
                    hot_ptr = impl_->eprof_mtp_counts.data();
                }
            }
            const bool use_gguf_exp = (mp->gguf_src != nullptr);
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, slots_this_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, slots_this_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr);
            if (!ok) return false;
            if ((opts.promote_thresh > 0 || impl_->adapt.enabled) && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            if (impl_->adapt.enabled) {
                const int E = cfg_.num_experts;
                mp->expert_usage.assign((size_t)E, 0.0f);
                mp->slot_used_chunk.assign((size_t)mp->vram_slots, 0);
                mp->slot_pinned.assign((size_t)mp->vram_slots, 0);
                mp->adapt_active = mp->vram_slots > 0 && !mp->pinned_mxfp4_no_host && mp->promo_ev != nullptr;
                if (mp->adapt_active && hot_ptr != nullptr && impl_->adapt.pin_frac > 0.0f) {
                    nc_adapt_compute_pinned_slots(hot_ptr, E, mp->slot_to_expert, mp->vram_slots,
                                                  impl_->adapt.pin_frac, mp->slot_pinned);
                    for (uint8_t pv : mp->slot_pinned) pinned_slots_total += (int)pv;
                }
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);
    if (impl_->adapt.enabled) {
        std::fprintf(stderr,
                     "[nc adapt] enabled: every=%d swaps=%d decay=%.2f min_gain=%.2f min_usage=%.2f "
                     "pin_frac=%.2f pinned_slots=%d\n",
                     impl_->adapt.every, impl_->adapt.swaps, (double)impl_->adapt.decay,
                     (double)impl_->adapt.min_gain, (double)impl_->adapt.min_usage,
                     (double)impl_->adapt.pin_frac, pinned_slots_total);
        std::fflush(stderr);
    }

    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t keep_b = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            placement_.dense_gib[(size_t)gi] += (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, (double)cached_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        impl_->suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
            min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
        impl_->suffix_drafter->configure_from_env();
        impl_->suffix_synced_len = 0;
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }
    reset_state();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d SK=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | eprof_mtp=%d | kv=%s | chunk=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, (int)placement_.eprof_mtp_loaded,
                     nc_kv_type_name(opts.kv_type), opts_.max_chunk);
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
#if defined(STRATA_USE_HIP)
            // HIP reports gfx1100 as compute capability 11.0 (sm_110) and nc_device_has_bf16_tc() would label it
            // BF16-TC although the nvcuda::wmma tensor-core kernels are compiled out on HIP (nc_tc_ok() is false).
            const char* pf_tag = "HIP";
#else
            const char* pf_tag = nc_use_fp32_prefill(g.dev_id) ? "FP32-SIMT"
                               : (g.has_bf16_tc ? "BF16-TC" : "FP16-TC");
#endif
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
    }
    return true;
}

void NcEngine::reset_state() {
    cur_pos_ = 0;
    active_tokens_.clear();
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    nc_mtp_adaptive_reset(impl_->mtp_adapt, opts_.mtp_depth);
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
        }
    }
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    impl_->shrink_kv_to_init(cfg_, opts_, stats_);
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
}

bool NcEngine::save_prefix_checkpoint() {
    std::string err;
    if (cur_pos_ <= 0 || (int)active_tokens_.size() != cur_pos_) return false;
    if ((int)impl_->prefix_kv.kv_tokens.size() < cur_pos_) return false;
    for (int i = 0; i < cur_pos_; ++i) {
        int t = active_tokens_[(size_t)i];
        if (t < 0 || impl_->prefix_kv.kv_tokens[(size_t)i] != t) return false; // physical KV must match active tokens
    }
    if (impl_->mtp.loaded && (impl_->mtp.pos < 0 || impl_->mtp.pos > (int)impl_->prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    Impl::PrefixCheckpoint cp;
    cp.pos = cur_pos_;
    cp.mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    cp.tokens = active_tokens_;
    if (impl_->mtp.loaded && cp.mtp_pos > 0) {
        cp.mtp_tokens.assign(impl_->prefix_kv.mtp_kv_tokens.begin(),
                             impl_->prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    cp.gdp.resize((size_t)cfg_.num_gdp_layers);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        auto& snap = cp.gdp[(size_t)bw.spec.gdp_idx];
        snap.q_conv.resize(q_bytes);
        snap.k_conv.resize(k_bytes);
        snap.v_conv.resize(v_bytes);
        snap.ssm.resize(s_bytes);
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream));
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    cp.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), gl.d_saved_last_h,
                                  (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, gl.stream));

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    for (auto& existing : impl_->checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) {
            existing = std::move(cp);
            return true;
        }
    }
    if (impl_->checkpoints.size() >= Impl::kMaxCheckpoints) {
        impl_->checkpoints.erase(impl_->checkpoints.begin());
    }
    impl_->checkpoints.push_back(std::move(cp));
    return true;
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    (void)err;
    if (!token_ids || prompt_len <= 1) {
        reset_state();
        return 0;
    }
    const int max_match = prompt_len - 1; // leave >= 1 token to forward for output logits

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback)
    if (cur_pos_ > 0 && cur_pos_ <= max_match &&
        (int)active_tokens_.size() == cur_pos_ &&
        (int)impl_->prefix_kv.kv_tokens.size() >= cur_pos_ &&
        (!impl_->mtp.loaded || (impl_->mtp.pos >= 0 && impl_->mtp.pos <= (int)impl_->prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < cur_pos_; ++i) {
            if (active_tokens_[(size_t)i] < 0 ||
                active_tokens_[(size_t)i] != token_ids[i] ||
                impl_->prefix_kv.kv_tokens[(size_t)i] != token_ids[i]) {
                match = false;
                break;
            }
        }
        if (match) return cur_pos_;
    }

    // Search saved checkpoints for longest matching prefix <= max_match whose physical DSA & MTP KV is intact
    const int best_idx = impl_->prefix_kv.find_best_checkpoint_idx(
        token_ids, max_match, impl_->mtp.loaded, impl_->checkpoints);
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &impl_->checkpoints[(size_t)best_idx] : nullptr;

    if (!best) {
        reset_state();
        return 0;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    auto cuda_chk = [&](cudaError_t ce) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("reuse_prefix CUDA error: ") + cudaGetErrorString(ce);
        reset_state();
        return false;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        const auto& snap = best->gdp[(size_t)bw.spec.gdp_idx];
        if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
    }

    auto& gl = impl_->gpus.back();
    if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
    if (!cuda_chk(cudaMemcpyAsync(gl.d_saved_last_h, best->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream))) return -1;

    for (auto& g : impl_->gpus) {
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        if (!cuda_chk(cudaStreamSynchronize(g.stream))) return -1;
    }

    cur_pos_ = best->pos;
    if (impl_->mtp.loaded) impl_->mtp.pos = best->mtp_pos;
    active_tokens_ = best->tokens;
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    nc_mtp_adaptive_reset(impl_->mtp_adapt, opts_.mtp_depth);
    return best->pos;
}

bool NcEngine::has_parked_session() const {
    return impl_ && impl_->parked_session.valid;
}

int NcEngine::parked_pos() const {
    return (impl_ && impl_->parked_session.valid) ? impl_->parked_session.pos : 0;
}

bool NcEngine::prompt_continues_active_session(const int* token_ids, int prompt_len) const {
    if (!impl_ || !token_ids || prompt_len <= 1) return false;
    // Same predicate as reuse_prefix()'s exact-append fast path (leave >= 1 token for logits).
    if (cur_pos_ <= 0 || cur_pos_ > prompt_len - 1) return false;
    if ((int)active_tokens_.size() != cur_pos_) return false;
    if ((int)impl_->prefix_kv.kv_tokens.size() < cur_pos_) return false;
    if (impl_->mtp.loaded &&
        (impl_->mtp.pos < 0 || impl_->mtp.pos > (int)impl_->prefix_kv.mtp_kv_tokens.size())) return false;
    for (int i = 0; i < cur_pos_; ++i) {
        const int t = active_tokens_[(size_t)i];
        if (t < 0 || t != token_ids[i] || impl_->prefix_kv.kv_tokens[(size_t)i] != t) return false;
    }
    return true;
}

bool NcEngine::prompt_continues_parked_session(const int* token_ids, int prompt_len) const {
    if (!impl_ || !impl_->parked_session.valid || !token_ids || prompt_len <= 1) return false;
    const auto& s = impl_->parked_session;
    if (s.pos <= 0 || s.pos > prompt_len - 1 || (int)s.tokens.size() != s.pos) return false;
    if (s.kv_type != (int)opts_.kv_type || s.max_ctx != opts_.max_ctx) return false;
    if (s.mtp_loaded != impl_->mtp.loaded) return false;
    for (int i = 0; i < s.pos; ++i) {
        if (s.tokens[(size_t)i] < 0 || s.tokens[(size_t)i] != token_ids[i]) return false;
    }
    return true;
}

// Save the live session's full recurrent state into a host snapshot: DSA K/V/idx_k caches [0, cur_pos),
// all GDP conv/ssm states, saved_last_h, MTP cache/pos/tokens, and the prefix_kv tracker + checkpoints
// that refer to this session's physical KV. Read-only on the device; old snapshot untouched on failure.
bool NcEngine::capture_live_into(NcLiveSessionSnap& out, std::string& err) {
    err.clear();
    if (!impl_) { err = "capture_live_session: engine not loaded"; return false; }
    if (cur_pos_ <= 0) { err = "capture_live_session: no active session"; return false; }
    if ((int)active_tokens_.size() != cur_pos_) { err = "capture_live_session: active token count mismatch"; return false; }
    if (cur_pos_ > opts_.max_ctx) { err = "capture_live_session: cur_pos exceeds max_ctx"; return false; }
    const auto& pkv = impl_->prefix_kv;
    if ((int)pkv.kv_tokens.size() < cur_pos_) { err = "capture_live_session: physical KV token map is short"; return false; }
    for (int i = 0; i < cur_pos_; ++i) {
        const int t = active_tokens_[(size_t)i];
        if (t < 0 || pkv.kv_tokens[(size_t)i] != t) {
            err = "capture_live_session: physical DSA KV does not match active tokens";
            return false;
        }
    }
    const bool mtp_loaded = impl_->mtp.loaded;
    const int mtp_pos = mtp_loaded ? impl_->mtp.pos : 0;
    if (mtp_loaded) {
        if (mtp_pos < 0 || mtp_pos > opts_.max_ctx) { err = "capture_live_session: bad MTP position"; return false; }
        if ((int)pkv.mtp_kv_tokens.size() < mtp_pos) { err = "capture_live_session: physical MTP KV token map is short"; return false; }
    }
    auto sync_all_quiet = [&]() {
        for (auto& g : impl_->gpus) {
            cudaSetDevice(g.dev_id);
            cudaStreamSynchronize(g.stream);
        }
    };
    try {
        NcLiveSessionSnap snap;
        snap.pos = cur_pos_;
        snap.mtp_pos = mtp_pos;
        snap.kv_type = (int)opts_.kv_type;
        snap.max_ctx = opts_.max_ctx;
        snap.dim = cfg_.dim;
        snap.num_dsa_layers = cfg_.num_dsa_layers;
        snap.num_gdp_layers = cfg_.num_gdp_layers;
        snap.mtp_loaded = mtp_loaded;
        snap.tokens = active_tokens_;
        snap.kv_tokens.assign(pkv.kv_tokens.begin(), pkv.kv_tokens.begin() + cur_pos_);
        if (mtp_loaded && mtp_pos > 0) {
            snap.mtp_tokens.assign(pkv.mtp_kv_tokens.begin(), pkv.mtp_kv_tokens.begin() + mtp_pos);
        }
        for (const auto& cp : impl_->checkpoints) {
            if (cp.pos <= 0 || cp.pos > cur_pos_) continue;
            if (mtp_loaded && (cp.mtp_pos < 0 || cp.mtp_pos > mtp_pos)) continue;
            if (!pkv.checkpoint_valid(cp, mtp_loaded)) continue;
            snap.checkpoints.push_back(cp);
        }

        const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
        const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
        const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
        const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
        const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
        const size_t kv_b = (size_t)cur_pos_ * kv_row_b;
        const size_t idx_b = (size_t)cur_pos_ * (size_t)cfg_.dsa_head_dim * sizeof(uint16_t);
        snap.gdp.resize((size_t)cfg_.num_gdp_layers);
        snap.dsa.resize((size_t)cfg_.num_dsa_layers);
        std::vector<bool> seen_dsa((size_t)cfg_.num_dsa_layers, false);
        bool ok = true;
        auto cchk = [&](cudaError_t ce, const char* what) -> bool {
            if (ce == cudaSuccess) return true;
            err = std::string("capture_live_session CUDA error (") + what + "): " + cudaGetErrorString(ce);
            return false;
        };
        for (int b = 0; b < (int)impl_->blocks.size() && ok; ++b) {
            const auto& bw = impl_->blocks[(size_t)b];
            auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            if (bw.spec.mixer == MixerKind::GDP) {
                if (!cchk(cudaSetDevice(g.dev_id), "set device")) { ok = false; break; }
                const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
                auto& sn = snap.gdp[(size_t)bw.spec.gdp_idx];
                sn.q_conv.resize(q_bytes);
                sn.k_conv.resize(k_bytes);
                sn.v_conv.resize(v_bytes);
                sn.ssm.resize(s_bytes);
                if (!cchk(cudaMemcpyAsync(sn.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream), "gdp q_conv") ||
                    !cchk(cudaMemcpyAsync(sn.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream), "gdp k_conv") ||
                    !cchk(cudaMemcpyAsync(sn.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream), "gdp v_conv") ||
                    !cchk(cudaMemcpyAsync(sn.ssm.data(), gs.ssm, s_bytes, cudaMemcpyDeviceToHost, g.stream), "gdp ssm")) {
                    ok = false;
                }
            } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
                const int di = bw.spec.dsa_idx;
                if (di < 0 || di >= cfg_.num_dsa_layers || seen_dsa[(size_t)di]) continue;
                seen_dsa[(size_t)di] = true;
                const auto& dc = impl_->dsa_caches[(size_t)di];
                if (dc.kv_type != opts_.kv_type) { err = "capture_live_session: DSA kv_type mismatch"; sync_all_quiet(); return false; }
                if (!dc.k_cache || !dc.v_cache || !dc.idx_k_cache) { err = "capture_live_session: DSA cache not allocated"; sync_all_quiet(); return false; }
                if (!cchk(cudaSetDevice(g.dev_id), "set device")) { ok = false; break; }
                auto& sn = snap.dsa[(size_t)di];
                sn.k.resize(kv_b);
                sn.v.resize(kv_b);
                sn.idx.resize(idx_b);
                if (kv_b > 0 &&
                    (!cchk(cudaMemcpyAsync(sn.k.data(), dc.k_cache, kv_b, cudaMemcpyDeviceToHost, g.stream), "dsa k") ||
                     !cchk(cudaMemcpyAsync(sn.v.data(), dc.v_cache, kv_b, cudaMemcpyDeviceToHost, g.stream), "dsa v"))) {
                    ok = false;
                }
                if (ok && idx_b > 0 &&
                    !cchk(cudaMemcpyAsync(sn.idx.data(), dc.idx_k_cache, idx_b, cudaMemcpyDeviceToHost, g.stream), "dsa idx_k")) {
                    ok = false;
                }
            }
        }
        if (ok) {
            for (int di = 0; di < cfg_.num_dsa_layers; ++di) {
                if (!seen_dsa[(size_t)di]) { err = "capture_live_session: missing DSA layer mapping"; ok = false; break; }
            }
        }
        if (ok) {
            auto& gl = impl_->gpus.back();
            if (!cchk(cudaSetDevice(gl.dev_id), "set device")) ok = false;
            if (ok) {
                snap.saved_last_h.resize((size_t)cfg_.dim);
                if (!cchk(cudaMemcpyAsync(snap.saved_last_h.data(), gl.d_saved_last_h,
                                          (size_t)cfg_.dim * sizeof(uint16_t), cudaMemcpyDeviceToHost, gl.stream),
                          "saved_last_h")) ok = false;
            }
        }
        if (ok && mtp_loaded && mtp_pos > 0) {
            if (impl_->mtp.gpu_slot < 0 || impl_->mtp.gpu_slot >= (int)impl_->gpus.size()) {
                err = "capture_live_session: bad MTP gpu slot";
                sync_all_quiet();
                return false;
            }
            auto& mg = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
            const auto& mc = impl_->mtp.cache;
            if (mc.kv_type != opts_.kv_type) { err = "capture_live_session: MTP kv_type mismatch"; sync_all_quiet(); return false; }
            if (!mc.k_cache || !mc.v_cache || !mc.idx_k_cache) { err = "capture_live_session: MTP cache not allocated"; sync_all_quiet(); return false; }
            if (!cchk(cudaSetDevice(mg.dev_id), "set device")) ok = false;
            if (ok) {
                const size_t mk_b = (size_t)mtp_pos * kv_row_b;
                const size_t mi_b = (size_t)mtp_pos * (size_t)cfg_.dsa_head_dim * sizeof(uint16_t);
                snap.mtp_cache.k.resize(mk_b);
                snap.mtp_cache.v.resize(mk_b);
                snap.mtp_cache.idx.resize(mi_b);
                if (!cchk(cudaMemcpyAsync(snap.mtp_cache.k.data(), mc.k_cache, mk_b, cudaMemcpyDeviceToHost, mg.stream), "mtp k") ||
                    !cchk(cudaMemcpyAsync(snap.mtp_cache.v.data(), mc.v_cache, mk_b, cudaMemcpyDeviceToHost, mg.stream), "mtp v") ||
                    !cchk(cudaMemcpyAsync(snap.mtp_cache.idx.data(), mc.idx_k_cache, mi_b, cudaMemcpyDeviceToHost, mg.stream), "mtp idx_k")) {
                    ok = false;
                }
            }
        }
        if (ok) {
            for (auto& g : impl_->gpus) {
                if (!cchk(cudaSetDevice(g.dev_id), "set device") ||
                    !cchk(cudaStreamSynchronize(g.stream), "sync")) { ok = false; break; }
            }
        }
        if (!ok) {
            sync_all_quiet();
            return false;
        }
        snap.valid = true;
        out = std::move(snap);
        return true;
    } catch (const std::exception& e) {
        sync_all_quiet();
        err = std::string("capture_live_session exception: ") + e.what();
        return false;
    }
}

// Restore a host snapshot into the live session (KV caches, GDP/MTP state, tracker + checkpoints).
// Validates every header/size before touching the device; a mid-copy CUDA failure resets to a clean state.
bool NcEngine::restore_live_from(const NcLiveSessionSnap& snap, std::string& err) {
    err.clear();
    if (!impl_) { err = "restore_live_session: engine not loaded"; return false; }
    if (!snap.valid || snap.pos <= 0 || snap.pos > opts_.max_ctx) { err = "restore_live_session: invalid snapshot position"; return false; }
    if (snap.kv_type != (int)opts_.kv_type) { err = "restore_live_session: kv format mismatch"; return false; }
    if (snap.max_ctx != opts_.max_ctx) { err = "restore_live_session: max_ctx mismatch"; return false; }
    if (snap.dim != cfg_.dim || snap.num_dsa_layers != cfg_.num_dsa_layers || snap.num_gdp_layers != cfg_.num_gdp_layers) {
        err = "restore_live_session: model geometry mismatch";
        return false;
    }
    if (snap.mtp_loaded != impl_->mtp.loaded) { err = "restore_live_session: MTP loaded state mismatch"; return false; }
    if ((int)snap.tokens.size() != snap.pos || (int)snap.kv_tokens.size() != snap.pos) {
        err = "restore_live_session: token map length mismatch";
        return false;
    }
    for (int i = 0; i < snap.pos; ++i) {
        if (snap.tokens[(size_t)i] < 0 || snap.kv_tokens[(size_t)i] != snap.tokens[(size_t)i]) {
            err = "restore_live_session: token map content mismatch";
            return false;
        }
    }
    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
    const size_t kv_b = (size_t)snap.pos * kv_row_b;
    const size_t idx_b = (size_t)snap.pos * (size_t)cfg_.dsa_head_dim * sizeof(uint16_t);
    if ((int)snap.gdp.size() != cfg_.num_gdp_layers || (int)snap.dsa.size() != cfg_.num_dsa_layers) {
        err = "restore_live_session: layer snapshot count mismatch";
        return false;
    }
    for (const auto& g : snap.gdp) {
        if (g.q_conv.size() != q_bytes || g.k_conv.size() != k_bytes ||
            g.v_conv.size() != v_bytes || g.ssm.size() != s_bytes) {
            err = "restore_live_session: GDP snapshot size mismatch";
            return false;
        }
    }
    for (const auto& d : snap.dsa) {
        if (d.k.size() != kv_b || d.v.size() != kv_b || d.idx.size() != idx_b) {
            err = "restore_live_session: DSA KV snapshot size mismatch";
            return false;
        }
    }
    if (snap.saved_last_h.size() != (size_t)cfg_.dim) { err = "restore_live_session: saved_last_h size mismatch"; return false; }
    if (snap.mtp_loaded) {
        if (snap.mtp_pos < 0 || snap.mtp_pos > opts_.max_ctx) { err = "restore_live_session: bad MTP position"; return false; }
        if ((int)snap.mtp_tokens.size() < snap.mtp_pos) { err = "restore_live_session: MTP token map is short"; return false; }
        if (snap.mtp_pos > 0) {
            const size_t mk_b = (size_t)snap.mtp_pos * kv_row_b;
            const size_t mi_b = (size_t)snap.mtp_pos * (size_t)cfg_.dsa_head_dim * sizeof(uint16_t);
            if (snap.mtp_cache.k.size() != mk_b || snap.mtp_cache.v.size() != mk_b || snap.mtp_cache.idx.size() != mi_b) {
                err = "restore_live_session: MTP KV snapshot size mismatch";
                return false;
            }
            if (impl_->mtp.gpu_slot < 0 || impl_->mtp.gpu_slot >= (int)impl_->gpus.size()) {
                err = "restore_live_session: bad MTP gpu slot";
                return false;
            }
        }
    } else if (snap.mtp_pos != 0) {
        err = "restore_live_session: unexpected MTP position without MTP";
        return false;
    }

    // Keep only checkpoints whose prefix matches this snapshot's tokens/MTP tags and whose state shapes fit.
    std::vector<NcPrefixCheckpoint> cps;
    for (const auto& cp : snap.checkpoints) {
        if (cp.pos <= 0 || cp.pos > snap.pos || (int)cp.tokens.size() != cp.pos) continue;
        bool match = true;
        for (int i = 0; i < cp.pos; ++i) {
            if (cp.tokens[(size_t)i] != snap.tokens[(size_t)i]) { match = false; break; }
        }
        if (!match) continue;
        if (snap.mtp_loaded) {
            if (cp.mtp_pos < 0 || cp.mtp_pos > snap.mtp_pos || (int)cp.mtp_tokens.size() != cp.mtp_pos) continue;
            for (int i = 0; i < cp.mtp_pos; ++i) {
                if (cp.mtp_tokens[(size_t)i] != snap.mtp_tokens[(size_t)i]) { match = false; break; }
            }
            if (!match) continue;
        }
        if ((int)cp.gdp.size() != cfg_.num_gdp_layers || cp.saved_last_h.size() != (size_t)cfg_.dim) continue;
        bool g_ok = true;
        for (const auto& g : cp.gdp) {
            if (g.q_conv.size() != q_bytes || g.k_conv.size() != k_bytes ||
                g.v_conv.size() != v_bytes || g.ssm.size() != s_bytes) { g_ok = false; break; }
        }
        if (!g_ok) continue;
        cps.push_back(cp);
    }

    // Elastic VMM: map enough KV before writing; failure leaves active state untouched.
    if (!impl_->ensure_kv_mapped(std::max(snap.pos, snap.mtp_pos), cfg_, opts_, stats_, err)) return false;

    auto cchk = [&](cudaError_t ce, const char* what) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("restore_live_session CUDA error (") + what + "): " + cudaGetErrorString(ce);
        return false;
    };
    auto fail_reset = [&]() {
        for (auto& g : impl_->gpus) {
            cudaSetDevice(g.dev_id);
            cudaStreamSynchronize(g.stream);
        }
        impl_->prefix_kv.clear();
        impl_->checkpoints.clear();
        reset_state();
    };
    // Drain any pending work on the devices before overwriting their caches.
    for (auto& g : impl_->gpus) {
        if (!cchk(cudaSetDevice(g.dev_id), "set device") || !cchk(cudaStreamSynchronize(g.stream), "pre-restore sync")) {
            return false;
        }
    }
    bool ok = true;
    std::vector<bool> seen_dsa((size_t)cfg_.num_dsa_layers, false);
    for (int b = 0; b < (int)impl_->blocks.size() && ok; ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (bw.spec.mixer == MixerKind::GDP) {
            if (!cchk(cudaSetDevice(g.dev_id), "set device")) { ok = false; break; }
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            const auto& sn = snap.gdp[(size_t)bw.spec.gdp_idx];
            if (!cchk(cudaMemcpyAsync(gs.q_conv, sn.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream), "gdp q_conv") ||
                !cchk(cudaMemcpyAsync(gs.k_conv, sn.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream), "gdp k_conv") ||
                !cchk(cudaMemcpyAsync(gs.v_conv, sn.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream), "gdp v_conv") ||
                !cchk(cudaMemcpyAsync(gs.ssm, sn.ssm.data(), s_bytes, cudaMemcpyHostToDevice, g.stream), "gdp ssm")) {
                ok = false;
            }
        } else if (bw.spec.mixer == MixerKind::DSA_MQA) {
            const int di = bw.spec.dsa_idx;
            if (di < 0 || di >= cfg_.num_dsa_layers || seen_dsa[(size_t)di]) continue;
            seen_dsa[(size_t)di] = true;
            auto& dc = impl_->dsa_caches[(size_t)di];
            if (dc.kv_type != opts_.kv_type) { err = "restore_live_session: DSA kv_type mismatch"; ok = false; break; }
            if (!dc.k_cache || !dc.v_cache || !dc.idx_k_cache) { err = "restore_live_session: DSA cache not allocated"; ok = false; break; }
            if (!cchk(cudaSetDevice(g.dev_id), "set device")) { ok = false; break; }
            const auto& sn = snap.dsa[(size_t)di];
            if (!cchk(cudaMemcpyAsync(dc.k_cache, sn.k.data(), kv_b, cudaMemcpyHostToDevice, g.stream), "dsa k") ||
                !cchk(cudaMemcpyAsync(dc.v_cache, sn.v.data(), kv_b, cudaMemcpyHostToDevice, g.stream), "dsa v") ||
                !cchk(cudaMemcpyAsync(dc.idx_k_cache, sn.idx.data(), idx_b, cudaMemcpyHostToDevice, g.stream), "dsa idx_k")) {
                ok = false;
            }
        }
    }
    if (ok) {
        for (int di = 0; di < cfg_.num_dsa_layers; ++di) {
            if (!seen_dsa[(size_t)di]) { err = "restore_live_session: missing DSA layer mapping"; ok = false; break; }
        }
    }
    if (ok) {
        auto& gl = impl_->gpus.back();
        if (!cchk(cudaSetDevice(gl.dev_id), "set device")) ok = false;
        if (ok && !cchk(cudaMemcpyAsync(gl.d_saved_last_h, snap.saved_last_h.data(),
                                        (size_t)cfg_.dim * sizeof(uint16_t), cudaMemcpyHostToDevice, gl.stream),
                         "saved_last_h")) ok = false;
    }
    if (ok && snap.mtp_loaded && snap.mtp_pos > 0) {
        auto& mg = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
        auto& mc = impl_->mtp.cache;
        if (mc.kv_type != opts_.kv_type) { err = "restore_live_session: MTP kv_type mismatch"; ok = false; }
        else if (!mc.k_cache || !mc.v_cache || !mc.idx_k_cache) { err = "restore_live_session: MTP cache not allocated"; ok = false; }
        else if (!cchk(cudaSetDevice(mg.dev_id), "set device")) ok = false;
        if (ok) {
            const size_t mk_b = (size_t)snap.mtp_pos * kv_row_b;
            const size_t mi_b = (size_t)snap.mtp_pos * (size_t)cfg_.dsa_head_dim * sizeof(uint16_t);
            if (!cchk(cudaMemcpyAsync(mc.k_cache, snap.mtp_cache.k.data(), mk_b, cudaMemcpyHostToDevice, mg.stream), "mtp k") ||
                !cchk(cudaMemcpyAsync(mc.v_cache, snap.mtp_cache.v.data(), mk_b, cudaMemcpyHostToDevice, mg.stream), "mtp v") ||
                !cchk(cudaMemcpyAsync(mc.idx_k_cache, snap.mtp_cache.idx.data(), mi_b, cudaMemcpyHostToDevice, mg.stream), "mtp idx_k")) {
                ok = false;
            }
        }
    }
    if (ok) {
        for (auto& g : impl_->gpus) {
            if (!cchk(cudaSetDevice(g.dev_id), "set device") ||
                !cchk(cudaStreamSynchronize(g.stream), "restore sync")) { ok = false; break; }
        }
    }
    if (!ok) {
        fail_reset();
        return false;
    }

    cur_pos_ = snap.pos;
    active_tokens_ = snap.tokens;
    if (impl_->mtp.loaded) impl_->mtp.pos = snap.mtp_pos;
    impl_->prefix_kv.kv_tokens = snap.kv_tokens;
    impl_->prefix_kv.mtp_kv_tokens.assign(snap.mtp_tokens.begin(),
                                          snap.mtp_tokens.begin() + (impl_->mtp.loaded ? snap.mtp_pos : 0));
    impl_->checkpoints = std::move(cps);
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    nc_mtp_adaptive_reset(impl_->mtp_adapt, opts_.mtp_depth);
    return true;
}

bool NcEngine::capture_live_session(std::string& err) {
    if (!impl_) { err = "capture_live_session: engine not loaded"; return false; }
    try {
        NcLiveSessionSnap snap;
        if (!capture_live_into(snap, err)) return false;
        impl_->parked_session = std::move(snap);
        return true;
    } catch (const std::exception& e) {
        err = std::string("capture_live_session exception: ") + e.what();
        return false;
    }
}

bool NcEngine::restore_live_session(std::string& err) {
    if (!impl_ || !impl_->parked_session.valid) { err = "restore_live_session: no parked session"; return false; }
    try {
        if (!restore_live_from(impl_->parked_session, err)) return false;
        impl_->parked_session = NcLiveSessionSnap{};
        return true;
    } catch (const std::exception& e) {
        err = std::string("restore_live_session exception: ") + e.what();
        return false;
    }
}

bool NcEngine::swap_to_parked_session(std::string& err) {
    if (!impl_ || !impl_->parked_session.valid) { err = "swap_to_parked_session: no parked session"; return false; }
    try {
        NcLiveSessionSnap target = std::move(impl_->parked_session);
        impl_->parked_session = NcLiveSessionSnap{};
        const bool had_active = (cur_pos_ > 0);
        if (had_active) {
            // Park-on-displacement order: save the current active session into the slot before restoring
            // the old parked target (held in `target` locally so the single slot can take the active one).
            NcLiveSessionSnap active_snap;
            std::string cerr;
            if (!capture_live_into(active_snap, cerr)) {
                impl_->parked_session = std::move(target);   // active untouched, old parked kept
                err = "park active session failed: " + cerr;
                return false;
            }
            impl_->parked_session = std::move(active_snap);
        }
        if (!restore_live_from(target, err)) {
            if (!had_active) impl_->parked_session = std::move(target);
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("swap_to_parked_session exception: ") + e.what();
        return false;
    }
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    return forward_input_impl(token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err) {
    if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
    if (temp <= 0.0f) {
        return forward_tokens(token_ids, T, false, nullptr, out_id, err);
    }
    if (!forward_tokens(token_ids, T, true, nullptr, nullptr, err)) return false;

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int V = cfg_.vocab_size;

    if (top_p >= 1.0f && top_k <= 0) {
        nc_sample_gumbel_f32(gl.d_logits, V, temp, min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int32_t pred = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = pred;
        return true;
    }

    constexpr int MAX_CAND = 1024;
    nc_filter_logits_f32(gl.d_logits, V, temp, min_p, gl.d_argmax_val,
                         gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

    std::vector<std::pair<float, int>> cands;
    if (cnt > 0 && cnt <= MAX_CAND) {
        std::vector<float> vals((size_t)cnt);
        std::vector<int32_t> ids((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(vals.data(), gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        cands.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
    } else {
        std::vector<float> logits((size_t)V);
        NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), gl.d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) if (logits[(size_t)i] > max_l) max_l = logits[(size_t)i];
        float cut = (min_p > 0.0f && min_p < 1.0f) ? (max_l + temp * std::log(min_p)) : -1e30f;
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[(size_t)i] >= cut) cands.push_back({logits[(size_t)i], i});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize((size_t)top_k);

    const float max_l = cands.empty() ? 0.0f : cands[0].first;
    const float inv_t = 1.0f / temp;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        double p = std::exp((double)(cands[i].first - max_l) * (double)inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 || cands.empty()) { *out_id = cands.empty() ? 0 : cands[0].second; return true; }
    for (double& p : probs) p /= sum_p;

    if (min_p > 0.0f && min_p < 1.0f) {
        double thr = (double)min_p * probs[0];
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= thr) ++keep;
        probs.resize(keep);
        cands.resize(keep);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= (double)top_p) break;
        }
        probs.resize(keep);
        cands.resize(keep);
    }

    double tot = 0.0;
    for (double p : probs) tot += p;
    std::mt19937_64 rgen(rng_seed);
    std::uniform_real_distribution<double> u01(0.0, tot);
    double r = u01(rgen), acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) { *out_id = cands[i].second; return true; }
    }
    *out_id = cands.back().second;
    return true;
}

bool NcEngine::forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err) {
    return forward_input_impl(nullptr, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err) {
    if (impl_->dyn_workspace && T > impl_->workspace_tmax) {
        if (!switch_dyn_workspace(true, err)) return false;
    }
        if (T <= 0) return true;
    if (!token_ids && !emb_bf16) {
        err = "forward_input_impl: both token_ids and emb_bf16 are null";
        return false;
    }
    if (cur_pos_ + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    impl_->update_dyn_restore_ready();
    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    nc_prof_set_active(true);
    const bool prof_wall_on = nc_prof_enabled();
    std::chrono::steady_clock::time_point prof_wall_t0;
    if (prof_wall_on) prof_wall_t0 = std::chrono::steady_clock::now();
    int done = 0;
    while (done < T) {
        nc_prof_chunk_begin();
        if (impl_->adapt.enabled) {
            impl_->adapt_chunk_epoch++;
            if (impl_->adapt_chunk_epoch == 0) impl_->adapt_chunk_epoch = 1;
        }
        int chunk = std::min(T - done, opts_.max_chunk);
        if (!impl_->ensure_kv_mapped(cur_pos_ + chunk, cfg_, opts_, stats_, err)) return false;
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        impl_->prefix_kv.on_trunk_write(cur_pos_, token_ids ? (token_ids + done) : nullptr,
                                        chunk, impl_->checkpoints);

        if (token_ids) {
            impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, impl_->h_emb_stage);
        } else {
            std::memcpy(impl_->h_emb_stage, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        }
        auto& g0 = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        nc_prof_touch(g0.stream);
        NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage,
                                      (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g0.stream));
        {
            // An earlier unchecked runtime call (HIP: e.g. a probe the platform does not support) can leave a sticky last error; report and clear it
            // here so the launch check below only sees this launch.
            const cudaError_t stale = cudaGetLastError();
            if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
        }
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }
        nc_prof_mark(NC_PROF_EMBED_WIDE, g0.stream);

        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            nc_prof_touch(g.stream);

            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;

                const bool pb = cfg_.is_gguf;
                const bool dec_q8 = (chunk <= 6 && impl_->is_gguf);
                // Everything up to the host wait on ev_router: router, mixer, wide write and the dense / shared FFN.
                auto pre_dispatch = [&]() {
                    if (spec.ffn == FfnKind::MOE) {
                        uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                         ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                             bw.moe.shortcut_pre_norm, g.d_shortcut,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                        nc_prof_mark(NC_PROF_WIDE_READ, g.stream);
                        impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
                    }

                    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    nc_prof_mark(NC_PROF_WIDE_READ, g.stream);
                    if (spec.mixer == MixerKind::GDP) {
                        impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8);
                    } else {
                        impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, cur_pos_, chunk, attn_q8);
                    }

                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    nc_prof_mark(NC_PROF_WIDE_WRITE, g.stream);

                    if (spec.ffn == FfnKind::DENSE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        nc_prof_mark(NC_PROF_WIDE_READ, g.stream);
                        nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                        uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                        nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                        nc_prof_mark(NC_PROF_DENSE_FFN, g.stream);
                        nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                        nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                        nc_prof_mark(NC_PROF_WIDE_WRITE, g.stream);
                    } else if (spec.ffn == FfnKind::MOE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        nc_prof_mark(NC_PROF_WIDE_READ, g.stream);
                        impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                    }
                };
                // GDP blocks do not depend on the position, so their decode / verify segment is the same work every
                // step: with --cuda-graph it is one graph launch instead of ~20 kernel launches.
                if (impl_->seg_graphs_on && spec.mixer == MixerKind::GDP && chunk <= 6 && !do_dump) {
                    const uint64_t key = (uint64_t)b | ((uint64_t)chunk << 16) |
                                         ((uint64_t)(impl_->record_gdp_hist ? 1 : 0) << 24) | ((uint64_t)(dec_q8 ? 1 : 0) << 25);
                    if (spec.ffn == FfnKind::MOE) impl_->commit_moe_promotions(bw.moe);
                    if (!impl_->run_segment(g, key, pre_dispatch, err)) return false;
                } else {
                    pre_dispatch();
                                    }

                if (spec.ffn == FfnKind::MOE) {
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan);
                                        impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    nc_prof_mark(NC_PROF_WIDE_WRITE, g.stream);
                }

                                if (do_dump && done == 0 && (b <= 5 || b == cfg_.num_blocks() - 1)) {
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                    impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                }
            }
        }

        const bool had_prev = (cur_pos_ > 0);
        cur_pos_ += chunk;
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        uint8_t* head_q8 = (chunk <= 6 && is_last_chunk && (!token_ids || !impl_->mtp.loaded) &&
                            nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                             gl.d_final_norm_w, gl.d_final_h,
                             chunk, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);
        nc_prof_mark(NC_PROF_WIDE_READ, gl.stream);

        // If MTP is loaded, populate MTP KV cache for (token[done], prev_last_h) whenever continuing
        // an existing sequence (had_prev || done > 0), then batch-populate the remaining chunk - 1 pairs.
        if (token_ids && impl_->mtp.loaded) {
            if ((done > 0 || had_prev) && impl_->mtp.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, token_ids[done], gl.d_saved_last_h,
                                    nullptr, opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
            if (chunk > 1) {
                int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->mtp.pos);
                if (mtp_batch > 0) {
                    impl_->run_mtp_batch(gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                         mtp_batch, nullptr, opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
            }
        }
        if (impl_->adapt.enabled) {
            impl_->maybe_adapt_experts((uint64_t)chunk, stats_);
        }

        // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        cudaMemcpyAsync(gl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) {
            active_tokens_.push_back(token_ids ? token_ids[done - chunk + ci] : -1);
        }

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (need_full_logits || out_greedy_id != nullptr) {
                nc_linear_f32(gl.cublas, last_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, (chunk == 1) ? head_q8 : nullptr, gl.d_act_q8, gl.fp8_deq_elems);
                nc_prof_mark(NC_PROF_HEAD, gl.stream);
            }

            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            } else if (!impl_->defer_final_sync) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }
        nc_prof_chunk_end();
    }
    if (prof_wall_on) {
        nc_prof_add_wall(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - prof_wall_t0).count());
    }
    nc_prof_set_active(false);
    nc_prof_note_forward();
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                               int max_drafts) {
    return step_mtp_impl(last_token, depth, nullptr, nullptr, out_tokens, err, max_drafts);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err, int max_drafts) {
    return step_mtp_impl(last_token, depth, &sp, &rng, out_tokens, err, max_drafts);
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err, int max_drafts) {
    out_tokens.clear();
    const int draft_cap = (max_drafts >= 0) ? std::min(5, max_drafts) : 5;
    const int hard_cap = std::min(draft_cap, std::max(0, opts_.max_ctx - cur_pos_ - 1)); // history holds up to 1 + 5 = 6 positions
    depth = std::min(depth, hard_cap);
    const int lookup_cap = std::min(hard_cap, nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk));
    const bool have_lookup = (impl_->suffix_drafter && opts_.lookup_min_match > 0 && lookup_cap >= 1);
    depth = nc_max_verify_drafts(depth, opts_.max_chunk);   // --chunk 1: 0, plain decode
    int req_depth = depth;
    if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = nc_mtp_adaptive_request(impl_->mtp_adapt, depth);
    }
    if ((!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
        int nxt = 0;
        if (sp) {
            std::vector<float> lg;
            if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
            nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
        } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
            return false;
        }
        out_tokens.push_back(nxt);
        return true;
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = m.pos;

    std::vector<int> draft_ids;
    bool used_lookup = false;
    if (have_lookup) {
        impl_->sync_suffix_and_append(active_tokens_, last_token);
        const int max_l = std::clamp(lookup_cap, 1, 5);
        int32_t lbuf[5] = {};
        const int ln = impl_->suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

    if (!used_lookup) {
        if (!impl_->mtp.loaded || req_depth <= 0) {
            int nxt = 0;
            if (sp) {
                std::vector<float> lg;
                if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
                nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
            } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            return true;
        }
        // 1. Draft `req_depth` tokens sequentially using 1-layer MTP head
        const int need_mtp_kv = std::min(opts_.max_ctx, std::max(cur_pos_, m.pos) + req_depth + 1);
        if (!impl_->ensure_kv_mapped(need_mtp_kv, cfg_, opts_, stats_, err)) return false;
        draft_ids.reserve((size_t)req_depth);
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = gl.d_saved_last_h;

        for (int d = 0; d < req_depth; ++d) {
            if (m.pos >= opts_.max_ctx) break;
            impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                opts_.shortcut_overlap, opts_.promote_thresh, stats_, d > 0);
            cur_h = gl.d_final_h;
            nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            int pred = 0;
            cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
            cudaStreamSynchronize(gl.stream);
            draft_ids.push_back(pred);
            cur_tok = pred;
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (used_lookup && impl_->mtp.loaded) {
        cudaMemcpyAsync(gl.d_mtp_x, gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    impl_->defer_final_sync = true;   // the lm_head + argmax below go on the same stream and end in one sync
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen<=4 verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const uint8_t* v_head_q8 = (Vlen <= 6 && impl_->is_gguf && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems);
    int accepted = 0;
    if (!sp) {
        for (int i = 0; i < Vlen; ++i) {
            nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                          gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
        }
        std::vector<int> target_ids((size_t)Vlen);
        // Also the trunk's error check: forward_tokens left its final sync to this one (defer_final_sync).
        NC_CUDA_CHECK(cudaMemcpyAsync(target_ids.data(), gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

        for (int d = 0; d < (int)draft_ids.size(); ++d) {
            if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                out_tokens.push_back(draft_ids[(size_t)d]);
                accepted++;
            } else {
                out_tokens.push_back(target_ids[(size_t)d]);
                break;
            }
        }
        if (accepted == (int)draft_ids.size()) {
            out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
        }
    } else {
        // Speculative sampling instead of greedy verification (nc_sampling.hpp). Logit rows are copied one at a time,
        // so a rejected draft skips the rows behind it.
        const int V = cfg_.vocab_size;
        std::vector<float>& row = impl_->h_spec_logits;
        row.resize((size_t)V);
        std::string copy_err;
        auto target_logits = [&](int i) -> const float* {
            cudaError_t ce = cudaMemcpyAsync(row.data(), gl.d_logits + (size_t)i * V, (size_t)V * sizeof(float),
                                             cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
            return row.data();
        };
        accepted = nc_spec_verify_drafts(draft_ids, V, *sp, target_logits, *rng, out_tokens);
        if (accepted < 0) {
            err = "MTP speculative sampling: logits copy failed: " + copy_err;
            return false;
        }
    }

    if (used_lookup) {
        impl_->suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        if (opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
            nc_mtp_adaptive_observe(impl_->mtp_adapt, accepted, (int)draft_ids.size(), depth);
        }
    }

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (one copy kernel per GPU)
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        // One rollback launch per GPU over all of its GDP blocks (was 4 cudaMemcpyAsync + cudaSetDevice per block).
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (g.d_rb_desc == nullptr) {
                std::vector<NcRollbackDesc> descs;
                for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                    const auto& bw = impl_->blocks[(size_t)b];
                    if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                    auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
                    descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                    descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                    descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                    descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                }
                if (descs.empty()) continue;
                NcRollbackDesc* d_tmp = nullptr;
                cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                if (de == cudaSuccess)
                    de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                if (de != cudaSuccess) {
                    if (d_tmp) cudaFree(d_tmp);
                    err = std::string("MTP rollback descriptors: ") + cudaGetErrorString(de);
                    return false;
                }
                g.d_rb_desc = d_tmp;                    // published only once complete
                g.n_rb_desc = (int)descs.size();
                g.rb_max_bytes = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
            }
            nc_rollback_copy(g.d_rb_desc, g.n_rb_desc, accepted, g.rb_max_bytes, g.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        cur_pos_ = saved_pos + accepted + 1;
        active_tokens_.resize((size_t)cur_pos_);
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (m.pos < opts_.max_ctx) {
                    impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                        opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
                if (accepted > 0 && m.pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                    impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
            } else {
                m.pos = saved_mtp_pos + accepted + 1;
            }
        }
        cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    } else if (impl_->mtp.loaded) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (m.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                    opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
            if (accepted > 0 && m.pos < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                     opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
        } else {
            m.pos = saved_mtp_pos + accepted;
            if (m.pos < opts_.max_ctx && accepted > 0) {
                impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                    gl.d_mtp_x, false, opts_.promote_thresh, stats_);
            }
        }
    }
    return true;
}

bool NcEngine::has_mmproj() const {
    return impl_ && impl_->mmproj.is_loaded();
}

bool NcEngine::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                 int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_file(path, out_bf16, out_tokens, err);
}

bool NcEngine::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                int& out_tokens, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_url(url, out_bf16, out_tokens, err);
}

}  // namespace strata::nemochonk

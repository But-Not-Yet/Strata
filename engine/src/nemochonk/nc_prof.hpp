// engine/src/nemochonk/nc_prof.hpp - opt-in lightweight phase timing for the native NemoChonk engine (NC_PROF=1).
//
// Header-only and shared by nc_engine.cu and nc_kernels.cu (inline state, one instance per process). When NC_PROF is
// unset/0 every entry point is a single cached branch; no events are created and no stream is synchronized.
// When enabled, GPU phases are recorded as event timestamps on the active device stream and accumulated as deltas
// between consecutive marks (the mark names the phase that just finished); host-side waits (router event sync, CPU
// expert wait / peer wait) are added with nc_prof_add_host. The summary goes to stderr on unload, or per forward call
// when NC_PROF_EACH=1. Note: event recording inside a --cuda-graph captured segment is not supported; keep graphs off
// while profiling.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

namespace strata::nemochonk {

enum NcProfPhase : int {
    NC_PROF_EMBED_WIDE = 0,
    NC_PROF_WIDE_READ,
    NC_PROF_WIDE_WRITE,
    NC_PROF_GDP,
    NC_PROF_DSA_INDEXER,
    NC_PROF_ATTENTION,
    NC_PROF_LINEAR_DEQUANT,
    NC_PROF_LINEAR_HIPBLAS,
    NC_PROF_DENSE_FFN,
    NC_PROF_MOE_ROUTER,
    NC_PROF_MOE_SHARED,
    NC_PROF_MOE_GPU_EXPERT,
    NC_PROF_MOE_UP,
    NC_PROF_HEAD,
    NC_PROF_CPU_WAIT,
    NC_PROF_OTHER,
    // Added for pure-GPU vs host-wait separation; appended so existing phase ids stay stable.
    NC_PROF_GPU_IDLE,          // GPU stream idle waiting on host (dispatch planning / CPU or peer wait)
    NC_PROF_CPU_EXPERT_RUN,    // host CPU expert pool run (synchronous path), split out of CPU_WAIT
    NC_PROF_PEER_WAIT,         // host wait for peer GPU output (split out of CPU_WAIT)
    NC_PROF_ROUTER_WAIT,       // host wait for router event (split out of CPU_WAIT)
    NC_PROF_DSA_TOPK,          // DSA prefill/decode top-k selection (split out of DSA_INDEXER)
    // GDP sub-phase breakdown (only emitted when NC_PROF_GDP_PARTS=1; in that mode the two coarse
    // NC_PROF_GDP marks are replaced by these five so the sum of parts equals the old GDP span).
    NC_PROF_GDP_SPLIT,
    NC_PROF_GDP_CONV,
    NC_PROF_GDP_PRECOMP,
    NC_PROF_GDP_RECUR,
    NC_PROF_GDP_ONORM,
    NC_PROF_COUNT,
};

inline const char* nc_prof_phase_name(int p) {
    switch (p) {
        case NC_PROF_EMBED_WIDE: return "embed/wide_streams";
        case NC_PROF_WIDE_READ: return "wide_read_rmsnorm";
        case NC_PROF_WIDE_WRITE: return "wide_write";
        case NC_PROF_GDP: return "GDP";
        case NC_PROF_DSA_INDEXER: return "DSA_indexer";
        case NC_PROF_ATTENTION: return "attention_MQA";
        case NC_PROF_LINEAR_DEQUANT: return "linear_dequant";
        case NC_PROF_LINEAR_HIPBLAS: return "linear_hipBLAS";
        case NC_PROF_DENSE_FFN: return "dense_FFN_act";
        case NC_PROF_MOE_ROUTER: return "MoE_router";
        case NC_PROF_MOE_SHARED: return "MoE_shared";
        case NC_PROF_MOE_GPU_EXPERT: return "MoE_GPU_experts";
        case NC_PROF_MOE_UP: return "MoE_up_proj";
        case NC_PROF_HEAD: return "head_logits";
        case NC_PROF_CPU_WAIT: return "CPU_wait";
        case NC_PROF_GPU_IDLE: return "GPU_idle/host_gap";
        case NC_PROF_CPU_EXPERT_RUN: return "CPU_expert_run";
        case NC_PROF_PEER_WAIT: return "peer_wait";
        case NC_PROF_ROUTER_WAIT: return "router_sync_wait";
        case NC_PROF_DSA_TOPK: return "DSA_topk";
        case NC_PROF_GDP_SPLIT: return "GDP_split";
        case NC_PROF_GDP_CONV: return "GDP_conv";
        case NC_PROF_GDP_PRECOMP: return "GDP_precompute";
        case NC_PROF_GDP_RECUR: return "GDP_recurrence";
        case NC_PROF_GDP_ONORM: return "GDP_o_norm";
        default: return "other";
    }
}

inline bool nc_prof_truthy(const char* v) {
    if (!v || !*v) return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 &&
           std::strcmp(v, "false") != 0 && std::strcmp(v, "no") != 0;
}

inline bool nc_prof_enabled() {
    static int cached = -1;
    if (cached < 0) cached = nc_prof_truthy(std::getenv("NC_PROF")) ? 1 : 0;
    return cached == 1;
}

// NC_PROF_GDP_PARTS=1 (with NC_PROF=1): split the coarse GDP phase into split / conv / precompute /
// recurrence / o_norm. Default off so the existing "GDP" summary line stays directly comparable.
inline bool nc_prof_gdp_parts_enabled() {
    static int cached = -1;
    if (cached < 0) cached = (nc_prof_enabled() && nc_prof_truthy(std::getenv("NC_PROF_GDP_PARTS"))) ? 1 : 0;
    return cached == 1;
}

// Per-layer expert cache stats (default off). Enabled by NC_EPROF_STATS=1, NC_EPROF_STATS_EACH=1 or NC_PROF=1;
// an explicit NC_EPROF_STATS=0/off/false suppresses the implicit NC_PROF=1 enable.
inline bool nc_eprof_stats_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("NC_EPROF_STATS");
        if (v && *v) cached = nc_prof_truthy(v) ? 1 : 0;
        else if (nc_prof_truthy(std::getenv("NC_EPROF_STATS_EACH"))) cached = 1;
        else cached = nc_prof_enabled() ? 1 : 0;
    }
    return cached == 1;
}

inline bool nc_eprof_stats_each_enabled() {
    static int cached = -1;
    if (cached < 0) cached = (nc_eprof_stats_enabled() && nc_prof_truthy(std::getenv("NC_EPROF_STATS_EACH"))) ? 1 : 0;
    return cached == 1;
}

inline bool nc_prof_each_delta_enabled() {
    static int cached = -1;
    if (cached < 0) cached = nc_prof_truthy(std::getenv("NC_PROF_EACH_DELTA")) ? 1 : 0;
    return cached == 1;
}

inline bool nc_prof_request_enabled() {
    static int cached = -1;
    if (cached < 0) cached = nc_prof_truthy(std::getenv("NC_PROF_REQ")) ? 1 : 0;
    return cached == 1;
}

struct NcProfDeviceTimeline {
    std::vector<cudaEvent_t> ev;
    std::vector<int> label;
    size_t used = 0;
    cudaStream_t stream = nullptr;
};

struct NcProfState {
    bool active = false;
    NcProfDeviceTimeline devs[16];
    double acc_ms[NC_PROF_COUNT] = {};
    unsigned long long acc_n[NC_PROF_COUNT] = {};
    double host_ms[NC_PROF_COUNT] = {};
    unsigned long long host_n[NC_PROF_COUNT] = {};
    unsigned long long forwards = 0;
    double wall_ms = 0.0;
    unsigned long long wall_n = 0;
};

inline NcProfState& nc_prof_state() {
    static NcProfState s;
    return s;
}

inline void nc_prof_set_active(bool on) {
    if (!nc_prof_enabled()) return;
    nc_prof_state().active = on;
}

inline void nc_prof_flush_devs() {
    NcProfState& st = nc_prof_state();
    int cur = 0;
    cudaGetDevice(&cur);
    for (int d = 0; d < 16; ++d) {
        NcProfDeviceTimeline& tl = st.devs[d];
        if (tl.used > 1) {
            cudaSetDevice(d);
            cudaEventSynchronize(tl.ev[tl.used - 1]);
            for (size_t i = 1; i < tl.used; ++i) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, tl.ev[i - 1], tl.ev[i]) == cudaSuccess && ms >= 0.0f) {
                    const int ph = tl.label[i];
                    if (ph >= 0 && ph < NC_PROF_COUNT) {
                        st.acc_ms[ph] += (double)ms;
                        st.acc_n[ph]++;
                    }
                }
            }
        }
        tl.used = 0;
        tl.stream = nullptr;
    }
    cudaSetDevice(cur);
}

inline void nc_prof_chunk_begin() {
    if (!nc_prof_enabled() || !nc_prof_state().active) return;
    NcProfState& st = nc_prof_state();
    bool pending = false;
    for (int d = 0; d < 16; ++d) if (st.devs[d].used > 1) { pending = true; break; }
    if (pending) nc_prof_flush_devs();
    for (int d = 0; d < 16; ++d) { st.devs[d].used = 0; st.devs[d].stream = nullptr; }
}

inline void nc_prof_chunk_end() {
    if (!nc_prof_enabled() || !nc_prof_state().active) return;
    nc_prof_flush_devs();
}

inline void nc_prof_touch(cudaStream_t stream) {
    if (!nc_prof_enabled() || !nc_prof_state().active) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
    NcProfState& st = nc_prof_state();
    NcProfDeviceTimeline& tl = st.devs[dev];
    if (tl.used != 0) return;
    if (tl.ev.empty()) {
        cudaEvent_t e = nullptr;
        if (cudaEventCreate(&e) != cudaSuccess) return;
        tl.ev.push_back(e);
        tl.label.push_back(NC_PROF_OTHER);
    }
    tl.stream = stream;
    if (cudaEventRecord(tl.ev[0], stream) != cudaSuccess) return;
    tl.label[0] = NC_PROF_OTHER;
    tl.used = 1;
}

inline void nc_prof_mark(int phase, cudaStream_t stream) {
    if (!nc_prof_enabled() || !nc_prof_state().active) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return;
    NcProfState& st = nc_prof_state();
    NcProfDeviceTimeline& tl = st.devs[dev];
    if (tl.used == 0) {
        nc_prof_touch(stream);
        if (tl.used == 0) return;
    }
    if (tl.used >= tl.ev.size()) {
        cudaEvent_t e = nullptr;
        if (cudaEventCreate(&e) != cudaSuccess) return;
        tl.ev.push_back(e);
        tl.label.push_back(NC_PROF_OTHER);
    }
    if (cudaEventRecord(tl.ev[tl.used], stream) != cudaSuccess) return;
    tl.label[tl.used] = phase;
    tl.used++;
}

inline void nc_prof_add_host(int phase, double ms) {
    if (!nc_prof_enabled() || !nc_prof_state().active) return;
    if (phase < 0 || phase >= NC_PROF_COUNT || ms < 0.0) return;
    NcProfState& st = nc_prof_state();
    st.host_ms[phase] += ms;
    st.host_n[phase]++;
}

inline void nc_prof_add_wall(double ms) {
    if (!nc_prof_enabled() || !nc_prof_state().active) return;
    if (ms < 0.0) return;
    NcProfState& st = nc_prof_state();
    st.wall_ms += ms;
    st.wall_n++;
}

inline void nc_prof_reset() {
    NcProfState& st = nc_prof_state();
    std::memset(st.acc_ms, 0, sizeof(st.acc_ms));
    std::memset(st.acc_n, 0, sizeof(st.acc_n));
    std::memset(st.host_ms, 0, sizeof(st.host_ms));
    std::memset(st.host_n, 0, sizeof(st.host_n));
    st.forwards = 0;
    st.wall_ms = 0.0;
    st.wall_n = 0;
}

inline void nc_prof_print_summary(bool reset, const char* tag = nullptr) {
    if (!nc_prof_enabled()) return;
    NcProfState& st = nc_prof_state();
    double gpu_total = 0.0;
    for (int p = 0; p < NC_PROF_COUNT; ++p) gpu_total += st.acc_ms[p];
    const double gpu_idle = st.acc_ms[NC_PROF_GPU_IDLE];
    const double gpu_compute = gpu_total > gpu_idle ? (gpu_total - gpu_idle) : 0.0;
    bool any_host = false;
    for (int p = 0; p < NC_PROF_COUNT; ++p) if (st.host_n[p] != 0) any_host = true;
    if (st.forwards == 0 && gpu_total == 0.0 && !any_host && st.wall_n == 0) return;
    const double wall_avg = st.wall_n > 0 ? st.wall_ms / (double)st.wall_n : 0.0;
    if (tag && *tag) {
        std::fprintf(stderr,
                     "[nc prof] request summary (%s): %llu forward call(s), GPU event timeline %.2f ms "
                     "[compute %.2f ms, GPU idle/host-gap %.2f ms], forward wall %.2f ms (%.2f ms/call)\n",
                     tag, st.forwards, gpu_total, gpu_compute, gpu_idle, st.wall_ms, wall_avg);
    } else {
        std::fprintf(stderr,
                     "[nc prof] phase summary: %llu forward call(s), GPU event timeline %.2f ms "
                     "[compute %.2f ms, GPU idle/host-gap %.2f ms], forward wall %.2f ms (%.2f ms/call)\n",
                     st.forwards, gpu_total, gpu_compute, gpu_idle, st.wall_ms, wall_avg);
    }
    for (int p = 0; p < NC_PROF_COUNT; ++p) {
        if (st.acc_n[p] == 0) continue;
        const double pct = gpu_total > 0.0 ? (100.0 * st.acc_ms[p] / gpu_total) : 0.0;
        std::fprintf(stderr, "  %-20s %10.2f ms  %5.1f%%  (%llu usages)\n",
                     nc_prof_phase_name(p), st.acc_ms[p], pct, st.acc_n[p]);
    }
    double host_total = 0.0;
    for (int p = 0; p < NC_PROF_COUNT; ++p) {
        if (st.host_n[p] == 0) continue;
        host_total += st.host_ms[p];
        std::fprintf(stderr, "  host %-15s %10.2f ms  (%llu usages)\n",
                     nc_prof_phase_name(p), st.host_ms[p], st.host_n[p]);
    }
    if (any_host) std::fprintf(stderr, "  host total              %10.2f ms\n", host_total);
    std::fflush(stderr);
    if (reset) nc_prof_reset();
}

inline void nc_prof_note_forward() {
    if (!nc_prof_enabled()) return;
    NcProfState& st = nc_prof_state();
    st.forwards++;
    if (nc_prof_each_delta_enabled()) {
        // NC_PROF_EACH_DELTA=1: print only this forward call's delta and reset (readable per-step output).
        nc_prof_print_summary(true, "forward_delta");
    } else if (nc_prof_truthy(std::getenv("NC_PROF_EACH"))) {
        nc_prof_print_summary(false);
    }
}

// Optional request boundaries (NC_PROF_REQ=1): reset at start of a request, print+reset at its end.
inline void nc_prof_request_begin() {
    if (!nc_prof_enabled() || !nc_prof_request_enabled()) return;
    nc_prof_reset();
}

inline void nc_prof_request_end(const char* label = nullptr) {
    if (!nc_prof_enabled() || !nc_prof_request_enabled()) return;
    nc_prof_print_summary(true, label && *label ? label : "request");
}

// Small host timer helper for CPU wait phases.
struct NcProfHostTimer {
    std::chrono::steady_clock::time_point t0;
    int phase;
    bool on;
    explicit NcProfHostTimer(int ph) : phase(ph), on(nc_prof_enabled() && nc_prof_state().active) {
        if (on) t0 = std::chrono::steady_clock::now();
    }
    void stop() {
        if (!on) return;
        const auto t1 = std::chrono::steady_clock::now();
        nc_prof_add_host(phase, std::chrono::duration<double, std::milli>(t1 - t0).count());
        on = false;
    }
};

}  // namespace strata::nemochonk

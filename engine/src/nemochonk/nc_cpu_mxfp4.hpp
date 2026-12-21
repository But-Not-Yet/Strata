// engine/src/nemochonk/nc_cpu_mxfp4.hpp - Runtime-dispatched AVX-512 / AVX2+FMA / ARM64 NEON / scalar MXFP4 + K-quant + Strata S_K CPU expert engine.
#pragma once

#include "nc_gguf.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::nemochonk {

enum class ExpertFmt : uint8_t {
    MXFP4 = 0, // Official OCP MXFP4 (E2M1 nibbles + UE8M0/32w scales)
    S4_K  = 1, // Strata S4_K (134 B / 256w, fwht64)
    S3_K  = 2, // Strata S3_K (102 B / 256w, fwht64)
    S2_K  = 3, // Strata S2_K (70  B / 256w, fwht64)
    KQUANT = 4, // Native GGUF K-quant / Q8_0 (see w1_qtype / w2_qtype)
};

// 40-byte CPU activation Q8_1 block (32 signed int8 quants + float scale d + exact float sum s = d * sum(qs))
struct NcCpuActQ8_1 {
    float d;
    float s;
    int8_t qs[32];
};

// A grouped CPU expert job: ONE expert evaluated across `count` (1..32) tokens in one pass over weight bytes!
struct CpuExpertGroup {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    const uint8_t* w1_packed = nullptr;  // MXFP4 w1, K-quant w1, or S_K w1 bytes
    const uint8_t* w1_scale  = nullptr;  // MXFP4 w1 UE8M0 scales (null for K-quant / S_K)
    const uint8_t* w2_packed = nullptr;  // MXFP4 w2, K-quant w2, or S_K w2 bytes
    const uint8_t* w2_scale  = nullptr;  // MXFP4 w2 UE8M0 scales (null for K-quant / S_K)
    int count = 0;                       // 1..32 tokens hitting this expert
    int token_idx[32] = {};
    float weight[32]  = {};
};

// Backwards-compatible single-token task helper (used by unit tests)
struct CpuExpertTask {
    const uint8_t* w1_packed = nullptr;
    const uint8_t* w1_scale  = nullptr;
    const uint8_t* w2_packed = nullptr;
    const uint8_t* w2_scale  = nullptr;
    const float*   latent_in = nullptr;
    float          weight    = 1.0f;
    int            token_idx = 0;
};

// Active CPU ISA name ("avx512-fma", "avx2-fma", "neon", or "scalar")
const char* active_mxfp4_cpu_isa() noexcept;
bool nc_cpu_has_avx2() noexcept;
bool nc_cpu_has_avx512() noexcept;

// Logical CPUs this process may run on: its affinity mask on Linux (a container cpuset, taskset, numactl),
// std::thread::hardware_concurrency() elsewhere. Always >= 1.
int nc_usable_cpu_count();
// Default CpuMxfp4Pool size when --cpu-threads is not given. The pool's workers spin while they wait for work,
// so this must not oversubscribe the CPUs counted by nc_usable_cpu_count(). Always >= 1.
// CpuMxfp4Pool(0) also honors NC_CPU_THREADS (a positive integer overrides the automatic size; experiments only,
// the default stays nc_auto_cpu_threads()). NC_CPU_PANEL_FAST=1 opts into the 2-FMA AVX-512 panel accumulation
// order (slightly different float rounding from the bit-exact order; see nc_mxfp4_panel_avx512_predeint_impl).
int nc_auto_cpu_threads();

// Runtime-dispatched K-quant CPU activation quantizer & dot products (used by CpuMxfp4Pool & unit tests)
void nc_quant_f32_to_q8_1_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept;
void nc_f32_to_bf16_cpu(const float* src, uint16_t* dst, size_t n) noexcept;
float nc_kquant_dot_q8_1_cpu(NcQuantType qt, const uint8_t* row, const NcCpuActQ8_1* act, int K) noexcept;
void nc_kquant_row_multi_tok_cpu(NcQuantType qt, const uint8_t* row,
                                 const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept;

class CpuMxfp4Pool {
public:
    explicit CpuMxfp4Pool(int num_threads = 0);
    ~CpuMxfp4Pool();

    CpuMxfp4Pool(const CpuMxfp4Pool&) = delete;
    CpuMxfp4Pool& operator=(const CpuMxfp4Pool&) = delete;

    int num_threads() const { return num_threads_; }

    // Fast grouped execution (1..32 tokens per expert read): supports MXFP4 + K-quants + S4_K + S3_K + S2_K!
    void run_groups(const CpuExpertGroup* groups, int n_groups,
                    const float* latent_in_all, float* out_accum, int n_tokens,
                    int latent_dim, int inter_dim, float clamp_scale);

    // Zero-syscall async dispatch on persistent coordinator thread
    void start_groups_async(const CpuExpertGroup* groups, int n_groups,
                            const float* latent_in_all, float* out_accum, int n_tokens,
                            int latent_dim, int inter_dim, float clamp_scale);
    void wait_groups_async();

    // Single-task convenience wrapper (unit tests)
    void run_tasks(const CpuExpertTask* tasks, int n_tasks,
                   float* out_accum, int n_tokens,
                   int latent_dim, int inter_dim, float clamp_scale);

private:
    void worker_loop(int tid);
    void async_loop();
    void run_single_range(int tid);

    int num_threads_ = 1;
    bool use_avx2_ = false;
    bool use_avx512_ = false;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> done_count_{0};
    std::atomic<int> sleeping_workers_{0};
    std::mutex worker_mu_;
    std::condition_variable worker_cv_;

    const CpuExpertGroup* cur_groups_ = nullptr;
    int cur_n_groups_ = 0;
    const float* cur_latent_all_ = nullptr;
    float* cur_out_ = nullptr;
    int cur_n_tokens_ = 0;
    int cur_latent_dim_ = 768;
    int cur_inter_dim_ = 4096;
    float cur_clamp_ = 16.0f;

    float* inter_data() noexcept { return inter_buf_.data() + inter_off_; }
    float* deint_data() noexcept { return deint_latent_.data() + deint_off_; }

    // Pre-transformed activation caches
    bool has_sk_groups_ = false;
    bool has_kq_groups_ = false;
    bool cur_predeint_ = false;   // phase 0/1 MXFP4 inputs are pre-deinterleaved (AVX-512 path)
    bool fast_panel_ = false;     // NC_CPU_PANEL_FAST=1: opt-in 2-FMA accumulation order
    int  cur_total_group_toks_ = 0;
    size_t inter_off_ = 0;        // float offset that makes inter_buf_.data()+inter_off_ 64-byte aligned
    size_t deint_off_ = 0;        // same for deint_latent_
    std::vector<float> deint_latent_;
    std::vector<strata::quant::sk::BlockQ8_1_G64> sk_x_q8_;
    std::vector<NcCpuActQ8_1> kq_x_q8_;
    std::vector<NcCpuActQ8_1> kq_inter_q8_;
    std::vector<int> grp_inter_off_;
    std::vector<float> inter_buf_;
    std::vector<float> tls_out_;
    std::atomic<int> phase_{0};
    std::atomic<int> next_work_{0};

    // Persistent async coordinator thread for GPU/CPU overlap
    std::thread async_thread_;
    std::atomic<uint64_t> async_epoch_{0};
    std::atomic<bool> async_done_{true};
    std::atomic<int> async_sleeping_{0};
    std::mutex async_mu_;
    std::condition_variable async_cv_;
    const CpuExpertGroup* async_groups_ = nullptr;
    int async_n_groups_ = 0;
    const float* async_latent_all_ = nullptr;
    float* async_out_ = nullptr;
    int async_n_tokens_ = 0;
    int async_latent_dim_ = 768;
    int async_inter_dim_ = 4096;
    float async_clamp_ = 16.0f;
};

// Runtime-dispatched single-row MXFP4 dot product (AVX2+FMA -> ARM64 NEON -> scalar)
float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K) noexcept;

// Internal AVX2+FMA hooks (compiled in nc_cpu_mxfp4_avx2.cpp, called only when nc_cpu_has_avx2())
#if defined(NC_HAVE_AVX2_TU)
float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept;
void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept;
void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept;

void nc_quant_f32_to_q8_1_avx2_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept;
void nc_q4k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q6k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q5k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q3k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept;
void nc_q8_0_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept;
void nc_f32_to_bf16_avx2_impl(const float* src, uint16_t* dst, size_t n) noexcept;
void nc_clamped_relu2_avx2_impl(const float* src, float* dst, int n, float clamp_scale) noexcept;
#endif

// Internal AVX-512 hooks (compiled in nc_cpu_mxfp4_avx512.cpp, called only when nc_cpu_has_avx512())
#if defined(NC_HAVE_AVX512_TU)
float nc_mxfp4_dot_f32_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                   const float* x, int K) noexcept;
// Panel of `nrows` consecutive rows (row r at packed_base + r*packed_stride, scale_base + r*scale_stride) for
// `cnt` (1..32; counts above 8 are split into 8-token panels inside). out_ptrs[m][r] receives the raw dot product (before clamped_relu2).
void nc_mxfp4_panel_avx512_impl(const uint8_t* packed_base, size_t packed_stride,
                                const uint8_t* scale_base, size_t scale_stride,
                                const float* const* x_ptrs, int cnt, int nrows, int K,
                                float* const* out_ptrs) noexcept;
// Same panel over pre-deinterleaved activations: each x_ptrs[m] row holds the same [even 16][odd 16] layout per
// 32-float MXFP4 block that nc_mxfp4_panel_avx512_impl builds internally (see nc_mxfp4_deinterleave_* below), so
// the pool can pay the de-interleave once per token instead of once per 64/32-row tile. fast=true selects the
// opt-in 2-FMA accumulation order (weights pre-scaled by the block UE8M0 scale); any out-of-range scale byte
// (0 or >=253) makes that call fall back to the bit-exact order. cnt>8 is split into 8-token batches inside.
void nc_mxfp4_panel_avx512_predeint_impl(const uint8_t* packed_base, size_t packed_stride,
                                         const uint8_t* scale_base, size_t scale_stride,
                                         const float* const* x_ptrs, int cnt, int nrows, int K,
                                         float* const* out_ptrs, bool fast) noexcept;
// De-interleave `rows` activation rows of length K (multiple of 32) from src (stride src_stride floats) into
// dst (stride K floats), converting each 32-float block to [even 16][odd 16].
void nc_mxfp4_deinterleave_rows_avx512_impl(const float* src, size_t src_stride,
                                            float* dst, int rows, int K) noexcept;
// In-place de-interleave of `cols` (multiple of 32) columns in each of `rows` rows at float stride row_stride.
void nc_mxfp4_deinterleave_cols_inplace_avx512_impl(float* base, size_t row_stride,
                                                    int rows, int cols) noexcept;
void nc_clamped_relu2_avx512_impl(const float* src, float* dst, int n, float clamp_scale) noexcept;
void nc_iq2xxs_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                         int cnt, int K, float* out_m) noexcept;
void nc_iq2xs_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                        int cnt, int K, float* out_m) noexcept;
void nc_iq3xxs_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                         int cnt, int K, float* out_m) noexcept;
void nc_mxfp4blk_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                           int cnt, int K, float* out_m) noexcept;
#endif

}  // namespace strata::nemochonk

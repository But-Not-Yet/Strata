// engine/src/nemochonk/nc_slot_alloc.hpp - Pure-host per-layer GPU expert slot allocation.
//
// Given per-layer expert frequency counts (eprof), distribute a fixed total number of GPU
// expert slots across MoE layers without changing total VRAM:
//   * Configured layers (non-null count row): start at min_slots and greedily take the
//     remaining slots with the largest marginal hit count. For a layer whose counts are
//     sorted descending, adding one slot beyond k slots has marginal count sorted[k].
//   * Unconfigured layers (null count row, e.g. MTP with a legacy NCEPROF1 profile):
//     keep fallback_slots_per_layer slots; the rest is greedily allocated to configured
//     layers. If the reservation cannot fit inside total_slots, fall back to uniform.
//   * No valid frequencies at all -> uniform distribution.
// Every layer is capped at num_experts, and the returned vector always sums to total_slots
// (given 0 <= total_slots <= num_layers * num_experts; otherwise an empty vector is returned).
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

namespace strata::nemochonk {

inline std::vector<int> nc_alloc_slots_by_layer(
    const std::vector<const uint64_t*>& layer_counts,
    int num_experts,
    int total_slots,
    int fallback_slots_per_layer,
    int min_slots = 8) {
    const int n = (int)layer_counts.size();
    if (n <= 0 || num_experts <= 0 || total_slots < 0) return {};
    if ((int64_t)total_slots > (int64_t)n * (int64_t)num_experts) return {};

    auto uniform = [&]() {
        std::vector<int> slots((size_t)n, 0);
        const int base = total_slots / n;
        const int rem = total_slots % n;
        for (int i = 0; i < n; ++i) slots[(size_t)i] = base + (i < rem ? 1 : 0);
        return slots;
    };

    const int min_s = std::clamp(min_slots, 0, num_experts);
    const int fb_s = std::clamp(fallback_slots_per_layer, 0, num_experts);

    struct Conf {
        int layer;
        std::vector<uint64_t> sorted;  // descending
    };
    std::vector<Conf> conf;
    conf.reserve((size_t)n);
    bool any_valid_freq = false;
    int64_t unconf_fixed = 0;

    for (int i = 0; i < n; ++i) {
        const uint64_t* c = layer_counts[(size_t)i];
        if (!c) {
            unconf_fixed += fb_s;
            continue;
        }
        Conf cf;
        cf.layer = i;
        cf.sorted.assign(c, c + num_experts);
        std::sort(cf.sorted.begin(), cf.sorted.end(), std::greater<uint64_t>());
        if (cf.sorted[0] > 0) any_valid_freq = true;
        conf.push_back(std::move(cf));
    }
    if (!any_valid_freq) return uniform();

    const int64_t min_total = unconf_fixed + (int64_t)conf.size() * (int64_t)min_s;
    if (min_total > (int64_t)total_slots) return uniform();

    std::vector<int> slots((size_t)n, 0);
    for (int i = 0; i < n; ++i) {
        slots[(size_t)i] = layer_counts[(size_t)i] ? min_s : fb_s;
    }
    int64_t remaining = (int64_t)total_slots - min_total;

    // Global greedy is equivalent to sorting every layer's remaining marginal counts and
    // taking the largest `remaining` ones (each layer's sorted counts are non-increasing).
    struct Cand {
        uint64_t count;
        int layer;
    };
    std::vector<Cand> cands;
    size_t total_cands = 0;
    total_cands = conf.size() * (size_t)(num_experts - min_s);
    cands.reserve(total_cands);
    for (const auto& cf : conf) {
        for (int k = min_s; k < num_experts; ++k) {
            cands.push_back(Cand{cf.sorted[(size_t)k], cf.layer});
        }
    }
    // Deterministic tie-break: earlier layer first (preserve layer order before stable sort).
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Cand& a, const Cand& b) { return a.count > b.count; });
    const int64_t take = std::min<int64_t>(remaining, (int64_t)cands.size());
    for (int64_t j = 0; j < take; ++j) {
        slots[(size_t)cands[(size_t)j].layer]++;
    }
    remaining -= take;

    // Configured layers are saturated; spill any leftover slots to unconfigured layers
    // (only reachable for extreme total_slots near num_layers * num_experts).
    if (remaining > 0) {
        for (int i = 0; i < n && remaining > 0; ++i) {
            if (layer_counts[(size_t)i]) continue;
            const int add = (int)std::min<int64_t>(remaining, (int64_t)num_experts - slots[(size_t)i]);
            if (add > 0) {
                slots[(size_t)i] += add;
                remaining -= add;
            }
        }
    }
    return slots;
}

}  // namespace strata::nemochonk

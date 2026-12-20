// engine/src/nemochonk/nc_adapt.hpp - Opt-in Qwen4-style adaptive expert cache helpers (pure host, no CUDA deps).
//
// The native Nc engine counts per-expert routing usage separately from the persisted eprof profile_hits:
//   * grouped prefill/verify chunks add the bucket's token count for every routed expert (GPU/peer/CPU);
//   * single-token decode adds 1 per lookup;
//   * each adaptive round decays every layer's usage by NC_ADAPT_DECAY, then pairs non-resident
//     candidates (usage >= NC_ADAPT_MIN_USAGE) with the lowest-usage unpinned resident slot when
//     candidate >= victim + NC_ADAPT_MIN_GAIN, orders all layers' pairs by gain, and launches at most
//     NC_ADAPT_SWAPS async H2D swaps.
// Nothing here touches CUDA; nc_engine.cu drives the actual copies and mapping updates.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace strata::nemochonk {

struct NcAdaptConfig {
    bool requested = false;
    bool enabled = false;
    int every = 64;            // NC_ADAPT_EVERY: rows/tokens accumulated between adaptive rounds (prefill chunk 2048 -> every chunk; decode 64 tokens)
    int swaps = 192;           // NC_ADAPT_SWAPS: max swaps per adaptive round (global across layers)
    float decay = 0.7f;        // NC_ADAPT_DECAY: usage multiplier applied at the start of each round
    float min_gain = 1.5f;     // NC_ADAPT_MIN_GAIN: required candidate_usage - victim_usage
    float min_usage = 2.0f;    // NC_ADAPT_MIN_USAGE: minimum decayed usage for a non-resident candidate
    float pin_frac = 0.0f;     // NC_ADAPT_PIN_FRAC: per-layer fraction of initial eprof-hot slots pinned (0 = off; sim showed pin 0.25 no gain)
    bool log_rounds = false;   // NC_ADAPT_LOG: emit one [nc adapt] round line per adaptive round (default off)
    static constexpr int kMaxSwapsPerRound = 256;
};

inline bool nc_adapt_env_bool(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    auto ieq = [](const char* a, const char* b) {
        while (*a && *b) {
            char ca = (*a >= 'A' && *a <= 'Z') ? (char)(*a - 'A' + 'a') : *a;
            char cb = (*b >= 'A' && *b <= 'Z') ? (char)(*b - 'A' + 'a') : *b;
            if (ca != cb) return false;
            ++a; ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return !(ieq(v, "0") || ieq(v, "off") || ieq(v, "false") || ieq(v, "no"));
}

inline int nc_adapt_env_int(const char* name, int def, int lo, int hi) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def;
    char* end = nullptr;
    long x = std::strtol(v, &end, 10);
    if (end == v || end == nullptr || *end != '\0') return def;
    if (x < (long)lo) x = (long)lo;
    if (x > (long)hi) x = (long)hi;
    return (int)x;
}

inline bool nc_adapt_env_double_raw(const char* name, double& out) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    char* end = nullptr;
    double x = std::strtod(v, &end);
    if (end == v || end == nullptr || *end != '\0' || !std::isfinite(x)) return false;
    out = x;
    return true;
}

inline float nc_adapt_env_float(const char* name, float def, double lo, double hi) {
    double x = 0.0;
    if (!nc_adapt_env_double_raw(name, x)) return def;
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    return (float)x;
}

inline NcAdaptConfig nc_adapt_config_from_env(bool elastic) {
    NcAdaptConfig c;
    c.requested = nc_adapt_env_bool("NC_EXPERT_ADAPT");
    c.enabled = c.requested && !elastic;
    c.every = nc_adapt_env_int("NC_ADAPT_EVERY", 64, 1, 1000000000);
    c.swaps = nc_adapt_env_int("NC_ADAPT_SWAPS", 192, 0, NcAdaptConfig::kMaxSwapsPerRound);
    double decay = 0.7;
    if (!nc_adapt_env_double_raw("NC_ADAPT_DECAY", decay) || decay < 0.0 || decay > 1.0) decay = 0.7;
    c.decay = (float)decay;  // outside [0,1] falls back like Qwen4's adapt_decay_checked
    c.min_gain = nc_adapt_env_float("NC_ADAPT_MIN_GAIN", 1.5f, 0.0, 1.0e6);
    c.min_usage = nc_adapt_env_float("NC_ADAPT_MIN_USAGE", 2.0f, 0.0, 1.0e9);
    c.pin_frac = nc_adapt_env_float("NC_ADAPT_PIN_FRAC", 0.0f, 0.0, 1.0);
    c.log_rounds = nc_adapt_env_bool("NC_ADAPT_LOG");
    return c;
}

// Mark the top floor(vram_slots * frac) initial resident slots (ranked per layer by eprof counts descending,
// slot ascending on ties) as pinned against adaptive eviction. No profile or frac<=0 => no pins.
inline void nc_adapt_compute_pinned_slots(const uint64_t* counts, int E,
                                          const std::vector<int>& slot_to_expert,
                                          int vram_slots, float frac,
                                          std::vector<uint8_t>& pinned) {
    if (vram_slots < 0) vram_slots = 0;
    pinned.assign((size_t)vram_slots, 0);
    if (counts == nullptr || E <= 0 || vram_slots <= 0 || !(frac > 0.0f)) return;
    int n = (int)std::floor((double)vram_slots * (double)frac);
    if (n <= 0) return;
    struct Ent { uint64_t count; int slot; int expert; };
    std::vector<Ent> ents;
    ents.reserve((size_t)vram_slots);
    for (int s = 0; s < vram_slots; ++s) {
        const int e = (s < (int)slot_to_expert.size()) ? slot_to_expert[(size_t)s] : -1;
        if (e < 0 || e >= E) continue;
        ents.push_back({counts[e], s, e});
    }
    std::sort(ents.begin(), ents.end(), [](const Ent& a, const Ent& b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.slot != b.slot) return a.slot < b.slot;
        return a.expert < b.expert;
    });
    if (n > (int)ents.size()) n = (int)ents.size();
    for (int i = 0; i < n; ++i) pinned[(size_t)ents[(size_t)i].slot] = 1;
}

struct NcAdaptSwap {
    float gain = 0.0f;
    float cand_usage = 0.0f;
    float victim_usage = 0.0f;
    int layer = -1;       // ordinal in the caller's layer list
    int gpu_slot = -1;
    int cand = -1;        // non-resident expert to copy in
    int victim_slot = -1; // GPU0 slot to overwrite
    int old_expert = -1;  // occupant evicted from victim_slot
};

// Select this layer's candidate/victim pairs using decayed usage:
//   candidate: not resident on GPU0, not in a peer static slot, promotable (host copy exists), usage >= min_usage
//   victim:    resident in GPU0, not blocked (not pinned and not used by the current chunk), lowest usage first;
//              slot_last_use (optional) and slot index break equal-usage ties.
// Candidates and victims are sorted independently and paired rank-wise; pairing stops at the first pair whose
// candidate does not beat its victim by min_gain. Each slot/expert appears at most once.
inline void nc_adapt_select_layer_swaps(
        int layer, int gpu_slot, int E, int vram_slots,
        const std::vector<int>& expert_to_slot,
        const std::vector<int>& slot_to_expert,
        const std::vector<int>* peer_expert_to_slot,
        const std::vector<float>& usage,
        const std::vector<uint8_t>& slot_blocked,
        const std::vector<uint8_t>& promotable,
        const std::vector<uint64_t>* slot_last_use,
        float min_usage, float min_gain,
        std::vector<NcAdaptSwap>& out) {
    if (E <= 0 || vram_slots <= 0 || (int)usage.size() < E) return;
    struct Cand { float u; int e; };
    struct Vict { float u; int slot; int e; uint64_t last; };
    std::vector<Cand> cands;
    std::vector<Vict> victs;
    cands.reserve((size_t)E);
    victs.reserve((size_t)vram_slots);
    for (int e = 0; e < E; ++e) {
        if (e >= (int)expert_to_slot.size() || expert_to_slot[(size_t)e] >= 0) continue;
        if (peer_expert_to_slot != nullptr && e < (int)peer_expert_to_slot->size() &&
            (*peer_expert_to_slot)[(size_t)e] >= 0) continue;
        if (e >= (int)promotable.size() || !promotable[(size_t)e]) continue;
        const float u = usage[(size_t)e];
        if (!(u >= min_usage)) continue;
        cands.push_back({u, e});
    }
    for (int s = 0; s < vram_slots; ++s) {
        if (s < (int)slot_blocked.size() && slot_blocked[(size_t)s]) continue;
        const int e = (s < (int)slot_to_expert.size()) ? slot_to_expert[(size_t)s] : -1;
        if (e < 0 || e >= E) continue;
        const uint64_t last = (slot_last_use != nullptr && s < (int)slot_last_use->size())
                                  ? (*slot_last_use)[(size_t)s] : 0;
        victs.push_back({usage[(size_t)e], s, e, last});
    }
    if (cands.empty() || victs.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.u != b.u) return a.u > b.u;
        return a.e < b.e;
    });
    std::sort(victs.begin(), victs.end(), [](const Vict& a, const Vict& b) {
        if (a.u != b.u) return a.u < b.u;
        if (a.last != b.last) return a.last < b.last;
        return a.slot < b.slot;
    });
    const size_t nc = std::min(cands.size(), victs.size());
    for (size_t i = 0; i < nc; ++i) {
        if (!(cands[i].u >= victs[i].u + min_gain)) break;
        NcAdaptSwap sw;
        sw.gain = cands[i].u - victs[i].u;
        sw.cand_usage = cands[i].u;
        sw.victim_usage = victs[i].u;
        sw.layer = layer;
        sw.gpu_slot = gpu_slot;
        sw.cand = cands[i].e;
        sw.victim_slot = victs[i].slot;
        sw.old_expert = victs[i].e;
        out.push_back(sw);
    }
}

// Global ordering across layers: highest gain first, deterministic tie-break; keep at most max_swaps.
inline void nc_adapt_order_swaps(std::vector<NcAdaptSwap>& swaps, int max_swaps) {
    std::sort(swaps.begin(), swaps.end(), [](const NcAdaptSwap& a, const NcAdaptSwap& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.layer != b.layer) return a.layer < b.layer;
        if (a.victim_slot != b.victim_slot) return a.victim_slot < b.victim_slot;
        return a.cand < b.cand;
    });
    if (max_swaps <= 0) swaps.clear();
    else if ((int)swaps.size() > max_swaps) swaps.resize((size_t)max_swaps);
}

}  // namespace strata::nemochonk

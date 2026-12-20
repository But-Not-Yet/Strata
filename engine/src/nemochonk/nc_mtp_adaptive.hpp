// engine/src/nemochonk/nc_mtp_adaptive.hpp - Pure-CPU adaptive MTP draft-depth policy.
// No CUDA/HIP dependencies: the threshold transitions are unit tested on the host (nc_mtp_adaptive_test.cpp).
#pragma once
#include <algorithm>

namespace strata::nemochonk {

// Tracks the per-MTP-step draft acceptance (accepted / offered at the current depth) with an EMA and
// picks a draft ceiling in {0, 1, max_depth}:
//   ema >= up_depth2 : at depth 1, rise to max_depth (2 in the usual --mtp-depth 2 setup)
//   ema >= keep_max  : while at max_depth, stay there (hysteresis against depth 1 <-> max flip-flop)
//   ema >= off       : depth 1
//   ema <  off       : plain decode (depth 0); one depth-1 probe runs every probe_interval steps
// Adaptive sessions start at depth 1 with EMA 0.50, so short/mid replies do not pay the depth-2
// verify cost until acceptance is clearly high, and low acceptance drops to 0 after ~2 misses.
struct NcMtpAdaptiveState {
    double ema = 0.50;
    int eff_depth = 1;
    int cooldown = 0;             // plain-decode steps since the last depth-1 probe
};

struct NcMtpAdaptiveThresholds {
    double alpha = 0.30;          // weight of the newest observation in the EMA
    double up_depth2 = 0.70;      // EMA needed at depth 1 to rise to max_depth
    double keep_max = 0.55;       // EMA needed to stay at max_depth (below up_depth2: hysteresis)
    double off = 0.35;            // EMA below which drafts turn off (depth 0)
    int probe_interval = 16;      // plain-decode steps between depth-1 probes while off (0 = never)
};

inline void nc_mtp_adaptive_reset(NcMtpAdaptiveState& s, int max_depth) {
    s.ema = 0.50;
    s.eff_depth = (max_depth > 1) ? 1 : std::max(0, max_depth);
    s.cooldown = 0;
}

// Decide the draft ceiling for the next step (before lookup/MTP drafting).
inline int nc_mtp_adaptive_request(NcMtpAdaptiveState& s, int max_depth,
                                   const NcMtpAdaptiveThresholds& t = {}) {
    if (max_depth <= 1) return std::max(0, max_depth);
    int req = std::clamp(s.eff_depth, 0, max_depth);
    if (req == 0 && t.probe_interval > 0 && ++s.cooldown >= t.probe_interval) {
        s.cooldown = 0;
        req = 1;
    }
    return req;
}

// Feed one MTP verify step (never a suffix-lookup step) into the controller.
inline void nc_mtp_adaptive_observe(NcMtpAdaptiveState& s, int accepted, int drafted, int max_depth,
                                    const NcMtpAdaptiveThresholds& t = {}) {
    if (max_depth <= 1 || drafted <= 0) return;
    const double obs = (double)std::clamp(accepted, 0, drafted) / (double)drafted;
    s.ema = (1.0 - t.alpha) * s.ema + t.alpha * obs;
    if (s.ema < t.off) {
        s.eff_depth = 0;
    } else if (s.eff_depth >= 2) {
        s.eff_depth = (s.ema >= t.keep_max) ? max_depth : 1;
    } else {
        s.eff_depth = (s.ema >= t.up_depth2) ? max_depth : 1;
    }
    s.cooldown = 0;
}

}  // namespace strata::nemochonk

// engine/src/nemochonk/nc_mtp_adaptive_test.cpp - Pure-CPU tests for the adaptive MTP depth policy.
#include "nc_mtp_adaptive.hpp"

#include <cstdio>

using namespace strata::nemochonk;

static int g_failures = 0;

static void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

int main() {
    const NcMtpAdaptiveThresholds t;

    // 1. Adaptive sessions start at depth 1 (not max_depth), with a neutral 0.50 EMA.
    {
        NcMtpAdaptiveState s;
        nc_mtp_adaptive_reset(s, 2);
        check(s.eff_depth == 1, "reset(max_depth=2) starts at depth 1");
        check(s.ema == 0.50, "reset EMA is 0.50");
        check(nc_mtp_adaptive_request(s, 2, t) == 1, "first request uses depth 1");
    }

    // 2. Mid acceptance (~45-60%) stays at depth 1 and never falls to 0 or rises to 2.
    {
        NcMtpAdaptiveState s;
        nc_mtp_adaptive_reset(s, 2);
        int min_d = 99, max_d = -1;
        for (int i = 0; i < 200; ++i) {
            const int acc = (i % 2 == 0) ? 1 : 0;   // 50% single-draft acceptance
            nc_mtp_adaptive_observe(s, acc, 1, 2, t);
            const int req = nc_mtp_adaptive_request(s, 2, t);
            if (req < min_d) min_d = req;
            if (req > max_d) max_d = req;
        }
        check(min_d == 1 && max_d == 1, "50% acceptance holds depth 1 for 200 steps");
    }

    // 3. High acceptance rises from depth 1 to depth 2 at EMA >= 0.70.
    {
        NcMtpAdaptiveState s;
        nc_mtp_adaptive_reset(s, 2);
        nc_mtp_adaptive_observe(s, 1, 1, 2, t);   // 0.50 -> 0.65
        check(s.eff_depth == 1, "one hit (EMA 0.65) keeps depth 1");
        nc_mtp_adaptive_observe(s, 1, 1, 2, t);   // 0.65 -> 0.755
        check(s.eff_depth == 2, "two hits (EMA 0.755) rise to depth 2");
        check(nc_mtp_adaptive_request(s, 2, t) == 2, "request reports depth 2 after rise");
    }

    // 4. Depth-2 hysteresis: stays at 2 down to EMA 0.55, drops to 1 below it (not straight to 0).
    {
        NcMtpAdaptiveState s;
        s.ema = 0.60; s.eff_depth = 2; s.cooldown = 0;
        nc_mtp_adaptive_observe(s, 1, 2, 2, t);   // obs 0.5 -> 0.57
        check(s.eff_depth == 2, "depth 2 stays at EMA 0.57 (>= 0.55)");
        nc_mtp_adaptive_observe(s, 0, 2, 2, t);   // 0.57 -> 0.399
        check(s.eff_depth == 1, "depth 2 drops to depth 1 at EMA 0.399 (< 0.55, >= 0.35)");
    }

    // 5. Low acceptance drops to depth 0 after two misses, then probes once every 16 steps.
    {
        NcMtpAdaptiveState s;
        nc_mtp_adaptive_reset(s, 2);
        nc_mtp_adaptive_observe(s, 0, 1, 2, t);   // 0.50 -> ~0.35 (not below off yet)
        check(s.eff_depth == 1, "one miss keeps depth 1");
        nc_mtp_adaptive_observe(s, 0, 1, 2, t);   // ~0.35 -> ~0.245 (< 0.35)
        check(s.eff_depth == 0, "two misses drop to depth 0");
        for (int i = 1; i < 16; ++i) {
            check(nc_mtp_adaptive_request(s, 2, t) == 0, "depth 0 plain decode before probe interval");
        }
        check(nc_mtp_adaptive_request(s, 2, t) == 1, "16th step probes at depth 1");
        check(s.cooldown == 0, "probe resets cooldown");
        check(nc_mtp_adaptive_request(s, 2, t) == 0, "after a probe, back to plain decode until next interval");
    }

    // 6. A successful probe can recover depth 1; a failed probe stays off.
    {
        NcMtpAdaptiveState s;
        s.ema = 0.20; s.eff_depth = 0; s.cooldown = 0;
        nc_mtp_adaptive_observe(s, 1, 1, 2, t);   // 0.20 -> 0.44 (>= 0.35, < 0.70)
        check(s.eff_depth == 1, "successful probe recovers depth 1");
        s.ema = 0.20; s.eff_depth = 0; s.cooldown = 0;
        nc_mtp_adaptive_observe(s, 0, 1, 2, t);   // 0.20 -> 0.14 (< 0.35)
        check(s.eff_depth == 0, "failed probe stays at depth 0");
    }

    // 7. Configured max depth > 2: high acceptance rises to the configured cap; depth <= 1 is untouched.
    {
        NcMtpAdaptiveState s;
        nc_mtp_adaptive_reset(s, 3);
        for (int i = 0; i < 4; ++i) nc_mtp_adaptive_observe(s, 1, 1, 3, t);
        check(s.eff_depth == 3, "high acceptance reaches configured max_depth 3");
        check(nc_mtp_adaptive_request(s, 3, t) == 3, "request reports configured max_depth 3");

        nc_mtp_adaptive_reset(s, 1);
        check(nc_mtp_adaptive_request(s, 1, t) == 1, "max_depth 1 stays at 1");
        nc_mtp_adaptive_observe(s, 0, 1, 1, t);
        check(nc_mtp_adaptive_request(s, 1, t) == 1, "max_depth 1 ignores adaptive off");

        nc_mtp_adaptive_reset(s, 0);
        check(nc_mtp_adaptive_request(s, 0, t) == 0, "max_depth 0 requests plain decode");
        s.ema = 0.50; s.eff_depth = 1;
        nc_mtp_adaptive_observe(s, 0, 0, 2, t);
        check(s.eff_depth == 1 && s.ema == 0.50, "zero drafted tokens leaves state untouched");
    }

    if (g_failures == 0) {
        std::printf("[PASS] nc_mtp_adaptive policy transitions (7 groups)\n");
        return 0;
    }
    std::printf("[FAIL] nc_mtp_adaptive policy transitions: %d failure(s)\n", g_failures);
    return 1;
}

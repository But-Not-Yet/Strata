// engine/src/nemochonk/nc_slot_alloc_test.cpp - Pure-host unit test for per-layer slot allocation.
#include "nc_slot_alloc.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace strata::nemochonk;

static bool g_ok = true;

static void check(bool cond, const char* name) {
    if (cond) {
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s\n", name);
        g_ok = false;
    }
}

static long long sum_slots(const std::vector<int>& v) {
    return std::accumulate(v.begin(), v.end(), 0LL);
}

static bool exact_sum(const std::vector<int>& v, int n, int total) {
    if ((int)v.size() != n) return false;
    return sum_slots(v) == (long long)total;
}

static bool within_bounds(const std::vector<int>& v, int lo, int hi) {
    for (int x : v) {
        if (x < lo || x > hi) return false;
    }
    return true;
}

// Weighted coverage of the top `s` experts in one layer.
static uint64_t layer_coverage(const std::vector<uint64_t>& row, int s) {
    std::vector<uint64_t> tmp = row;
    std::sort(tmp.begin(), tmp.end(), std::greater<uint64_t>());
    uint64_t sum = 0;
    for (int i = 0; i < s && i < (int)tmp.size(); ++i) sum += tmp[(size_t)i];
    return sum;
}

// Independent reference greedy for configured layers (fixed unconfigured slots):
// repeatedly pick the largest next marginal via a max-heap.
static long long ref_greedy_coverage(const std::vector<std::vector<uint64_t>>& rows,
                                     const std::vector<const uint64_t*>& ptrs,
                                     const std::vector<int>& init_slots,
                                     int total_slots,
                                     int min_slots) {
    const int n = (int)rows.size();
    const int E = rows.empty() ? 0 : (int)rows[0].size();
    std::vector<int> slots = init_slots;
    long long used = sum_slots(slots);
    for (int i = 0; i < n; ++i) {
        if (ptrs[(size_t)i]) slots[(size_t)i] = min_slots;
    }
    used = sum_slots(slots);
    std::vector<std::vector<uint64_t>> sorted((size_t)n);
    for (int i = 0; i < n; ++i) {
        if (!ptrs[(size_t)i]) continue;
        sorted[(size_t)i] = rows[(size_t)i];
        std::sort(sorted[(size_t)i].begin(), sorted[(size_t)i].end(), std::greater<uint64_t>());
    }
    while (used < total_slots) {
        uint64_t best = 0;
        int best_i = -1;
        for (int i = 0; i < n; ++i) {
            if (!ptrs[(size_t)i]) continue;
            if (slots[(size_t)i] >= E) continue;
            const uint64_t m = sorted[(size_t)i][(size_t)slots[(size_t)i]];
            if (best_i < 0 || m > best) {
                best = m;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        slots[(size_t)best_i]++;
        used++;
    }
    long long cov = 0;
    for (int i = 0; i < n; ++i) {
        if (!ptrs[(size_t)i]) continue;
        cov += (long long)layer_coverage(rows[(size_t)i], slots[(size_t)i]);
    }
    return cov;
}

int main() {
    // ------------------------------------------------------------------
    // 1. Uniform fallback: no profile rows, all-zero profile rows, 0 slots.
    // ------------------------------------------------------------------
    {
        const int n = 29, E = 512, total = 5017, fb = 173;
        std::vector<const uint64_t*> none((size_t)n, nullptr);
        auto s = nc_alloc_slots_by_layer(none, E, total, fb, 8);
        bool ok = exact_sum(s, n, total) && within_bounds(s, 173, 173);
        auto s2 = nc_alloc_slots_by_layer(none, E, total + 3, fb, 8);
        ok = ok && exact_sum(s2, n, total + 3) &&
             s2[0] == 174 && s2[1] == 174 && s2[2] == 174 && s2[3] == 173 && s2[28] == 173;
        std::vector<std::vector<uint64_t>> zeros((size_t)n, std::vector<uint64_t>((size_t)E, 0));
        std::vector<const uint64_t*> zp((size_t)n);
        for (int i = 0; i < n; ++i) zp[(size_t)i] = zeros[(size_t)i].data();
        auto s3 = nc_alloc_slots_by_layer(zp, E, total, fb, 8);
        ok = ok && exact_sum(s3, n, total) && within_bounds(s3, 173, 173);
        auto s0 = nc_alloc_slots_by_layer(none, E, 0, fb, 8);
        ok = ok && exact_sum(s0, n, 0) && within_bounds(s0, 0, 0);
        check(ok, "uniform fallback (no rows, zero rows, nondivisible total, zero slots)");
    }

    // ------------------------------------------------------------------
    // 2. All 29 layers configured (28 trunk + MTP): greedy shifts slots to
    //    cold layers with high tails and away from saturated hot layers.
    // ------------------------------------------------------------------
    {
        const int n = 29, E = 512, total = 29 * 173, fb = 173, min_s = 8;
        std::vector<std::vector<uint64_t>> rows((size_t)n, std::vector<uint64_t>((size_t)E, 0));
        for (int L = 0; L < n; ++L) {
            auto& r = rows[(size_t)L];
            if (L < 7) {
                // Cold layers: slowly decaying Zipf tail, next-slot marginals stay large.
                for (int e = 0; e < E; ++e) r[(size_t)e] = (uint64_t)(200000 / (e + 1));
            } else if (L < 28) {
                // Hot trunk layers: top 150 experts saturated, marginal drops sharply after.
                for (int e = 0; e < E; ++e) r[(size_t)e] = (e < 150) ? 100000ULL : 500ULL;
                for (int e = 150; e < E; ++e) r[(size_t)e] = (e < 173) ? 500ULL : 1ULL;
            } else {
                // MTP: saturated top 120.
                for (int e = 0; e < E; ++e) r[(size_t)e] = (e < 120) ? 100000ULL : 20ULL;
            }
        }
        std::vector<const uint64_t*> ptrs((size_t)n);
        for (int i = 0; i < n; ++i) ptrs[(size_t)i] = rows[(size_t)i].data();
        auto slots = nc_alloc_slots_by_layer(ptrs, E, total, fb, min_s);
        bool ok = exact_sum(slots, n, total) && within_bounds(slots, min_s, E);
        // Cold layers (L00..L06) should beat uniform 173; hot layers should drop below it.
        long long cold_sum = 0, hot_sum = 0;
        for (int i = 0; i < 7; ++i) cold_sum += slots[(size_t)i];
        for (int i = 7; i < 28; ++i) hot_sum += slots[(size_t)i];
        ok = ok && slots[0] > 173 && slots[0] > slots[27];
        ok = ok && cold_sum > 7LL * 173;
        ok = ok && hot_sum < 21LL * 173;
        // Coverage must match independent reference greedy.
        std::vector<int> fixed((size_t)n, 0);
        const long long ref_cov = ref_greedy_coverage(rows, ptrs, fixed, total, min_s);
        long long my_cov = 0;
        for (int i = 0; i < n; ++i) my_cov += (long long)layer_coverage(rows[(size_t)i], slots[(size_t)i]);
        ok = ok && my_cov == ref_cov;
        check(ok, "all 29 layers configured (bounds, sum, cold/hot shift, greedy optimality)");
        if (!ok) {
            std::printf("  slots[0]=%d slots[27]=%d cold_sum=%lld hot_sum=%lld cov=%lld ref=%lld\n",
                        slots[0], slots[27], cold_sum, hot_sum, my_cov, ref_cov);
        }
    }

    // ------------------------------------------------------------------
    // 3. 28 trunk rows configured + 1 unconfigured MTP (legacy NCEPROF1):
    //    MTP keeps fallback slots; trunk greedily shares the rest.
    // ------------------------------------------------------------------
    {
        const int n = 29, E = 512, total = 29 * 173, fb = 173, min_s = 8;
        std::vector<std::vector<uint64_t>> rows((size_t)n, std::vector<uint64_t>((size_t)E, 0));
        for (int L = 0; L < 28; ++L) {
            auto& r = rows[(size_t)L];
            for (int e = 0; e < E; ++e) {
                if (L < 4) r[(size_t)e] = (uint64_t)(100000 / (e + 1));
                else r[(size_t)e] = (e < 160) ? 50000ULL : 10ULL;
            }
        }
        std::vector<const uint64_t*> ptrs((size_t)n, nullptr);
        for (int i = 0; i < 28; ++i) ptrs[(size_t)i] = rows[(size_t)i].data();
        // MTP row intentionally nullptr = unconfigured.
        auto slots = nc_alloc_slots_by_layer(ptrs, E, total, fb, min_s);
        bool ok = exact_sum(slots, n, total) && within_bounds(slots, min_s, E);
        ok = ok && slots[28] == fb;
        long long trunk_sum = 0;
        for (int i = 0; i < 28; ++i) trunk_sum += slots[(size_t)i];
        ok = ok && trunk_sum == (long long)(total - fb);
        ok = ok && slots[0] > 173;
        // Reference greedy with MTP fixed at fallback.
        std::vector<int> fixed((size_t)n, 0);
        fixed[28] = fb;
        // ref_greedy_coverage resets configured layers to min_s and keeps unconfigured fixed.
        const long long ref_cov = ref_greedy_coverage(rows, ptrs, fixed, total, min_s);
        long long my_cov = 0;
        for (int i = 0; i < n; ++i) my_cov += (long long)layer_coverage(rows[(size_t)i], slots[(size_t)i]);
        ok = ok && my_cov == ref_cov;
        check(ok, "28 configured + 1 unconfigured layer keeps fallback, sum exact");

        // Remaining slots insufficient for configured min_slots -> uniform fallback.
        // n=4, E=64, total=30, fb=10, min=8: 1 unconfigured*10 + 3*8 = 34 > 30 -> uniform [8,8,7,7].
        const int n4 = 4, E4 = 64, tot4 = 30, fb4 = 10, min4 = 8;
        std::vector<std::vector<uint64_t>> rows4((size_t)n4, std::vector<uint64_t>((size_t)E4, 1));
        std::vector<const uint64_t*> ptrs4((size_t)n4, nullptr);
        for (int i = 0; i < 3; ++i) ptrs4[(size_t)i] = rows4[(size_t)i].data();
        auto s4 = nc_alloc_slots_by_layer(ptrs4, E4, tot4, fb4, min4);
        bool ok4 = exact_sum(s4, n4, tot4) && s4[0] == 8 && s4[1] == 8 && s4[2] == 7 && s4[3] == 7;
        check(ok4, "unconfigured reservation + min_slots overflow falls back to uniform");
    }

    // ------------------------------------------------------------------
    // 4. Extreme skew, E cap, min_slots parameterization.
    // ------------------------------------------------------------------
    {
        // One-expert-only layer gets min_slots; all remaining marginals go to the other layer.
        const int E = 16, n = 2, total = 18, min_s = 2;
        std::vector<uint64_t> r0((size_t)E, 0), r1((size_t)E, 10);
        r0[0] = 1000;
        std::vector<const uint64_t*> ptrs = {r0.data(), r1.data()};
        auto s = nc_alloc_slots_by_layer(ptrs, E, total, 0, min_s);
        check(exact_sum(s, n, total) && s[0] == 2 && s[1] == 16,
              "extreme within-layer skew (next marginal = sorted[k])");

        // High total forces both layers to the E cap, sum still exact.
        const int E2 = 8, n2 = 2, total2 = 16;
        std::vector<uint64_t> a((size_t)E2, 100), b((size_t)E2, 1);
        std::vector<const uint64_t*> p2 = {a.data(), b.data()};
        auto s2 = nc_alloc_slots_by_layer(p2, E2, total2, 0, 2);
        check(exact_sum(s2, n2, total2) && s2[0] == 8 && s2[1] == 8,
              "per-layer E cap with exact total conservation");

        // total_slots exactly n*min_slots.
        const int n3 = 29, E3 = 512, min3 = 8;
        std::vector<std::vector<uint64_t>> r3((size_t)n3, std::vector<uint64_t>((size_t)E3, 1));
        std::vector<const uint64_t*> p3((size_t)n3);
        for (int i = 0; i < n3; ++i) p3[(size_t)i] = r3[(size_t)i].data();
        auto s3 = nc_alloc_slots_by_layer(p3, E3, n3 * min3, 173, min3);
        check(exact_sum(s3, n3, n3 * min3) && within_bounds(s3, min3, min3),
              "min_slots lower bound when total == layers * min_slots");

        // Parameterized min_slots=3 and min_slots > E clamps to E.
        const int E4 = 10, n4 = 3;
        std::vector<std::vector<uint64_t>> r4((size_t)n4, std::vector<uint64_t>((size_t)E4, 1));
        std::vector<const uint64_t*> p4((size_t)n4);
        for (int i = 0; i < n4; ++i) p4[(size_t)i] = r4[(size_t)i].data();
        auto s4 = nc_alloc_slots_by_layer(p4, E4, 9, 0, 3);
        bool ok4 = exact_sum(s4, n4, 9) && within_bounds(s4, 3, 3);

        const int E5 = 4, n5 = 2, total5 = 8;
        std::vector<std::vector<uint64_t>> r5((size_t)n5, std::vector<uint64_t>((size_t)E5, 1));
        std::vector<const uint64_t*> p5((size_t)n5);
        for (int i = 0; i < n5; ++i) p5[(size_t)i] = r5[(size_t)i].data();
        auto s5 = nc_alloc_slots_by_layer(p5, E5, total5, 0, 8);  // min_slots clamped to E=4
        bool ok5 = exact_sum(s5, n5, total5) && s5[0] == 4 && s5[1] == 4;
        // total below clamped minimum (6 < 2*4) falls back to uniform.
        auto s6 = nc_alloc_slots_by_layer(p5, E5, 6, 0, 8);
        bool ok6 = exact_sum(s6, n5, 6) && s6[0] == 3 && s6[1] == 3;
        check(ok4 && ok5 && ok6, "min_slots parameterization and clamp to E");
    }

    // ------------------------------------------------------------------
    // 5. Total conservation sweep over mixed configured/unconfigured layers.
    // ------------------------------------------------------------------
    {
        const int n = 5, E = 7, fb = 2, min_s = 1;
        std::vector<std::vector<uint64_t>> rows((size_t)n, std::vector<uint64_t>((size_t)E, 0));
        for (int e = 0; e < E; ++e) {
            rows[0][(size_t)e] = (uint64_t)(50 - e * 5);
            rows[2][(size_t)e] = (uint64_t)(e == 0 ? 100 : 0);
            rows[4][(size_t)e] = (uint64_t)(10 / (e + 1));
        }
        std::vector<const uint64_t*> ptrs((size_t)n, nullptr);
        ptrs[0] = rows[0].data();
        ptrs[2] = rows[2].data();
        ptrs[4] = rows[4].data();
        bool ok = true;
        for (int total = 0; total <= n * E; ++total) {
            auto s = nc_alloc_slots_by_layer(ptrs, E, total, fb, min_s);
            if (!exact_sum(s, n, total) || !within_bounds(s, 0, E)) {
                ok = false;
                break;
            }
            if (total >= 2 * fb + 3 * min_s) {
                if (s[1] < fb || s[3] < fb) {
                    ok = false;
                    break;
                }
            }
        }
        auto bad = nc_alloc_slots_by_layer(ptrs, E, n * E + 1, fb, min_s);
        ok = ok && bad.empty();
        check(ok, "total conservation sweep and invalid total guard");
    }

    std::printf("%s\n", g_ok ? "ALL PASS" : "SOME FAILED");
    return g_ok ? 0 : 1;
}

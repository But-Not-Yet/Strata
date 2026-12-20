// engine/src/nemochonk/nc_adapt_test.cpp - Pure-host unit test for the opt-in adaptive expert-cache planner.
#include "nc_adapt.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::nemochonk;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("[FAIL] %s (line %d)\n", msg, __LINE__); ++g_fail; } } while (0)

static bool nearly(float a, float b) { return std::fabs(a - b) <= 1e-5f; }

int main() {
    // 1) Defaults and env parsing.
    {
        unsetenv("NC_EXPERT_ADAPT");
        unsetenv("NC_ADAPT_EVERY");
        unsetenv("NC_ADAPT_SWAPS");
        unsetenv("NC_ADAPT_DECAY");
        unsetenv("NC_ADAPT_MIN_GAIN");
        unsetenv("NC_ADAPT_MIN_USAGE");
        unsetenv("NC_ADAPT_PIN_FRAC");
        NcAdaptConfig c = nc_adapt_config_from_env(false);
        CHECK(!c.requested && !c.enabled, "default disabled");
        CHECK(c.every == 64 && c.swaps == 192, "default every/swaps");
        CHECK(nearly(c.decay, 0.7f) && nearly(c.min_gain, 1.5f) && nearly(c.min_usage, 2.0f) && nearly(c.pin_frac, 0.0f),
              "default decay/gain/usage/pin");

        setenv("NC_EXPERT_ADAPT", "1", 1);
        setenv("NC_ADAPT_EVERY", "8", 1);
        setenv("NC_ADAPT_SWAPS", "96", 1);
        setenv("NC_ADAPT_DECAY", "0.92", 1);
        setenv("NC_ADAPT_MIN_GAIN", "2.5", 1);
        setenv("NC_ADAPT_MIN_USAGE", "3.0", 1);
        setenv("NC_ADAPT_PIN_FRAC", "0.5", 1);
        c = nc_adapt_config_from_env(false);
        CHECK(c.requested && c.enabled, "env enables adapt");
        CHECK(c.every == 8 && c.swaps == 96, "env every/swaps override");
        CHECK(nearly(c.decay, 0.92f) && nearly(c.min_gain, 2.5f) && nearly(c.min_usage, 3.0f) && nearly(c.pin_frac, 0.5f),
              "env floats override");
        c = nc_adapt_config_from_env(true);
        CHECK(c.requested && !c.enabled, "elastic disables adapt");

        setenv("NC_ADAPT_SWAPS", "9999", 1);
        setenv("NC_ADAPT_DECAY", "1.5", 1);
        setenv("NC_ADAPT_PIN_FRAC", "-1", 1);
        c = nc_adapt_config_from_env(false);
        CHECK(c.swaps == NcAdaptConfig::kMaxSwapsPerRound, "swaps clamped");
        CHECK(nearly(c.decay, 0.7f), "invalid decay falls back");
        CHECK(nearly(c.pin_frac, 0.0f), "negative pin frac clamped to 0");

        unsetenv("NC_EXPERT_ADAPT");
        unsetenv("NC_ADAPT_EVERY");
        unsetenv("NC_ADAPT_SWAPS");
        unsetenv("NC_ADAPT_DECAY");
        unsetenv("NC_ADAPT_MIN_GAIN");
        unsetenv("NC_ADAPT_MIN_USAGE");
        unsetenv("NC_ADAPT_PIN_FRAC");
    }

    // 2) Pin selection: top floor(slots*frac) initial slots ranked by eprof counts.
    {
        const int E = 8;
        std::vector<int> slot_to_expert = {3, 1, 7, 0, 5, 2};  // 6 slots, missing e4,e6
        uint64_t counts[E] = {10, 50, 20, 90, 0, 30, 60, 40};
        std::vector<uint8_t> pinned;
        nc_adapt_compute_pinned_slots(counts, E, slot_to_expert, 6, 0.25f, pinned);
        // floor(6*0.25)=1 -> e3 (count 90) in slot 0
        CHECK(pinned.size() == 6 && pinned[0] == 1 && pinned[1] == 0 && pinned[2] == 0, "pin frac 0.25");
        nc_adapt_compute_pinned_slots(counts, E, slot_to_expert, 6, 0.5f, pinned);
        // floor(6*0.5)=3 -> e3 (slot0,90), e1 (slot1,50), e7 (slot2,40)
        CHECK(pinned[0] == 1 && pinned[1] == 1 && pinned[2] == 1 && pinned[3] == 0 && pinned[4] == 0 && pinned[5] == 0,
              "pin frac 0.5");
        nc_adapt_compute_pinned_slots(nullptr, E, slot_to_expert, 6, 0.25f, pinned);
        CHECK(pinned.size() == 6 && pinned[0] == 0 && pinned[1] == 0, "no profile => no pins");
        nc_adapt_compute_pinned_slots(counts, E, slot_to_expert, 6, 0.0f, pinned);
        CHECK(pinned.size() == 6 && pinned[0] == 0, "frac<=0 => no pins");
        uint64_t zeros[E] = {};
        nc_adapt_compute_pinned_slots(zeros, E, slot_to_expert, 6, 0.5f, pinned);
        CHECK(pinned[0] == 1 && pinned[1] == 1 && pinned[2] == 1, "zero-count ties by slot ascending");
    }

    // 3) Selection: candidate >= min_usage, victim lowest usage (not LRU), pinned and in-use slots protected.
    {
        const int layer = 1, gpu_slot = 0, E = 7, slots = 3;
        // slots: 0->e2 (pinned, usage 1.0), 1->e4 (usage 1.0, LRU old), 2->e1 (usage 5.0, used this chunk)
        std::vector<int> e2s = {-1, 2, -1, -1, 1, -1, -1};
        std::vector<int> s2e = {2, 4, 1};
        std::vector<int> peer = {-1, -1, -1, -1, -1, -1, 6};  // e6 resident on peer: must not be a candidate
        std::vector<float> usage = {10.0f, 5.0f, 1.0f, 3.0f, 1.0f, 1.2f, 100.0f};
        std::vector<uint8_t> blocked = {1, 0, 1};           // slot0 pinned, slot2 used in current chunk
        std::vector<uint8_t> promotable = {1, 1, 1, 1, 1, 1, 1};
        std::vector<uint64_t> last_use = {10, 1, 99};
        std::vector<NcAdaptSwap> swaps;
        nc_adapt_select_layer_swaps(layer, gpu_slot, E, slots, e2s, s2e, &peer, usage, blocked, promotable,
                                    &last_use, 2.0f, 1.5f, swaps);
        CHECK(swaps.size() == 1, "one swappable victim");
        if (!swaps.empty()) {
            CHECK(swaps[0].cand == 0 && nearly(swaps[0].cand_usage, 10.0f), "best candidate e0");
            CHECK(swaps[0].old_expert == 4 && swaps[0].victim_slot == 1, "victim slot1 e4, not pinned/used");
            CHECK(nearly(swaps[0].gain, 9.0f), "gain = cand-victim");
        }
        // Candidate e5 usage 1.2 is below min_usage; e6 peer protected; e3 needs a second victim but slot1 only.
        // Allow empty/unpromotable cases.
        std::vector<uint8_t> none_promo(E, 0);
        swaps.clear();
        nc_adapt_select_layer_swaps(layer, gpu_slot, E, slots, e2s, s2e, &peer, usage, blocked, none_promo,
                                    &last_use, 2.0f, 1.5f, swaps);
        CHECK(swaps.empty(), "no promotable candidates");
        std::vector<uint8_t> all_blocked(slots, 1);
        swaps.clear();
        nc_adapt_select_layer_swaps(layer, gpu_slot, E, slots, e2s, s2e, &peer, usage, all_blocked, promotable,
                                    &last_use, 2.0f, 1.5f, swaps);
        CHECK(swaps.empty(), "all slots blocked");
    }

    // 4) Rank-wise pairing stops when min_gain fails, and equal-usage victim tie-break prefers older last_use.
    {
        const int E = 6, slots = 3;
        std::vector<int> e2s = {-1, -1, -1, 1, 2, 0};  // slots:0->e3,1->e4,2->e5
        std::vector<int> s2e = {3, 4, 5};
        std::vector<float> usage = {10.0f, 2.5f, 3.0f, 1.0f, 1.0f, 2.0f};
        std::vector<uint8_t> blocked(slots, 0);
        std::vector<uint8_t> promotable(E, 1);
        std::vector<uint64_t> last_use = {7, 5, 9};  // slot0 and slot1 both usage 1.0; slot1 older? last_use 5 < 7
        std::vector<NcAdaptSwap> swaps;
        nc_adapt_select_layer_swaps(0, 0, E, slots, e2s, s2e, nullptr, usage, blocked, promotable,
                                    &last_use, 2.0f, 1.5f, swaps);
        // candidates sorted: e0(10), e2(3), e1(2.5)
        // victims sorted: slot1 e4(1.0,last5), slot0 e3(1.0,last7), slot2 e5(2.0)
        // pair0 10>=2.5 yes; pair1 3>=2.5 yes; pair2 2.5 >= 3.5 no -> break, 2 swaps
        CHECK(swaps.size() == 2, "pairing break at min_gain");
        if (swaps.size() == 2) {
            CHECK(swaps[0].cand == 0 && swaps[0].victim_slot == 1, "pair0 cand e0 victim slot1 (oldest tie)");
            CHECK(swaps[1].cand == 2 && swaps[1].victim_slot == 0, "pair1 cand e2 victim slot0");
        }
        // min_gain too high -> no swaps at all.
        swaps.clear();
        nc_adapt_select_layer_swaps(0, 0, E, slots, e2s, s2e, nullptr, usage, blocked, promotable,
                                    &last_use, 2.0f, 10.0f, swaps);
        CHECK(swaps.empty(), "high min_gain rejects all");
    }

    // 5) Global gain ordering and swap-limit.
    {
        std::vector<NcAdaptSwap> v(3);
        v[0].gain = 2.0f; v[0].layer = 0; v[0].cand = 1; v[0].victim_slot = 0;
        v[1].gain = 9.0f; v[1].layer = 2; v[1].cand = 3; v[1].victim_slot = 1;
        v[2].gain = 5.0f; v[2].layer = 1; v[2].cand = 2; v[2].victim_slot = 0;
        nc_adapt_order_swaps(v, 2);
        CHECK(v.size() == 2 && nearly(v[0].gain, 9.0f) && nearly(v[1].gain, 5.0f), "global gain sort + limit");
        std::vector<NcAdaptSwap> v2(3);
        v2[0].gain = 3.0f; v2[0].layer = 1; v2[0].cand = 5; v2[0].victim_slot = 2;
        v2[1].gain = 3.0f; v2[1].layer = 0; v2[1].cand = 1; v2[1].victim_slot = 1;
        v2[2].gain = 3.0f; v2[2].layer = 0; v2[2].cand = 2; v2[2].victim_slot = 0;
        nc_adapt_order_swaps(v2, 10);
        CHECK(v2[0].layer == 0 && v2[0].victim_slot == 0 && v2[1].layer == 0 && v2[1].victim_slot == 1 &&
              v2[2].layer == 1, "deterministic tie-break");
    }

    std::printf("[%s] nc_adapt planner test: %s\n", g_fail == 0 ? "PASS" : "FAIL",
                g_fail == 0 ? "OK" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}

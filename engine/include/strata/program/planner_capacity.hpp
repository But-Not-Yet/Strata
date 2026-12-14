#pragma once
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace strata::program::planner_capacity {
// A missing pair leaves normal launches untouched; a partial or malformed pair
// fails closed. These are the live cache's actual bytes, including slot strides.
inline bool number(const char* p, int64_t& out) {
    if (!p || !*p) return false;
    int64_t n = 0;
    for (; *p; ++p) {
        if (*p < '0' || *p > '9' || n > (std::numeric_limits<int64_t>::max() - (*p - '0')) / 10) return false;
        n = n * 10 + (*p - '0');
    }
    out = n;
    return n > 0;
}
inline bool matches(const char* slots, const char* bytes, int64_t actual_slots, int64_t actual_bytes) {
    if (!slots && !bytes) return true;
    int64_t s = 0, b = 0;
    return number(slots, s) && number(bytes, b) && s == actual_slots && b == actual_bytes;
}
inline bool matches_env(int64_t slots, int64_t bytes, int64_t layers, int64_t experts) {
    const char* s = std::getenv("STRATA_PLANNER_EXPECT_SLOTS");
    const char* b = std::getenv("STRATA_PLANNER_EXPECT_BYTES");
    return matches(s, b, slots, bytes) && ((!s && !b) || (layers == 48 && experts == 512));
}
}

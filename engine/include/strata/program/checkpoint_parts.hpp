#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::program {
// A collected checkpoint may be published only when every part belongs to the
// same prompt prefix and its running-state payload matches its session geometry.
// The caller supplies the geometry check, which may depend on the backend.
template<class Parts, class Tokens, class Validate>
bool checkpoint_parts_match(const Parts& parts, size_t expected, const Tokens& tokens,
                            int64_t pos, Validate validate) {
    if (pos <= 0 || static_cast<uint64_t>(pos) > tokens.size() || parts.size() != expected || expected == 0)
        return false;
    const size_t n = static_cast<size_t>(pos);
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto& part = parts[i];
        if (part.ids.size() != n || !std::equal(part.ids.begin(), part.ids.end(), tokens.begin()) ||
            !validate(i, part)) return false;
    }
    return true;
}
} // namespace strata::program

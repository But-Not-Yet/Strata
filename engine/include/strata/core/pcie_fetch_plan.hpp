#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::core {

// A synchronous callback view. The source and expert arrays belong to the caller and must not be retained.
// This describes submitted writes, not completed or reusable resident blobs.
struct PcieFetchPlan {
    uintptr_t destination = 0;
    size_t slot_bytes = 0;
    size_t stride = 0;
    size_t capacity = 0;
    int64_t layer = -1;
    int64_t expert_count = 0;
    int count = 0;
    const int32_t* experts = nullptr;
    const uint8_t* const* sources = nullptr;

    bool valid() const {
        if (count < 0 || layer < 0 || expert_count <= 0) return false;
        if (count == 0) return true;
        if (!destination || !slot_bytes || stride < slot_bytes || !experts || !sources ||
            static_cast<size_t>(count) > capacity) return false;
        const size_t last = static_cast<size_t>(count - 1);
        const auto max = std::numeric_limits<uintptr_t>::max();
        if (slot_bytes - 1 > max - destination ||
            last > (max - destination - (slot_bytes - 1)) / stride) return false;
        for (int i = 0; i < count; ++i)
            if (!sources[i] || experts[i] < 0 || experts[i] >= expert_count) return false;
        return true;
    }
};

} // namespace strata::core

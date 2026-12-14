#include "strata/core/pcie_fetch_plan.hpp"
#include <cstdlib>
#define CHECK(x) do { if (!(x)) std::abort(); } while (0)
#include <cstdint>
#include <limits>

int main() {
    using strata::core::PcieFetchPlan;
    uint8_t a = 0, b = 0;
    const uint8_t* src[] = {&a, &b};
    int32_t ids[] = {2, 5};
    PcieFetchPlan p{0x1000, 128, 128, 2, 3, 8, 2, ids, src};
    CHECK(p.valid());
    p.stride = 256; CHECK(p.valid()); // non-contiguous ring slots
    p.capacity = 1; CHECK(!p.valid()); p.capacity = 2;
    p.stride = 127; CHECK(!p.valid()); p.stride = 128;
    ids[1] = 8; CHECK(!p.valid()); ids[1] = 5;
    src[1] = nullptr; CHECK(!p.valid()); src[1] = &b;
    p.destination = std::numeric_limits<uintptr_t>::max() - 128; CHECK(!p.valid());
    p.destination = 0x1000; p.count = 0; p.sources = nullptr; p.experts = nullptr; CHECK(p.valid());
    p.layer = -1; CHECK(!p.valid());
}

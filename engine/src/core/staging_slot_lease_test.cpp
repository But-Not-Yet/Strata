#include "strata/core/staging_slot_lease.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <string>

struct Fake {
    std::string calls;
    bool ok = true;
    bool wait_done(void*) { calls += 'W'; return ok; }
    bool record_ready(void*) { calls += 'R'; return ok; }
    bool wait_ready(void*) { calls += 'r'; return ok; }
    bool record_done(void*) { calls += 'D'; return ok; }
    bool drain() { calls += 'X'; return ok; }
};

int main() {
    using namespace strata::core;
    Fake f;
    StagingSlotLease<Fake> slot(f);
    int arena, layout, buffer;
    StagingIdentity key{0, &arena, &layout, &buffer, 2, 3, 4, 0};
    assert(slot.begin_write(nullptr, key));
    assert(!slot.identity());
    assert(slot.publish(nullptr, true));
    auto old = *slot.identity();
    assert(old.generation == 1);
    assert(slot.begin_read(nullptr, old));
    assert(!slot.begin_write(nullptr, key));
    assert(slot.end_read(nullptr));
    assert(slot.begin_write(nullptr, key));
    assert(!slot.identity());
    assert(slot.publish(nullptr, true));
    assert(!slot.begin_read(nullptr, old));
    auto current = *slot.identity();
    assert(current.generation == 2);
    auto wrong = current; wrong.device++;
    assert(!slot.begin_read(nullptr, wrong));
    wrong = current; wrong.arena = nullptr; assert(!slot.begin_read(nullptr, wrong));
    wrong = current; wrong.layout = nullptr; assert(!slot.begin_read(nullptr, wrong));
    wrong = current; wrong.buffer = nullptr; assert(!slot.begin_read(nullptr, wrong));
    wrong = current; wrong.slot++; assert(!slot.begin_read(nullptr, wrong));
    wrong = current; wrong.layer++; assert(!slot.begin_read(nullptr, wrong));
    wrong = current; wrong.expert++; assert(!slot.begin_read(nullptr, wrong));
    assert(slot.begin_read(nullptr, current));
    assert(slot.end_read(nullptr));
    assert(slot.drain());
    assert(!slot.identity());
    assert(f.calls == "RrDWRWrDX");
    Fake bad;
    StagingSlotLease<Fake> failure(bad);
    assert(failure.begin_write(nullptr, key));
    assert(!failure.publish(nullptr, false));
    assert(failure.failed() && !failure.identity());
    assert(!failure.begin_write(nullptr, key));
    assert(!failure.drain());
    assert(bad.calls == "X");
    Fake event_error;
    StagingSlotLease<Fake> failed_event(event_error);
    assert(failed_event.begin_write(nullptr, key));
    event_error.ok = false;
    assert(!failed_event.publish(nullptr, true));
    assert(failed_event.failed() && !failed_event.identity());
    assert(!failed_event.drain());
}

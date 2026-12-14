// A single-owner staging slot. The backend supplies checked event operations; no GPU headers here.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core {

struct StagingIdentity {
    int device;
    const void* arena;
    const void* layout;
    const void* buffer;
    size_t slot;
    int64_t layer;
    int64_t expert;
    uint64_t generation;
};

inline bool operator==(const StagingIdentity& a, const StagingIdentity& b) {
    return a.device == b.device && a.arena == b.arena && a.layout == b.layout &&
           a.buffer == b.buffer && a.slot == b.slot && a.layer == b.layer &&
           a.expert == b.expert && a.generation == b.generation;
}

// Backend: wait_done(stream), record_ready(stream), wait_ready(stream), record_done(stream),
// drain(). Each returns bool, including asynchronous failure reported by drain. The owner
// serializes calls and pairs every begin_read with end_read before reusing the slot.
template <class Backend>
class StagingSlotLease {
public:
    explicit StagingSlotLease(Backend& backend) : backend_(backend) {}

    bool begin_write(void* stream, StagingIdentity identity) {
        if (failed_ || writing_ || reading_) return false;
        valid_ = false; // invalidate before the writer can overwrite old bytes
        if (generation_ == UINT64_MAX) return fail();
        if (done_ && !backend_.wait_done(stream)) return fail();
        identity.generation = ++generation_;
        pending_ = identity;
        writing_ = true;
        return true;
    }

    // Call only after successful DMA submission. A failed submission poisons the lease.
    bool publish(void* stream, bool dma_submitted) {
        if (failed_ || !writing_) return false;
        if (!dma_submitted || !backend_.record_ready(stream)) return fail();
        identity_ = pending_;
        valid_ = true;
        writing_ = false;
        return true;
    }

    bool begin_read(void* stream, const StagingIdentity& identity) {
        if (failed_ || writing_ || reading_ || !valid_ || !(identity_ == identity)) return false;
        // Serialize readers too: re-recording one done event must cover every prior reader.
        if (done_ && !backend_.wait_done(stream)) return fail();
        if (!backend_.wait_ready(stream)) return fail();
        reading_ = true;
        return true;
    }

    bool end_read(void* stream) {
        if (failed_ || !reading_) return false;
        if (!backend_.record_done(stream)) return fail();
        reading_ = false;
        done_ = true;
        return true;
    }

    bool drain() {
        valid_ = false;
        const bool drained = backend_.drain();
        if (writing_ || reading_ || !drained) return fail();
        done_ = false;
        return !failed_;
    }

    const StagingIdentity* identity() const { return valid_ && !failed_ ? &identity_ : nullptr; }
    bool failed() const { return failed_; }

private:
    bool fail() { failed_ = true; valid_ = false; return false; }
    Backend& backend_;
    StagingIdentity identity_{};
    StagingIdentity pending_{};
    uint64_t generation_ = 0;
    bool valid_ = false, writing_ = false, reading_ = false, done_ = false, failed_ = false;
};

} // namespace strata::core

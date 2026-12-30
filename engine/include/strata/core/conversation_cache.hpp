// CPU-only ownership and matching policy for --serve's parked conversations.
// Token equality, image identity, and steering mode are all required for reuse.
#pragma once

#include "strata/core/ckpt_cow.hpp"
#include "strata/core/conversation_buffer.hpp"
#include "strata/core/session_kv_source.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace strata::core {

/// #5697: hands the memory this process freed back to the system where the C library keeps it in its heap (glibc:
/// malloc_trim, every arena; freed pages inside the heap are released, not only its top).  MemAvailable, which the
/// RAM gates read, counts only what was handed back.  False where there is no such call (Windows, macOS, musl: their
/// allocators return large blocks on free).  Costs a walk over the heap's free chunks: call it when RAM is short.
inline bool release_free_heap() {
#if defined(__GLIBC__)
    ::malloc_trim(0);
    return true;
#else
    return false;
#endif
}

/// STRATA_CONV_CACHE_GDSF: opt-in constraint-aware GDSF eviction for parked conversations (default off).
inline bool conv_cache_gdsf_flag(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline bool conv_cache_gdsf_env() noexcept {
    const char* v = std::getenv("STRATA_CONV_CACHE_GDSF");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

// --- spill-to-session-file (the disk tier of the parked-conversation budget) ---
// A spilled entry lives in a session file (format v1, conversation_file.hpp); the cache keeps only a RAM manifest
// record: the key hashes of the entry's live state and of each checkpoint, their token counts, the geometry and the
// path.  A key hash covers exactly one (ids, filtered images) prefix, value-hashed so an int32 stored id and an int64
// prompt token hash the same; a spilled match is therefore as strong as the RAM prefix match up to hash collisions
// (64-bit, non-adversarial — the same trust the session file's own checksums get).  The engine validates every read
// image (geometry, layer range, sizes) before it is used, so a collision or a stale file is a discard, never wrong
// output.
inline uint64_t conversation_spill_hash64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
inline uint64_t conversation_spill_seed() { return 0x243f6a8885a308d3ull; }
inline uint64_t conversation_spill_fold(uint64_t h, uint64_t v) {
    return (h * 0x100000001b3ull) ^ conversation_spill_hash64(v);
}
// The prefix digest of a token list: dig[i] covers the first i tokens (value-hashed, width-independent).
template<class It>
inline void conversation_spill_prefix_digests(It first, It last, std::vector<uint64_t>& dig) {
    dig.clear();
    dig.push_back(conversation_spill_seed());
    for (It it = first; it != last; ++it) dig.push_back(conversation_spill_fold(dig.back(), (uint64_t)(int64_t) *it));
}
// The key of the first `n` tokens (digest form) with the images that open inside the prefix; both the spill side and
// the prompt side build it the same way.  Mirrors conversation_prefix's image rule: images that open inside the
// prefix must match exactly; images that open later do not invalidate.
template<class Img>
inline uint64_t conversation_spill_key_at(const std::vector<uint64_t>& dig, int64_t n, const Img* imgs, size_t n_imgs) {
    uint64_t k = dig[(size_t) n];
    k = conversation_spill_fold(k, (uint64_t) n);
    size_t used = 0;
    for (size_t j = 0; j < n_imgs; ++j)
        if (imgs[j].start < n) {
            k = conversation_spill_fold(k, (uint64_t) imgs[j].start);
            k = conversation_spill_fold(k, imgs[j].hash);
            ++used;
        }
    return conversation_spill_fold(k, 0x6d61726bull + (uint64_t) used);   // "mark" + the filtered-image count
}
template<class Img>
inline uint64_t conversation_spill_key(const std::vector<int32_t>& ids, const std::vector<Img>& imgs) {
    std::vector<uint64_t> dig;
    conversation_spill_prefix_digests(ids.begin(), ids.end(), dig);
    return conversation_spill_key_at(dig, (int64_t) ids.size(), imgs.data(), imgs.size());
}

// --- manifest persistence helpers (the restart-survival patch; shared by both tiers) ------------------
// A tiny sidecar blob: magic, version, an auxiliary word, a record count, the records, and an FNV-1a
// checksum over everything before it.  Hand-rolled little-endian; deliberately versioned and checked so a
// malformed or foreign file is refused before anything is adopted.
inline std::string conversation_manifest_leaf(const std::string& path) {
    const size_t cut = path.find_last_of("/\\");
    return cut == std::string::npos ? path : path.substr(cut + 1);
}
inline uint64_t conversation_manifest_checksum(const uint8_t* p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 0x100000001b3ull; }
    return h;
}
struct ConversationManifestWriter {
    std::vector<uint8_t> bytes;
    void u8(uint8_t v) { bytes.push_back(v); }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) bytes.push_back(uint8_t(v >> (8 * i))); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) bytes.push_back(uint8_t(v >> (8 * i))); }
    void i64(int64_t v) { u64((uint64_t) v); }
    void blob(const void* p, size_t n) {
        const uint8_t* c = static_cast<const uint8_t*>(p);
        bytes.insert(bytes.end(), c, c + n);
    }
};
struct ConversationManifestReader {
    const uint8_t* p = nullptr;
    size_t n = 0, off = 0;
    bool ok = true;
    bool has(size_t k) const { return ok && off + k <= n; }
    uint8_t u8() { if (!has(1)) { ok = false; return 0; } return p[off++]; }
    uint32_t u32() {
        if (!has(4)) { ok = false; return 0; }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= uint32_t(p[off++]) << (8 * i);
        return v;
    }
    uint64_t u64() {
        if (!has(8)) { ok = false; return 0; }
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= uint64_t(p[off++]) << (8 * i);
        return v;
    }
    int64_t i64() { return (int64_t) u64(); }
    const uint8_t* take(size_t k) {
        if (!has(k)) { ok = false; return nullptr; }
        const uint8_t* q = p + off;
        off += k;
        return q;
    }
};

struct ConversationCheckpoint {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    std::vector<uint8_t> gdn, ple, tails, dead, block_pos;
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention
    // STRATA_CKPT_VRAM_SLOTS: the tag of the device copy of `gdn` (0: none).  Set by conversation_checkpoint_save, the
    // only writer of a checkpoint's GDN bytes besides a whole copy (which keeps them equal, so it keeps the tag).
    uint64_t dev_tag = 0;
    // A shared-prefix pin (the request key pin=N): this checkpoint is the read-only prefix many suffix queries branch
    // from, so retention never evicts it (conv_cache.hpp) and a parked conversation holding it stays parked.  A run-time
    // mark only: it is not in the session file, a request that pins the same prefix again sets it.
    bool pinned = false;
    // --prefill-pipe on a layer split: the plan a prompt segment [from, to) is read in - its chunk (0: none), the loan
    // its buffers were laid out for (which experts the prompt reads in place and which it streams: that sets bits
    // too), the pipe value it was planned with, whether it is one chunk and whether the plan changed the buffers'
    // chunks.  A periodic checkpoint taken inside such a segment keeps it, so a read that goes on from there reads the
    // rest in the same chunks with the same loan.  Run-time only, like `pinned` (a layer split saves no session files).
    struct PromptPlan {
        int64_t chunk = 0, from = -1, to = -1, lend = 0;
        double pipe = 0.0;
        bool single = false, chunked = false;
    } plan;
    // Ordinary layer-split checkpoints retain each device's running state.
    // Whole-session parking is currently single-GPU and rejects these parts.
    std::vector<ConversationCheckpoint> stage_parts;
    // STRATA_CKPT_COW=1 (opt-in, default off): immutable shared payload backing for zero-copy multi-slot checkpoints.
    std::shared_ptr<const CheckpointSharedPayload> shared_payload;

    size_t bytes() const {
        size_t n = ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
               gdn.capacity() + ple.capacity() + tails.capacity() + dead.capacity() + block_pos.capacity() +
               (shared_payload ? shared_payload->bytes() : 0) +
               stage_parts.capacity() * sizeof(ConversationCheckpoint);
        for (const auto& part : stage_parts) n += part.bytes();
        return n;
    }
};

/// A failed cache mount falls back instead of ending the engine (a cache is a recomputable intermediate): the deepest
/// checkpoint that is still a prefix of this prompt - its tokens and the pictures below them - and shallower than
/// `failed_at`.  0 when there is none, and the caller then reads the prompt from token 0.  The last prompt token is
/// always the first verify window, so a mount covers at most prompt.size() - 1 tokens (B-F3).  Policy only, no device:
/// the fallback order is checked on the host (conversation_cache_test).
template<class Token>
int64_t conversation_restore_fallback(const std::vector<ConversationCheckpoint>& checkpoints,
                                      const std::vector<Token>& prompt,
                                      const std::vector<ConversationImageKey>& images, int64_t failed_at) {
    const int64_t cap = (int64_t) prompt.size() - 1;
    int64_t best = 0;
    for (const ConversationCheckpoint& c : checkpoints) {
        const int64_t L = (int64_t) c.ids.size();
        if (L < 1 || L >= failed_at || L > cap || L <= best) continue;
        if (!std::equal(c.ids.begin(), c.ids.end(), prompt.begin())) continue;
        size_t j = 0;
        bool ok = true;
        for (const ConversationImageKey& image : images) {
            if (image.start >= L) continue;
            if (j == c.imgs.size() || !(c.imgs[j++] == image)) { ok = false; break; }
        }
        if (ok && j == c.imgs.size()) best = L;
    }
    return best;
}

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    // STRATA_PARK_VRAM_MIB: the tag this layer's parts were recorded under in the park's VRAM slot (0: none).  Set by
    // conversation_kv_save; a restore that finds the slot copies from it instead of from the buffers above.
    uint64_t dev_tag = 0;
    // STRATA_PARK_VRAM_MIB: set while a background copy fills the buffers above from the slot; its deleter waits for
    // that copy and releases the slot.  This layer's own token (not shared): the layers outlive their image when they
    // are retained for the next park (ConversationCache::retain), and go in any order.  Last member: it goes before
    // any buffer.
    std::shared_ptr<void> pending;
    size_t bytes() const {
        return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
    }
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    // With a layer split: the later stages' own retained K/V, one per stage, same extents (empty: none)
    std::vector<ConversationKvReuse> stages;
    // The conversation the image was captured from (the first stage's only): a park reuses it only for the prefix it
    // shares with the conversation then in the main session (a batch slot may have replaced that session's K/V since).
    std::vector<int32_t> ids;
#ifdef STRATA_WITH_LOOP
    // Loop execution mode compatibility key (0 when --loop-adapter is off; prevents cross-mode K/V reuse).
    uint64_t loop_key = 0;
#endif
    size_t bytes() const {
        size_t n = kv.capacity() * sizeof(ConversationKv) + stages.capacity() * sizeof(ConversationKvReuse) +
                   ids.capacity() * sizeof(int32_t);
        for (const auto& layer : kv) n += layer.bytes();
        for (const auto& s : stages) n += s.bytes();
        return n;
    }
};

/// Layer-split parking: each running checkpoint holds the first stage's state and, in `stage_parts`, one part per
/// later stage; a parked conversation keeps them in one image per stage.  `split` MOVES the checkpoints apart (no
/// running state is copied): the complete ones (a part for each of `stages` stages) into `stage0` and `parts[k]`,
/// every part carrying the checkpoint's ids / images / LRU stamp, the others aside; `merge` puts them back in their
/// original order.  merge(split(x)) == x.
struct ConversationCheckpointSplit {
    std::vector<ConversationCheckpoint> stage0;
    std::vector<std::vector<ConversationCheckpoint>> parts;   ///< [stage][checkpoint]
    std::vector<ConversationCheckpoint> rest;                 ///< not split (no complete set of stage parts)
    std::vector<bool> complete;                               ///< per original position: in stage0/parts or in rest
};

inline ConversationCheckpointSplit conversation_checkpoints_split(std::vector<ConversationCheckpoint>&& checks,
                                                                  size_t stages) {
    ConversationCheckpointSplit out;
    out.parts.resize(stages);
    out.complete.reserve(checks.size());
    size_t whole = 0;
    for (const auto& c : checks) {
        const bool complete = c.stage_parts.size() == stages;
        out.complete.push_back(complete);
        whole += complete ? 1 : 0;
    }
    out.stage0.reserve(whole);
    out.rest.reserve(checks.size() - whole);
    for (auto& parts : out.parts) parts.reserve(whole);
    // Allocate and copy identity metadata before moving any running state.
    // If allocation fails, every input checkpoint remains usable by the caller.
    for (const auto& c : checks) {
        if (c.stage_parts.size() != stages) continue;
        for (size_t k = 0; k < stages; ++k) {
            ConversationCheckpoint part;
            part.ids = c.ids; part.imgs = c.imgs; part.used = c.used; part.pinned = c.pinned;
            out.parts[k].push_back(std::move(part));
        }
    }
    size_t w = 0;
    for (auto& c : checks) {
        if (c.stage_parts.size() != stages) { out.rest.push_back(std::move(c)); continue; }
        for (size_t k = 0; k < stages; ++k) {
            auto& dst = out.parts[k][w];
            auto& src = c.stage_parts[k];
            dst.gdn = std::move(src.gdn); dst.dev_tag = src.dev_tag; dst.ple = std::move(src.ple);
            dst.tails = std::move(src.tails); dst.dead = std::move(src.dead);
            dst.block_pos = std::move(src.block_pos);
            dst.shared_payload = std::move(src.shared_payload);
        }
        c.stage_parts.clear();
        out.stage0.push_back(std::move(c));
        ++w;
    }
    checks.clear();
    return out;
}

/// false (and `out` empty) when the parts do not line up: a stage with another number of checkpoints, or a part
/// whose ids differ from its checkpoint's.
inline bool conversation_checkpoints_merge(ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out) {
    out.clear();
    for (const auto& p : split.parts)
        if (p.size() != split.stage0.size()) return false;
    size_t whole = 0, other = 0;
    for (bool c : split.complete) (c ? whole : other) += 1;
    if (!split.complete.empty() && (whole != split.stage0.size() || other != split.rest.size())) return false;
    if (split.complete.empty()) split.complete.assign(split.stage0.size(), true);   // a restored image: all whole
    for (size_t j = 0; j < split.stage0.size(); ++j)
        for (const auto& p : split.parts)
            if (p[j].ids != split.stage0[j].ids) return false;
    size_t w = 0, r = 0;
    for (bool c : split.complete) {
        if (!c) { out.push_back(std::move(split.rest[r++])); continue; }
        ConversationCheckpoint cp = std::move(split.stage0[w]);
        for (auto& p : split.parts) cp.stage_parts.push_back(std::move(p[w]));
        ++w;
        out.push_back(std::move(cp));
    }
    return true;
}

/// #2518: the checkpoints a slot carries for `live` - every one whose tokens are a strict prefix of it, in the
/// order given.  The retained checkpoints are a chain (each a prefix of the next), and a request that branches
/// inside the conversation resumes from the point it shares, which is usually NOT the longest checkpoint: the
/// deepest one diverges before it.  Keeping only the longest left the slot with nothing such a request could
/// start from.  An image prompt is not matched again by tokens alone, so it carries none.
inline std::vector<ConversationCheckpoint> conversation_checkpoints_prefixing(
        const std::vector<ConversationCheckpoint>& checks, const std::vector<int32_t>& live, bool image) {
    std::vector<ConversationCheckpoint> out;
    if (image) return out;
    for (const ConversationCheckpoint& c : checks)
        if (c.ids.size() < live.size() && std::equal(c.ids.begin(), c.ids.end(), live.begin()))
            out.push_back(c);
    return out;
}

struct SavedConversation {
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from ([0, n_layers) on one GPU); restore requires the same.
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // main layers followed by the draft layer
    bool cvec = true;
#ifdef STRATA_WITH_LOOP
    uint64_t loop_key = 0; // looped adapter execution mode key (0 = stock, 1 = T=1 bypass, >=2 = looped config hash)
#endif
    // STRATA_CONV_CACHE_GDSF metadata (only read/updated when GDSF is enabled; placed before pending/live_pending).
    uint64_t gdsf_touched = 0;
    uint32_t gdsf_hits = 0;
    // with a layer split, the later stages' own images, one per stage, in stage order
    std::vector<SavedConversation> stage_images;
    // STRATA_PARK_ASYNC: set while a background copy fills this image's K/V; its deleter waits for that copy, and as
    // one of the last members it runs before any buffer is freed (whichever copy of the image goes last)
    std::shared_ptr<void> pending;
    // STRATA_CKPT_ASYNC: the same for the background copy that fills `live.gdn` (the park's running state)
    std::shared_ptr<void> live_pending;

    /// Holds a pinned shared prefix (see ConversationCheckpoint::pinned): the parked-conversation budget keeps it.
    bool pinned() const {
        for (const auto& c : checkpoints) if (c.pinned) return true;
        return false;
    }

    size_t bytes() const {
        size_t n = live.bytes() + checkpoints.capacity() * sizeof(ConversationCheckpoint) +
                   kv.capacity() * sizeof(ConversationKv);
        for (const auto& s : stage_images) n += s.bytes();
        for (const auto& c : checkpoints) n += c.bytes();
        for (const auto& k : kv) n += k.bytes();
        return n;
    }
};

/// `c` holds the state `ids` (with `images`) describes, or a continuation of it: its tokens start with `ids` and
/// its pictures below ids.size() are exactly `images`.  What an idle batch slot holds is then parked already (or
/// a longer continuation is), so the slot need not park it again before an admission overwrites it.
template<class Token>
bool conversation_covers(const ConversationCheckpoint& c, const std::vector<Token>& ids,
                         const std::vector<ConversationImageKey>& images) {
    const size_t n = ids.size();
    if (n == 0 || c.ids.size() < n) return false;
    for (size_t i = 0; i < n; ++i)
        if ((int64_t) c.ids[i] != (int64_t) ids[i]) return false;
    size_t j = 0;
    for (const auto& image : c.imgs) {
        if (image.start >= (int64_t) n) continue;
        if (j == images.size() || !(images[j++] == image)) return false;
    }
    return j == images.size();
}

template<class Token>
int64_t conversation_prefix(const ConversationCheckpoint& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !std::equal(c.ids.begin(), c.ids.end(), prompt.begin())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
}

inline constexpr int conversation_cache_swap_default_block_mib = 0;
inline bool parse_conversation_cache_swap_block_mib(std::string_view text, int& mib) {
    if (text.empty()) return false;
    for (const char c : text) if (c < '0' || c > '9') return false;
    int64_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value < 0 || value > 256) return false;
    mib = (int) value;
    return true;
}

// The parser bounds this value; zero leaves the original switch/retain path alone.
inline constexpr size_t conversation_cache_swap_block_bytes(int mib) {
    return (size_t) mib << 20;
}

inline uint64_t conversation_loop_key(const SavedConversation& image) {
#ifdef STRATA_WITH_LOOP
    return image.loop_key;
#else
    (void) image;
    return 0;
#endif
}

struct ConversationMatch {
    size_t index = 0;
    int64_t tokens = 0;
    bool live = false;
    uint64_t serial = 0;
    uint64_t id = 0;       // disk manifest identity; stable when other records leave
    bool spilled = false;
};

/// The conversation `e` snapshots was continued by the request whose tokens are `ids` (checkpoint chain `checks`), but not by
/// appending: a client (an agent harness) re-renders the reply the engine generated, so `e`'s live tokens agree with `ids` up to
/// a point L and differ after it, and `e`'s checkpoints deeper than L (taken in that rewritten tail) can never be a prefix of a
/// request that follows `ids`.  Then `e` adds nothing the outgoing chain does not hold when
///  - the rewritten tail is a minority of `e` (at most a quarter of its live tokens: a conversation that only shares a system
///    prompt with `e` differs after that prompt and is kept), and
///  - the deepest checkpoint of `e` that `ids` extends exists and the chain holds it (or `ids` is it): every resume `e` could
///    give a request that follows `ids` is then given by the chain, as for a deepest checkpoint held (#342).
/// Same pictures below that checkpoint; a pinned shared prefix is kept.  `e` is a SavedConversation or a spill Entry.
template<class E>
bool conversation_rewritten_tail_held(const E& e, const std::vector<int32_t>& ids,
                                      const std::vector<ConversationImageKey>& images,
                                      const std::vector<ConversationCheckpoint>& checks) {
    const size_t n = e.live.ids.size();
    if (n == 0) return false;
    for (const auto& c : e.checkpoints) if (c.pinned) return false;
    const size_t lim = std::min(n, ids.size());
    size_t l = 0;
    while (l < lim && e.live.ids[l] == ids[l]) ++l;
    if (n - l > n / 4) return false;
    const ConversationCheckpoint* p = nullptr;
    for (const auto& c : e.checkpoints) {
        if (c.ids.empty() || c.ids.size() > l || (p && c.ids.size() <= p->ids.size())) continue;
        if (!std::equal(c.ids.begin(), c.ids.end(), ids.begin())) continue;
        size_t within = 0;
        for (const auto& m : images) if (m.start < (int64_t) c.ids.size()) ++within;
        if (within != c.imgs.size()) continue;
        bool ok = true;
        for (const auto& k : c.imgs) {
            bool found = false;
            for (const auto& m : images) if (m == k) { found = true; break; }
            if (!found) { ok = false; break; }
        }
        if (ok) p = &c;
    }
    if (!p) return false;
    if (p->ids.size() == ids.size() && p->imgs == images) return true;
    for (const auto& k : checks) if (k.ids == p->ids && k.imgs == p->imgs) return true;
    return false;
}

class ConversationRamCache {
public:
    using Match = ConversationMatch;

    ConversationRamCache(size_t budget, size_t slots, int64_t min_tokens = 0)
        : budget_(budget), slots_(slots), min_tokens_(min_tokens), gdsf_(conv_cache_gdsf_env()) {
        if (enabled() && gdsf_) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "strata serve: conversation cache: STRATA_CONV_CACHE_GDSF=1 active "
                             "(constraint-aware GDSF eviction)\n");
            }
        }
    }
    void set_gdsf(bool on) { gdsf_ = on; }
    bool gdsf_enabled() const { return gdsf_; }
    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    /// `--conversation-cache-min-tokens`: whether a conversation of this length is worth one of `slots`.  Every
    /// parked conversation costs a whole slot whatever its length, so a client that interleaves short side requests
    /// with one long conversation spends the cache on the side requests and evicts the long one (oldest first) -
    /// exactly the reuse it wanted.  0 parks every conversation, whatever its size.
    bool wants(int64_t tokens) const { return min_tokens_ <= 0 || tokens >= min_tokens_; }
    size_t bytes() const { return bytes_ + reuse_.bytes(); }
    /// STRATA_PARK_SEGPOOL_MIB: the segment pool whose idle (resident, unused) bytes count against this cache's budget
    /// beside the images: make_room() gives them back BEFORE the budget could push an image out, so the pool never causes
    /// an eviction, a refused park or a failed RAM check that the cache would not have had without it.  Not owned; the
    /// pool outlives the cache.  bytes() stays the images' (what the logs and every caller have always meant).
    void set_pool(SegmentPoolBudget* pool) { pool_ = pool; }
    /// The SSD tier (P2 of the cache admission design): a conversation the budget or the RAM gate evicts is handed to `sink`
    /// instead of being destroyed (its RAM is freed when the sink returns).  Not for the copies drop_superseded() drops (the
    /// outgoing chain holds them) or for clear() (#879: after non-finite logits nothing is kept).  Empty: as before.
    void set_evict_sink(std::function<void(SavedConversation&&)> sink) { sink_ = std::move(sink); }
    size_t pool_idle_bytes() const { return pool_ != nullptr ? pool_->idle_bytes() : 0; }
    /// What the cache holds in RAM: its images, the retained K/V and the pool's idle bytes
    size_t resident_bytes() const { return bytes() + pool_idle_bytes(); }
    size_t size() const { return entries_.size(); }
    size_t evictions() const { return evictions_; }
    // the longest parked conversation, in tokens (--kv-grow keeps the K/V that long while it could be restored)
    int64_t longest_tokens() const {
        int64_t n = 0;
        for (const auto& e : entries_) n = std::max<int64_t>(n, (int64_t) e.live.ids.size());
        return n;
    }

    // Retain only the restored K/V buffers, not duplicate running checkpoints.
    // This optimization never evicts a parked conversation to make itself fit.
    // `stage_kv`: with a layer split, the later stages' restored K/V (one per stage), retained with the first's.
    // `ids`: the conversation the K/V belongs to (take_reuse_for refuses it for any other; none: never reused).
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
#ifdef STRATA_WITH_LOOP
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, std::vector<int32_t> ids = {},
                uint64_t loop_key = 0) {
#else
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, std::vector<int32_t> ids = {}) {
#endif
        reuse_ = {};
#ifdef STRATA_WITH_LOOP
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}, std::move(ids), loop_key};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}, {}, loop_key});
#else
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}, std::move(ids)};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}, {}});
#endif
        if (enabled() && candidate.bytes() <= budget_ - bytes_) reuse_ = std::move(candidate);
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        for (auto& s : reuse_.stages) s.unchanged_tokens = std::min(s.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) reuse_ = {};
    }
    ConversationKvReuse take_reuse() { return std::exchange(reuse_, {}); }
    // The retained K/V for parking `live`: limited to the prefix `live` shares with the conversation it was captured
    // from, and nothing when they share none.  Without this a park after a batch slot gave its conversation back to the
    // main session wrote the RESTORED conversation's K/V into the new one's image (#1503, a cross-conversation leak).
    template<class Token>
#ifdef STRATA_WITH_LOOP
    ConversationKvReuse take_reuse_for(const std::vector<Token>& live, uint64_t loop_key = 0) {
#else
    ConversationKvReuse take_reuse_for(const std::vector<Token>& live) {
#endif
        ConversationKvReuse r = std::exchange(reuse_, {});
#ifdef STRATA_WITH_LOOP
        if (r.loop_key != loop_key) return {};
#endif
        const int64_t n = std::min<int64_t>((int64_t) r.ids.size(), (int64_t) live.size());
        int64_t same = 0;
        while (same < n && (int64_t) r.ids[(size_t) same] == (int64_t) live[(size_t) same]) ++same;
        r.unchanged_tokens = std::min(r.unchanged_tokens, same);
        for (auto& st : r.stages) st.unchanged_tokens = std::min(st.unchanged_tokens, same);
        if (r.unchanged_tokens <= 0) return {};
        return r;
    }
    size_t retained_bytes() const { return reuse_.bytes(); }
    int64_t retained_tokens() const { return reuse_.kv.empty() ? 0 : reuse_.unchanged_tokens; }
    // take_reuse_for can use a positive prefix exactly when the first tokens match.
    template<class Token>
#ifdef STRATA_WITH_LOOP
    bool has_reuse_for(const std::vector<Token>& live, uint64_t loop_key = 0) const {
        return retained_tokens() > 0 && reuse_.loop_key == loop_key && !reuse_.ids.empty() && !live.empty() &&
#else
    bool has_reuse_for(const std::vector<Token>& live) const {
        return retained_tokens() > 0 && !reuse_.ids.empty() && !live.empty() &&
#endif
               (int64_t) reuse_.ids.front() == (int64_t) live.front();
    }
    bool can_fit(size_t incoming, size_t held = 0) const {
        return enabled() && held <= budget_ && incoming <= budget_ - held &&
               entries_.size() < slots_ && bytes() <= budget_ - held - incoming;
    }

    template<class Token>
#ifdef STRATA_WITH_LOOP
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
               uint64_t loop_key = 0) const {
#else
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
#endif
        Match best;
        // Ties prefer the most recently parked branch. The caller prefers its
        // already-active state when that offers the same prefix length.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {i, n, live, serials_[i]};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return best;
    }

    /// A parked conversation holds this state already (its live tokens or one of its checkpoints start with `ids`,
    /// same pictures, same steering): see conversation_covers.  Read-only; no LRU effect.
    template<class Token>
#ifdef STRATA_WITH_LOOP
    bool holds(const std::vector<Token>& ids, const std::vector<ConversationImageKey>& images, bool cvec,
               uint64_t loop_key = 0) const {
#else
    bool holds(const std::vector<Token>& ids, const std::vector<ConversationImageKey>& images, bool cvec) const {
#endif
        for (const auto& e : entries_) {
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            if (conversation_covers(e.live, ids, images)) return true;
            for (const auto& c : e.checkpoints)
                if (conversation_covers(c, ids, images)) return true;
        }
        return false;
    }

    SavedConversation take(size_t index) {
        SavedConversation out = std::move(entries_.at(index));
        bytes_ -= out.bytes();
        erase(index);
        if (gdsf_) record_taken(out);
        return out;
    }

    // A checkpoint inside a parked conversation that a NEW conversation starts with - a sibling subagent sharing the
    // system prompt and tool list, a compacted history - is borrowed: restored from the entry, which stays parked.
    // take() would move the whole conversation into the session and the new request would overwrite everything after
    // that checkpoint, so the other conversation's next turn would read its history again.  A match on the entry's
    // live state or on its deepest checkpoint is the same conversation going on (the deepest one: its client
    // re-rendered the last reply), whose tail is stale: that is still taken.  So is a match that reaches a pinned
    // shared prefix (pin=N): a borrow copies the checkpoints up to the match, and taking it instead keeps one
    // conversation holding the pin, as pin=N expects.
    bool borrows(const Match& m) const {
        if (m.tokens <= 0 || m.live || m.index >= entries_.size() || serials_[m.index] != m.serial) return false;
        size_t deepest = 0;
        for (const auto& c : entries_[m.index].checkpoints) {
            if (c.pinned && (int64_t) c.ids.size() <= m.tokens) return false;
            deepest = std::max(deepest, c.ids.size());
        }
        return (size_t) m.tokens < deepest;
    }
    // The entry with this identity: its index (SIZE_MAX: gone), or the entry itself (nullptr: gone; the pointer is
    // valid until the cache changes).
    /// the serial of the i-th parked conversation (0 past the end), to walk the cache without taking anything
    uint64_t serial_at(size_t i) const { return i < serials_.size() ? serials_[i] : 0; }
    size_t index_of(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (serials_[i] == serial) return i;
        return SIZE_MAX;
    }
    const SavedConversation* find(uint64_t serial) const {
        const size_t i = index_of(serial);
        return i == SIZE_MAX ? nullptr : &entries_[i];
    }
    // While a borrowed entry (the donor) is being restored, parking the outgoing conversation must not evict or drop
    // it: guard() it.  When the outgoing image fits only without it, make_room refuses before evicting anything and
    // guard_blocked() says so: the caller then takes the entry as before, so the conversation that was active a
    // moment ago keeps its place.
    void guard(uint64_t serial) { guarded_ = serial; last_guarded_ = serial; guard_blocked_ = false; }
    void unguard() { guarded_ = 0; }
    bool guard_blocked() const { return guard_blocked_; }
    size_t borrowed() const { return borrowed_; }
    void count_borrow(uint64_t serial = 0) {
        ++borrowed_;
        if (gdsf_) {
            const uint64_t target = serial != 0 ? serial : last_guarded_;
            if (target != 0) {
                const size_t i = index_of(target);
                if (i != SIZE_MAX) {
                    entries_[i].gdsf_touched = ++tick_;
                    if (entries_[i].gdsf_hits < 8u) ++entries_[i].gdsf_hits;
                }
            }
            last_guarded_ = 0;
        }
    }

    // Reserve before allocating a snapshot. held is an incoming image removed
    // with take() but still alive during the exchange; count it against RAM too.
    bool make_room(size_t incoming, size_t held = 0) {
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
        auto stays = [&](size_t i) { return sticky(i); };
        if (guarded_ != 0 && index_of(guarded_) != SIZE_MAX) {
            // with everything else gone, would it fit beside the entries that stay (the guarded donor and any pinned
            // shared prefix)?  If not, evict nothing
            size_t kept = 0, kept_bytes = 0;
            for (size_t i = 0; i < entries_.size(); ++i)
                if (stays(i)) { ++kept; kept_bytes += entries_[i].bytes(); }
            if (kept >= slots_ || kept_bytes > budget_ - held - incoming) { guard_blocked_ = true; return false; }
        }
        {
            // #5697: decide before anything goes.  With every entry that may go gone, would the image fit beside the
            // ones that stay (a pinned shared prefix)?  If not, the park is refused with the cache as it was: before,
            // the loop below evicted every other conversation (and the retained K/V) and then refused anyway.
            size_t kept = 0, kept_bytes = 0;
            for (size_t i = 0; i < entries_.size(); ++i)
                if (stays(i)) { ++kept; kept_bytes += entries_[i].bytes(); }
            if (kept >= slots_ || kept_bytes > budget_ - held - incoming) return false;
        }
        // the pool's idle bytes go first (never an image for them); the decisions below read the images only, so they are
        // the ones the cache makes with no pool
        trim_pool(held + incoming);
        if (bytes() > budget_ - held - incoming) reuse_ = {};
        while (!entries_.empty() && (entries_.size() >= slots_ || bytes_ > budget_ - held - incoming)) {
            // the oldest entry that does not hold a pinned shared prefix leaves, then the oldest pinned one but the
            // newest (#2255); with only the newest pinned one and the guarded donor left the new image does not fit
            if (!drop_oldest(entries_.size() < slots_)) return false;
        }
        trim_pool(held + incoming);   // (an evicted image that lived in the pool left its bytes idle)
        return true;
    }

    // The parked conversation that has gone unused the longest, for the callers that free RAM one entry at a time
    // and read MemAvailable after each (the physical-RAM admission gate in generate.cpp, session_save_reclaim).
    // #5697: a ConversationBuffer's segments are plain allocations of up to 16 MiB; once glibc's dynamic mmap
    // threshold has risen (the first freed segment raises it), they come from the heap, and free() hands back only
    // the heap's top - an entry below a newer one stayed resident and the gate read no change.  So the freed memory
    // is handed back here (release_free_heap).  make_room() drops entries without it: its room is for the image
    // that is allocated right after, which reuses that memory.
    // False when none can go (empty, or only the newest entry that holds a pinned shared prefix and the guarded donor are left).
    bool evict_oldest() {
        if (!drop_oldest(true)) return false;
        release_free_heap();
        return true;
    }
    /// The bytes the next evict_oldest() frees (0: nothing can go) - for the RAM gate's progress check (evict_for_ram)
    size_t oldest_evictable_bytes() const {
        const size_t i = pick_victim(true);
        return i == SIZE_MAX ? 0 : entries_[i].bytes();
    }
    /// #2253 (PR by alanthinker, from Arthur031221's #1394): what evict_oldest() could give back in all - every parked entry
    /// that may go (the same rule as oldest_evictable_bytes: no pinned shared prefix, not the guarded donor).  The RAM gate
    /// evicts nothing when even all of it would leave the park short.
    size_t evictable_bytes() const {
        size_t n = 0;
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!sticky(i)) n += entries_[i].bytes();
        return n;
    }

    // #879: every parked conversation (pinned ones too) and the retained K/V go - after non-finite logits any of them
    // may carry the poison.  Returns how many were parked.
    size_t clear() {
        const size_t n = entries_.size();
        entries_.clear();
        serials_.clear();
        bytes_ = 0;
        reuse_ = {};
        last_guarded_ = 0;
        tick_ = 0;
        taken_head_ = 0;
        taken_ring_ = {};
        return n;
    }

    // The slot count, so a caller that evicts in a loop has a bound it did not invent.
    size_t slots() const { return slots_; }

    // #342: drop the parked entries an outgoing conversation (its live tokens and checkpoint chain) supersedes:
    // the same conversation a turn back, whose DEEPEST checkpoint the outgoing chain still holds, so all it adds
    // is the tail the client rewrote (the reply as it was generated, before the next request re-rendered it) and
    // checkpoints older than that one.  A subagent's successive turns parked one such copy each, and make_room's
    // oldest-first eviction then pushed the parent conversation out after `slots` turns.  An entry without
    // checkpoints, or whose deepest checkpoint the outgoing chain does not hold (another conversation that only
    // shares the system prompt's root with it), is kept.  Returns how many were dropped.
    // An entry whose LIVE tokens are a prefix of (or equal to) `ids` (same pictures, same steering, no pinned shared
    // prefix) is superseded as well: the conversation only appends, so the longer snapshot serves every resume the older
    // one could.  Without this the older snapshots of a long agent conversation (whose deepest checkpoint the new chain
    // does not hold) were evicted oldest-first and spilled to the SSD tier, one whole snapshot per turn, for nothing.
    // `dropped_tokens`, when given, receives the token count of each dropped entry.
    bool live_extended_by(const SavedConversation& e, const std::vector<int32_t>& ids,
                          const std::vector<ConversationImageKey>& images) const {
        const size_t n = e.live.ids.size();
        if (n == 0 || n > ids.size() || e.pinned() || !std::equal(e.live.ids.begin(), e.live.ids.end(), ids.begin())) return false;
        size_t within = 0;
        for (const auto& m : images) if (m.start < (int64_t) n) ++within;
        if (within != e.live.imgs.size()) return false;
        for (const auto& k : e.live.imgs) {
            bool found = false;
            for (const auto& m : images) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        return true;
    }
    /// STRATA_SUPERSEDE_DEBUG: one line per parked entry saying how it relates to the outgoing conversation (`ids`, `checkpoints`):
    /// live tokens, the common prefix with `ids`, its checkpoint sizes, whether each rule would drop it.  Changes nothing.
    std::string debug_supersede(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
        std::string out;
        char b[160];
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            size_t l = 0;
            while (l < e.live.ids.size() && l < ids.size() && e.live.ids[l] == ids[l]) ++l;
            std::snprintf(b, sizeof b, "  entry %zu: live %zu, common prefix %zu, cvec %d, prefix-ext %d, tail-held %d, checkpoints [", i,
                          e.live.ids.size(), l, (int) (e.cvec == cvec), (int) live_extended_by(e, ids, images),
                          (int) conversation_rewritten_tail_held(e, ids, images, checkpoints));
            out += b;
            for (const auto& c : e.checkpoints) { std::snprintf(b, sizeof b, "%zu ", c.ids.size()); out += b; }
            out += "]; chain [";
            for (const auto& c : checkpoints) { std::snprintf(b, sizeof b, "%zu ", c.ids.size()); out += b; }
            out += "]\n";
        }
        return out;
    }
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
#ifdef STRATA_WITH_LOOP
                           std::vector<size_t>* dropped_tokens = nullptr, uint64_t loop_key = 0) {
#else
                           std::vector<size_t>* dropped_tokens = nullptr) {
#endif
        bool had_sup = false;
        uint32_t sup_hits = 0;
        const size_t dropped = drop_superseded_impl(ids, images, checkpoints, cvec, dropped_tokens,
                                                    gdsf_ ? &had_sup : nullptr, gdsf_ ? &sup_hits : nullptr
#ifdef STRATA_WITH_LOOP
                                                    , loop_key
#endif
                                                    );
        if (gdsf_ && had_sup && !ids.empty()) {
            TakenHint hint;
            hint.valid = true;
            hint.cvec = cvec;
#ifdef STRATA_WITH_LOOP
            hint.loop_key = loop_key;
#endif
            hint.live_len = ids.size();
            hint.live_hash = token_prefix_hash(ids, hint.live_len, images);
            hint.hits = sup_hits;
            taken_ring_[taken_head_] = hint;
            taken_head_ = (taken_head_ + 1u) % taken_ring_.size();
        }
        return dropped;
    }
    // A batch slot's chain holds one checkpoint (the one its admission copied in), while the main session's parked copy of the same
    // conversation keeps the whole chain - the root checkpoint at the end of an agent's system prompt and tools among them, the one its
    // next conversations borrow (borrows()).  Parking the slot (#2526) would drop that copy as superseded (#342: the slot's chain holds its
    // deepest checkpoint) and the root with it: every sibling then reads the shared prefix again (#4420, 0.2.6 -> 0.2.7: 323 ms -> 4130 ms
    // for a 5 K-token prefix).  True when drop_superseded(ids, images, checkpoints, cvec) would drop an entry that has a checkpoint the
    // given chain does not hold.  Nothing is changed.
    bool supersedes_richer(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
#ifdef STRATA_WITH_LOOP
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                           uint64_t loop_key = 0) const {
#else
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
#endif
        auto held = [&](const ConversationCheckpoint& c) {
            if (c.ids == ids && c.imgs == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids == c.ids && k.imgs == c.imgs) return true;
            return false;
        };
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key || (guarded_ != 0 && serials_[i] == guarded_) ||
#else
            if (e.cvec != cvec || (guarded_ != 0 && serials_[i] == guarded_) ||
#endif
                !((deepest && !deepest->ids.empty() && held(*deepest)) ||
                  conversation_rewritten_tail_held(e, ids, images, checkpoints)))
                continue;
            for (const auto& c : e.checkpoints)
                if (!held(c)) return true;
        }
        return false;
    }
    size_t superseded() const { return superseded_; }
    /// --conversation-cache-park-gain N: the longest parked entry this conversation's outgoing state supersedes, in
    /// tokens, 0 when it has none.  It is the entry drop_superseded() would remove, so the caller can tell whether a
    /// park now would only rewrite what a turn from now drops: the prefix such an entry holds is this conversation's
    /// prefix, and the conversation only appends, so the copy stays usable for the reuse it was made for.
    size_t parked_prefix_tokens(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
#ifdef STRATA_WITH_LOOP
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                uint64_t loop_key = 0) const {
#else
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
#endif
        size_t longest = 0;
        for (const auto& e : entries_) {
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            bool holds = deepest && !deepest->ids.empty() && deepest->ids == ids && deepest->imgs == images;
            for (const auto& k : checkpoints)
                if (deepest && !deepest->ids.empty() && !holds && k.ids == deepest->ids && k.imgs == deepest->imgs) holds = true;
            if (holds) longest = std::max(longest, deepest->ids.size());
            else if (live_extended_by(e, ids, images)) longest = std::max(longest, e.live.ids.size());   // (no checkpoint chain to report)
        }
        return longest;
    }

    bool put(SavedConversation&& image, size_t held = 0) {
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;   // make_room's refusal, first
        bool had_sup = false;
        uint32_t sup_hits = 0;
#ifdef STRATA_WITH_LOOP
        drop_superseded_impl(image.live.ids, image.live.imgs, image.checkpoints, image.cvec, nullptr,
                             &had_sup, &sup_hits, image.loop_key);
#else
        drop_superseded_impl(image.live.ids, image.live.imgs, image.checkpoints, image.cvec, nullptr,
                             &had_sup, &sup_hits);
#endif
        if (!make_room(n, held)) return false;
        // Published as one transaction (upstream PR #5530, aktalascloud d2fb1b9e4c), as put_exchanged below: the serial goes
        // first and is undone when the image's push throws; the image moves last (a deque's push_back has no effect when its
        // allocation throws, so the caller keeps its image); next_serial_ advances only when both are in.  Before, a bad_alloc
        // in serials_.push_back after entries_.push_back left entries_ and serials_ out of step (find / index_of / guard then
        // read the wrong entry) with the image already moved.  Same state as before on success.
        serials_.push_back(next_serial_);
        try { entries_.push_back(std::move(image)); }
        catch (...) { serials_.pop_back(); throw; }
        ++next_serial_;
        bytes_ += n;
        if (gdsf_) stamp_gdsf(entries_.back(), had_sup, sup_hits);
        return true;
    }

    // Exchange publication must finish every fallible step before removing old entries.
    bool put_exchanged(SavedConversation&& image, size_t held = 0) {
        const size_t n = image.bytes();
        if (!can_fit(n, held)) return false;
        static_assert(std::is_nothrow_move_constructible_v<SavedConversation> &&
                      std::is_nothrow_move_assignable_v<SavedConversation>);
        serials_.push_back(next_serial_);
        try { entries_.push_back(std::move(image)); }
        catch (...) { serials_.pop_back(); throw; }
        // Keep the payload outside the deque: erasing an old entry can move its
        // remaining elements. An entry without checkpoints cannot supersede itself.
        SavedConversation staged = std::move(entries_.back());
        entries_.back().checkpoints.clear();
        try { trim_pool(held + n); }
        catch (...) {
            entries_.pop_back(); serials_.pop_back();
            image = std::move(staged);
            throw;
        }
        bool had_sup = false;
        uint32_t sup_hits = 0;
#ifdef STRATA_WITH_LOOP
        drop_superseded_impl(staged.live.ids, staged.live.imgs, staged.checkpoints, staged.cvec, nullptr,
                             &had_sup, &sup_hits, staged.loop_key);
#else
        drop_superseded_impl(staged.live.ids, staged.live.imgs, staged.checkpoints, staged.cvec, nullptr,
                             &had_sup, &sup_hits);
#endif
        if (gdsf_) stamp_gdsf(staged, had_sup, sup_hits);
        entries_.back() = std::move(staged);
        ++next_serial_;
        bytes_ += n;
        return true;
    }

private:
    struct TakenHint {
        bool valid = false;
        bool cvec = true;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
        size_t live_len = 0;
        uint64_t live_hash = 0;
        size_t deep_len = 0;
        uint64_t deep_hash = 0;
        uint32_t hits = 0;
    };

    // O(1)-bounded prefix fingerprint (<= 128 token probes regardless of prompt length) covering head,
    // strided interior, and exact tail of [0..len), so continuations match while siblings sharing a shorter
    // system prompt diverge at the tail.
    static uint64_t token_prefix_hash(const std::vector<int32_t>& ids, size_t len,
                                      const std::vector<ConversationImageKey>& imgs) noexcept {
        uint64_t h = UINT64_C(14695981039346656037) ^ static_cast<uint64_t>(len);
        auto mix = [&](uint64_t v) noexcept { h ^= v; h *= UINT64_C(1099511628211); };
        const size_t head = len < size_t{32} ? len : size_t{32};
        for (size_t i = 0; i < head; ++i) mix(static_cast<uint64_t>(static_cast<uint32_t>(ids[i])));
        const size_t tail_start = len > size_t{64} ? (len - size_t{64}) : head;
        if (tail_start > head) {
            const size_t span = tail_start - head;
            const size_t step = span > size_t{32} ? (span / size_t{32}) : size_t{1};
            for (size_t i = head, probes = 0; i < tail_start && probes < size_t{32}; i += step, ++probes)
                mix(static_cast<uint64_t>(static_cast<uint32_t>(ids[i])));
        }
        for (size_t i = tail_start; i < len; ++i) mix(static_cast<uint64_t>(static_cast<uint32_t>(ids[i])));
        size_t img_probes = 0;
        for (const auto& im : imgs) {
            if (im.start >= static_cast<int64_t>(len)) continue;
            mix(static_cast<uint64_t>(im.start) ^ im.hash);
            if (++img_probes >= size_t{16}) break;
        }
        return h;
    }

    void record_taken(const SavedConversation& out) noexcept {
        if (out.live.ids.empty()) return;
        TakenHint hint;
        hint.valid = true;
        hint.cvec = out.cvec;
#ifdef STRATA_WITH_LOOP
        hint.loop_key = out.loop_key;
#endif
        hint.live_len = out.live.ids.size();
        hint.live_hash = token_prefix_hash(out.live.ids, hint.live_len, out.live.imgs);
        // Only record a deepest checkpoint when the chain has >= 2 checkpoints so a single shared root
        // checkpoint cannot falsely grant reuse credit to an unrelated sibling conversation.
        if (out.checkpoints.size() >= 2) {
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : out.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            if (deepest && !deepest->ids.empty()) {
                hint.deep_len = deepest->ids.size();
                hint.deep_hash = token_prefix_hash(deepest->ids, hint.deep_len, deepest->imgs);
            }
        }
        hint.hits = out.gdsf_hits;
        taken_ring_[taken_head_] = hint;
        taken_head_ = (taken_head_ + 1u) % taken_ring_.size();
    }

    void stamp_gdsf(SavedConversation& entry, bool had_sup, uint32_t sup_hits) noexcept {
        bool reused = had_sup;
        uint32_t base_hits = sup_hits;
        if (!entry.live.ids.empty()) {
            for (auto& h : taken_ring_) {
                if (!h.valid || h.cvec != entry.cvec) continue;
#ifdef STRATA_WITH_LOOP
                if (h.loop_key != entry.loop_key) continue;
#endif
                bool match = (entry.live.ids.size() >= h.live_len &&
                              token_prefix_hash(entry.live.ids, h.live_len, entry.live.imgs) == h.live_hash);
                if (!match && h.deep_len > 0 && entry.live.ids.size() >= h.deep_len) {
                    match = (token_prefix_hash(entry.live.ids, h.deep_len, entry.live.imgs) == h.deep_hash);
                }
                if (match) {
                    reused = true;
                    if (h.hits > base_hits) base_hits = h.hits;
                    h.valid = false;
                }
            }
        }
        entry.gdsf_hits = reused ? (base_hits < 8u ? base_hits + 1u : 8u) : 0u;
        entry.gdsf_touched = ++tick_;
    }

    double gdsf_score(size_t idx, bool by_bytes) const noexcept {
        const auto& e = entries_[idx];
        const size_t live_len = e.live.ids.size();
        size_t covered = 0;
        if (live_len > 0) {
            const int32_t first_tok = e.live.ids.front();
            for (size_t j = 0; j < entries_.size(); ++j) {
                if (j == idx) continue;
                const auto& o = entries_[j];
#ifdef STRATA_WITH_LOOP
                if (o.cvec != e.cvec || o.loop_key != e.loop_key) continue;
#else
                if (o.cvec != e.cvec) continue;
#endif
                auto cover_with = [&](const ConversationCheckpoint& c) {
                    if (c.ids.empty() || c.ids.size() <= covered || c.ids.front() != first_tok) return;
                    if (conversation_covers(c, e.live.ids, e.live.imgs)) {
                        covered = live_len;
                        return;
                    }
                    const int64_t p = conversation_prefix(c, e.live.ids, e.live.imgs);
                    if (p > 0 && static_cast<size_t>(p) > covered) covered = static_cast<size_t>(p);
                };
                cover_with(o.live);
                if (covered >= live_len) break;
                for (const auto& c : o.checkpoints) {
                    cover_with(c);
                    if (covered >= live_len) break;
                }
                if (covered >= live_len) break;
            }
        }
        const size_t uniq = live_len > covered ? (live_len - covered) : 0;
        const double prefill_ms = uniq > 0 ? (95.0 + 0.0585 * static_cast<double>(uniq)) : 1.0;
        const uint32_t hits = e.gdsf_hits < 8u ? e.gdsf_hits : 8u;
        const double reuse_mult = 1.0 + 0.5 * static_cast<double>(hits);
        const double gamma = hits >= 1u ? 0.90 : 0.60;
        const uint64_t age = tick_ >= e.gdsf_touched ? (tick_ - e.gdsf_touched) : 0;
        const uint64_t age_cap = hits >= 1u ? uint64_t{512} : uint64_t{256};
        const uint64_t clamped_age = age < age_cap ? age : age_cap;
        double score = prefill_ms * reuse_mult * std::pow(gamma, static_cast<double>(clamped_age));
        if (by_bytes) {
            const size_t b = e.bytes();
            const double mib = static_cast<double>(b > size_t{1024} ? b : size_t{1024}) / 1048576.0;
            score /= mib;
        }
        return score;
    }

    size_t pick_victim(bool by_bytes) const noexcept {
        size_t best_idx = SIZE_MAX;
        double best_score = 0.0;
        uint64_t best_touched = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].pinned() || sticky(i)) continue;
            if (!gdsf_) return i;
            const double score = gdsf_score(i, by_bytes);
            if (best_idx == SIZE_MAX || score < best_score ||
                (score == best_score && entries_[i].gdsf_touched < best_touched)) {
                best_idx = i;
                best_score = score;
                best_touched = entries_[i].gdsf_touched;
            }
        }
        if (best_idx != SIZE_MAX) return best_idx;
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!sticky(i)) return i;
        return SIZE_MAX;
    }

    size_t drop_superseded_impl(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                std::vector<size_t>* dropped_tokens, bool* had_dropped, uint32_t* max_hits
#ifdef STRATA_WITH_LOOP
                                , uint64_t loop_key = 0) {
#else
                                ) {
#endif
        auto held = [&](const ConversationCheckpoint& c) {
            if (c.ids == ids && c.imgs == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids == c.ids && k.imgs == c.imgs) return true;
            return false;
        };
        size_t dropped = 0;
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = entries_[i];
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
#ifdef STRATA_WITH_LOOP
            if (e.cvec == cvec && e.loop_key == loop_key && !(guarded_ != 0 && serials_[i] == guarded_) &&
#else
            if (e.cvec == cvec && !(guarded_ != 0 && serials_[i] == guarded_) &&
#endif
                ((deepest && !deepest->ids.empty() && held(*deepest)) || live_extended_by(e, ids, images) ||
                 conversation_rewritten_tail_held(e, ids, images, checkpoints))) {
                if (dropped_tokens) dropped_tokens->push_back(e.live.ids.size());
                if (had_dropped) *had_dropped = true;
                if (max_hits && e.gdsf_hits > *max_hits) *max_hits = e.gdsf_hits;
                bytes_ -= e.bytes();
                erase(i);
                ++dropped;
                continue;
            }
            ++i;
        }
        superseded_ += dropped;
        return dropped;
    }

    // gives the pool's idle bytes back as far as images + idle + `incoming` would pass the budget (images alone never
    // need more than the loop in make_room leaves them)
    void trim_pool(size_t incoming_and_held) {
        if (pool_ == nullptr) return;
        const size_t total = bytes() + pool_->idle_bytes();
        if (incoming_and_held > budget_ || total > budget_ - incoming_and_held) pool_->shrink(total - (budget_ - std::min(budget_, incoming_and_held)));
    }
    // evict_oldest() without handing the memory back (make_room's loop)
    bool drop_oldest(bool by_bytes = false) {
        // the oldest (or lowest GDSF-score when STRATA_CONV_CACHE_GDSF=1) entry that holds no pinned shared prefix
        // and is not the guarded (borrowed) donor; else the oldest pinned entry that is neither the newest pinned
        // one nor the donor (#2255)
        const size_t i = pick_victim(by_bytes);
        if (i == SIZE_MAX) return false;
        bytes_ -= entries_[i].bytes();
        SavedConversation victim = sink_ ? std::move(entries_[i]) : SavedConversation{};
        erase(i);
        ++evictions_;
        if (sink_) sink_(std::move(victim));   // (its RAM is freed when the sink is done with it)
        return true;
    }
    // #2255: the newest parked conversation that holds a pinned shared prefix stays, so the prefix stays findable.
    // Older holders may go after every unpinned conversation: a client that pins its prompt on every request (an
    // agent, a voice assistant) otherwise fills every slot with pinned conversations and nothing is parked again.
    size_t newest_pinned() const noexcept {
        for (size_t i = entries_.size(); i-- > 0;)
            if (entries_[i].pinned()) return i;
        return SIZE_MAX;
    }
    bool sticky(size_t i) const noexcept {
        return (entries_[i].pinned() && i == newest_pinned()) || (guarded_ != 0 && serials_[i] == guarded_);
    }
    void erase(size_t index) {
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        serials_.erase(serials_.begin() + (std::ptrdiff_t) index);
    }
    size_t budget_ = 0, slots_ = 0, bytes_ = 0, evictions_ = 0, superseded_ = 0, borrowed_ = 0;
    int64_t min_tokens_ = 0;   // --conversation-cache-min-tokens: 0 parks every conversation, whatever its size
    std::deque<SavedConversation> entries_; // least recently active first
    std::deque<uint64_t> serials_;          // entries_[i]'s identity, never reused
    uint64_t next_serial_ = 1, guarded_ = 0, last_guarded_ = 0;
    bool guard_blocked_ = false;
    bool gdsf_ = false;                     // STRATA_CONV_CACHE_GDSF=1 (opt-in constraint-aware GDSF eviction)
    uint64_t tick_ = 0;
    size_t taken_head_ = 0;
    std::array<TakenHint, 16> taken_ring_{};
    ConversationKvReuse reuse_;
    SegmentPoolBudget* pool_ = nullptr;   // STRATA_PARK_SEGPOOL_MIB (not owned)
    std::function<void(SavedConversation&&)> sink_;   // P2: where an evicted conversation goes (set_evict_sink)
};

// Disk-authoritative conversation cache (park-on-displacement): a parked conversation lives only in a session
// file (format v1); the cache keeps a RAM manifest of key hashes and nothing else.  A conversation is parked
// exactly when it is displaced (the engine parks the outgoing live state BEFORE the incoming one is read - two
// live K/V states must never be held at once), restored when it comes back, and untouched (zero cache IO) while
// it stays active.  A park write that fails is fail-open: the state is dropped, the same loss the pre-disk cache
// had, and no request ever waits on the disk.  A restore read is triaged: the RAM admission's refusal keeps the
// file and its record (refused is not corrupt); corruption or a foreign identity deletes both; a read that
// succeeds is re-verified token-exactly against the prompt before it becomes the active state (a 64-bit key-hash
// collision would otherwise silently poison the K/V).
class ConversationDiskCache {
public:
    using Match = ConversationMatch;

    // The engine's wiring of the disk (generate.cpp fills it).  `write` serializes one entry (session file
    // format v1) and owns its temporary file; `read` refuses a foreign identity or a corrupt file (fail-closed)
    // and reports whether a false return was the RAM admission's refusal (the file is intact: B-F2); `remove`
    // deletes the file behind a manifest record.
    struct SpillHooks {
        std::string dir;
        std::function<bool(const SavedConversation&, const std::string& path, std::string& error)> write;
        // Streaming write: the meta carries everything but the K/V; `sources` supplies the layers in order and
        // the file is written through the same aligned block.  No full host K/V copy exists.
        std::function<bool(const SavedConversation&, const std::vector<SessionKvSource>&, const std::string& path,
                           size_t& written, std::string& error)> write_streamed;
        std::function<bool(const std::string& path, SavedConversation& out, std::string& error, bool& admission_refused)> read;
        std::function<bool(const std::string& path)> remove;
        // Reconcile the spill directory against the manifest: remove every spill file not named in `keep`,
        // return how many were removed, and report the total bytes of the files that remain.  Run at park
        // time (the only regular writer), so a file a restore or a supersede ever leaked cannot accumulate.
        std::function<size_t(const std::vector<std::string>& keep, size_t& dir_bytes)> reap;
    };

    // The manifest record of one parked entry: the key hashes (live state first, then the checkpoints), the live
    // state's token count, the geometry it was captured with, and the file.
    struct Spilled {
        uint64_t id = 0;                                   // unique, never reused; restore addresses records by it
        uint64_t refs = 0;                    // live sessions holding this snapshot: never evicted while > 0
                                              // (RAM-only: like the segment tier's, pins do not survive a restart,
                                              //  so the v1 manifest format carries no refs field)
        std::vector<std::pair<uint64_t, int64_t>> marks;   // (key hash, token count)
        int64_t tokens = 0;                                // the live state's tokens at park time
        std::array<int64_t, 18> geometry{};
        bool cvec = true;
        uint64_t loop_key = 0;
        size_t bytes = 0;                                  // the file's payload, for the accounting
        std::string path;
    };

    // `reuse_budget`: the optional cap on the transient K/V retained between a restore and the next park (the
    // --conversation-cache-mib flag's one remaining use); 0 retains nothing.
    // `spill_dir_budget`: the spill directory's byte cap (R4-capacity, mirroring the segment tier's criterion-11
    // eviction); 0 = unbounded (tests and the pre-budget default).  Eviction runs at park time and, when the free
    // space is short, before a park's admission — evict-then-admit, never skip-park.
    // `min_tokens`: the --conversation-cache-min-tokens floor; 0 parks every conversation, whatever its size.
    explicit ConversationDiskCache(bool enabled, size_t reuse_budget = 0, size_t spill_dir_budget = 0,
                               int64_t min_tokens = 0)
        : enabled_(enabled), reuse_budget_(reuse_budget), spill_dir_budget_(spill_dir_budget),
          min_tokens_(min_tokens) {}
    bool enabled() const { return enabled_; }
    size_t bytes() const { return reuse_.bytes(); }
    /// `--conversation-cache-min-tokens`: whether a conversation of this length is worth parking.  A parked
    /// conversation costs a file in the spill directory whatever its length, so a client that interleaves short
    /// side requests with one long conversation spends the cache on the side requests and evicts the long one
    /// (oldest park first) - exactly the reuse it wanted.  0 parks every conversation, whatever its size.
    bool wants(int64_t tokens) const { return min_tokens_ <= 0 || tokens >= min_tokens_; }
    // the longest parked conversation, in tokens (--kv-grow keeps the K/V that long while it could be restored;
    // the parked states live on disk, their host RAM is gone, the cells are not)
    int64_t longest_tokens() const {
        int64_t n = 0;
        for (const auto& s : spilled_) n = std::max<int64_t>(n, s.tokens);
        return n;
    }
    void set_spill_hooks(SpillHooks hooks) {
        hooks_ = std::move(hooks);
        spill_ready_ = !hooks_.dir.empty() && ((bool) hooks_.write || (bool) hooks_.write_streamed) && (bool) hooks_.read;
    }
    bool spill_ready() const { return spill_ready_; }

    // --- counters (the acceptance criteria read these) ---
    size_t parks() const { return parks_; }
    size_t failed_parks() const { return failed_parks_; }
    size_t spilled_entries() const { return spilled_.size(); }
    void set_spill_clock(std::function<double()> now) { spill_clock_ = std::move(now); }
    size_t spilled_bytes() const { return spilled_bytes_; }
    size_t spilled_restores() const { return spilled_restores_; }
    size_t refused_restores() const { return refused_restores_; }
    size_t superseded() const { return superseded_; }
    double park_ms() const { return park_ms_; }
    // the spill directory's total bytes as of the last park's reconciliation (acceptance 9's observable), and
    // the largest manifest-recorded snapshot
    size_t dir_bytes() const { return dir_bytes_; }
    size_t max_snapshot_bytes() const {
        size_t n = 0;
        for (const auto& s : spilled_) n = std::max(n, s.bytes);
        return n;
    }
    // --- the spill tier's directory-byte budget (R4-capacity: mirror the segment tier's criterion 11) ---
    // Candidate = records with refs==0; order = manifest order (spilled_ is oldest-park first, and adoption
    // preserves the manifest's order, so this is oldest-first); evict until the record-byte accounting
    // (spilled_bytes_, the same currency the segment tier's dir_bytes_ keeps) is within the budget.
    // `incoming` is a park's own bytes: evict_for_admission makes room for the file ABOUT to be written,
    // so a park under a tight directory evicts first and then admits — never skips the park.
    size_t evictions() const { return evictions_; }
    size_t ref(uint64_t id) {   // an active session pins its record; RAM-only like the segment tier's pins
        for (auto& s : spilled_)
            if (s.id == id) { ++s.refs; return (size_t) s.refs; }
        return 0;
    }
    void unref(uint64_t id) {
        for (auto& s : spilled_)
            if (s.id == id && s.refs > 0) { --s.refs; return; }
    }
    size_t evict_for_admission(size_t incoming) {
        if (spill_dir_budget_ == 0) return 0;
        size_t evicted = 0;
        while (spilled_bytes_ + incoming > spill_dir_budget_) {
            size_t victim = spilled_.size();
            for (size_t i = 0; i < spilled_.size(); ++i)
                if (spilled_[i].refs == 0) { victim = i; break; }   // oldest first (deque order)
            if (victim == spilled_.size()) break;   // everything left is pinned: the budget yields
            drop_spilled(victim);
            ++evicted;
            ++evictions_;
        }
        return evicted;
    }
    size_t evict_to_budget() { return evict_for_admission(0); }
    // #879 (upstream, adapted to the disk tier): every parked record goes - after non-finite logits any of
    // them may carry the poison - and the retained K/V with them.  Each record's file is deleted with it; the
    // next park's reap reconciles the directory whatever the deletion misses.  Returns how many were parked.
    size_t clear() {
        const size_t n = spilled_.size();
        while (!spilled_.empty()) drop_spilled(0);
        reuse_ = {};
        return n;
    }
    const std::string& last_error() const { return last_error_; }

    // The manifest match: the longest recorded prefix that the prompt's digests reproduce.  Pure arithmetic over
    // the manifest - no file is read, nothing is written (an active conversation touches nothing here).
    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
               uint64_t loop_key = 0) const {
        Match best;
        if (!spill_ready_ || spilled_.empty()) return best;   // no manifest, no digest work (the active turn's cost)
        std::vector<uint64_t> dig;
        conversation_spill_prefix_digests(prompt.begin(), prompt.end(), dig);
        for (size_t i = spilled_.size(); i-- > 0;) {
            const auto& s = spilled_[i];
            if (s.cvec != cvec || s.loop_key != loop_key) continue;
            for (const auto& [key, n] : s.marks) {
                if (n <= 0 || n >= (int64_t) prompt.size() || n <= best.tokens) continue;
                if (conversation_spill_key_at(dig, n, images.data(), images.size()) == key)
                    best = {SIZE_MAX, n, false, 0, s.id, true};
            }
        }
        return best;
    }

    // Park a displaced conversation: serialize it into the spill directory, add the manifest record, and free its
    // RAM (the image is consumed either way).  False is fail-open: the write failed, the state is dropped (the
    // same loss the pre-disk cache had); no record exists and no half-written file is left behind.
    bool park(SavedConversation&& image) {
        last_error_.clear();
        if (!enabled_ || !spill_ready_) {
            last_error_ = "the conversation cache is disabled";
            return false;
        }
        if (!wants((int64_t) image.live.ids.size())) {   // --conversation-cache-min-tokens: below the floor,
            last_error_ = "below the min-tokens floor";  // the park is skipped: nothing written, nothing evicted
            return false;
        }
        if (!image.stage_images.empty()) {   // A-F1: format v1 does not carry a layer split's stage images
            last_error_ = "a layer split's stage images do not park";
            ++failed_parks_;   // the refusal drops the state, the same loss as a failed write
            return false;
        }
        Spilled m;
        m.id = ++spill_seq_;
        m.tokens = (int64_t) image.live.ids.size();
        m.geometry = image.geometry;
        m.cvec = image.cvec;
        m.loop_key = conversation_loop_key(image);
        m.bytes = image.bytes();
        if (!image.live.ids.empty())
            m.marks.push_back({conversation_spill_key(image.live.ids, image.live.imgs), m.tokens});
        for (const auto& c : image.checkpoints)
            if (!c.ids.empty())
                m.marks.push_back({conversation_spill_key(c.ids, c.imgs), (int64_t) c.ids.size()});
        m.path = hooks_.dir + "/spill-" + std::to_string(m.id) + ".bin";
        // Evict-then-admit (requirement 5): before the write, the budget makes room for these bytes (oldest
        // refs==0 first, pinned records never), so a full directory does not skip the park and the free-space
        // admission below stays the last resort (fail-open on a genuinely full disk).
        evict_for_admission(m.bytes);
        const double t0 = now();
        std::string error;
        if (!hooks_.write || !hooks_.write(image, m.path, error)) {
            ++failed_parks_;
            last_error_ = error.empty() ? "the park write failed" : error;
            if (hooks_.remove) hooks_.remove(m.path);   // never a half-written file at the record's path
            return false;
        }
        park_ms_ += (now() - t0) * 1000.0;
        ++parks_;
        spilled_bytes_ += m.bytes;
        spilled_.push_back(std::move(m));
        // Reconcile the directory against the manifest: a file a restore or a supersede ever left behind
        // cannot accumulate (the acceptance bound is on the directory, not on the manifest).
        if (hooks_.reap) {
            std::vector<std::string> keep;
            keep.reserve(spilled_.size());
            for (const auto& s : spilled_) keep.push_back(s.path);
            size_t bytes = 0;
            hooks_.reap(keep, bytes);
            dir_bytes_ = bytes;
        }
        return true;
    }

    // Park the same displaced conversation without a host K/V image: `meta` carries the running state and the
    // checkpoints, `sources` supplies every K/V layer straight from where it lives.  The file is written through
    // the aligned block (O_DIRECT where the filesystem takes it), so the host peak is the meta plus one block,
    // not the whole snapshot.  Fail-open exactly like `park`; the manifest record and the budget use the file's
    // actual byte count.
    bool park_streamed(SavedConversation&& meta, std::vector<SessionKvSource>&& sources, size_t image_bytes) {
        last_error_.clear();
        if (!enabled_ || !spill_ready_) {
            last_error_ = "the conversation cache is disabled";
            return false;
        }
        if (!wants((int64_t) meta.live.ids.size())) {
            last_error_ = "below the min-tokens floor";
            return false;
        }
        if (!meta.stage_images.empty()) {
            last_error_ = "a layer split's stage images do not park";
            ++failed_parks_;
            return false;
        }
        Spilled m;
        m.id = ++spill_seq_;
        m.tokens = (int64_t) meta.live.ids.size();
        m.geometry = meta.geometry;
        m.cvec = meta.cvec;
        m.loop_key = conversation_loop_key(meta);
        m.bytes = image_bytes;
        if (!meta.live.ids.empty())
            m.marks.push_back({conversation_spill_key(meta.live.ids, meta.live.imgs), m.tokens});
        for (const auto& c : meta.checkpoints)
            if (!c.ids.empty())
                m.marks.push_back({conversation_spill_key(c.ids, c.imgs), (int64_t) c.ids.size()});
        m.path = hooks_.dir + "/spill-" + std::to_string(m.id) + ".bin";
        evict_for_admission(m.bytes);
        const double t0 = now();
        std::string error;
        size_t written = 0;
        if (!hooks_.write_streamed || !hooks_.write_streamed(meta, sources, m.path, written, error)) {
            ++failed_parks_;
            last_error_ = error.empty() ? "the park write failed" : error;
            if (hooks_.remove) hooks_.remove(m.path);
            return false;
        }
        park_ms_ += (now() - t0) * 1000.0;
        ++parks_;
        if (written) m.bytes = written;
        spilled_bytes_ += m.bytes;
        spilled_.push_back(std::move(m));
        if (hooks_.reap) {
            std::vector<std::string> keep;
            keep.reserve(spilled_.size());
            for (const auto& s : spilled_) keep.push_back(s.path);
            size_t bytes = 0;
            hooks_.reap(keep, bytes);
            dir_bytes_ = bytes;
        }
        return true;
    }

    // Restore the record with the unique id `id` (an id survives the manifest shifting under drops, which a
    // capturable index cannot): read its file back, re-verify the state against this prompt token-exactly
    // (B-F3: the key hash matched, the tokens must too), and hand the image to the caller.  The prompt may be
    // a strict prefix of the parked state (a rewind): the shared prefix - min(the prompt's usable length, the
    // state's) tokens - is what is verified and what `*mount_tokens` reports (the deepest checkpoint at or
    // below the prompt boundary, or the whole live state when it fits); the caller mounts the state there.
    // Triage on failure: an admission refusal keeps the file and the record (WARNING only - refused is not
    // corrupt, B-F2); a verification miss or a corrupt/foreign-identity read deletes both, so a poisoned
    // entry cannot match again; a rewind with no mountable checkpoint keeps both too (the file is intact).
    template<class Token>
    bool restore_spilled_exact(uint64_t id, int64_t tokens, const std::vector<Token>& prompt,
                               const std::vector<ConversationImageKey>& images, SavedConversation& out,
                               int64_t* mount_tokens = nullptr, uint64_t loop_key = 0) {
        out = {};
        if (mount_tokens) *mount_tokens = 0;
        size_t index = spilled_.size();
        for (size_t i = 0; i < spilled_.size(); ++i)
            if (spilled_[i].id == id) { index = i; break; }
        if (index == spilled_.size()) {
            last_error_ = "the manifest record is gone (dropped while this conversation was being parked)";
            return false;
        }
        if (spilled_[index].loop_key != loop_key) {
            last_error_ = "the parked conversation uses a different Loop execution mode";
            return false;
        }
        bool refused = false;
        std::string error;
        const bool ok = hooks_.read && hooks_.read(spilled_[index].path, out, error, refused);
        if (!ok) {
            last_error_ = error.empty() ? "the session file does not read back (corrupt or a foreign identity)"
                                        : error;
            if (refused) {   // B-F2: the RAM admission turned the read down; the file and its record stay
                ++refused_restores_;
                return false;
            }
            drop_spilled(index);
            return false;
        }
        if (conversation_loop_key(out) != spilled_[index].loop_key || out.cvec != spilled_[index].cvec) {
            last_error_ = "the session file's execution mode differs from its manifest";
            drop_spilled(index);
            out = {};
            return false;
        }
        // B-F3: the verified prefix.  The last prompt token starts the next verify window, so a prefix may
        // cover at most prompt.size() - 1 tokens of any state.
        const int64_t cap = (int64_t) prompt.size() - 1;
        auto prefix_ok = [&](const ConversationCheckpoint& c, int64_t limit, int64_t& m) {
            m = std::min<int64_t>((int64_t) c.ids.size(), limit);
            if (m <= 0 || !std::equal(c.ids.begin(), c.ids.begin() + m, prompt.begin())) return false;
            size_t j = 0;
            for (const auto& image : images) {
                if (image.start >= m) continue;
                if (j == c.imgs.size() || !(c.imgs[j++] == image)) return false;
            }
            return j == c.imgs.size();
        };
        int64_t verified = 0;   // the longest token-verified prefix (B-F3's gate)
        int64_t mount = 0;      // the longest verified prefix a mountable state carries
        auto check = [&](const ConversationCheckpoint& c, bool mountable) {
            int64_t m = 0;
            if (!prefix_ok(c, cap, m)) return;
            if (m > verified) verified = m;
            // a state is mountable only whole (its saved running state is): a live state longer than the
            // prompt verifies its shared prefix but cannot mount; a checkpoint at or below the boundary can
            if (mountable && m == (int64_t) c.ids.size() && m > mount) mount = m;
        };
        check(out.live, true);
        for (const auto& c : out.checkpoints) check(c, true);
        (void) tokens;   // the verified prefix stands on its own token equality, on whichever state carries it
        if (verified <= 0) {
            last_error_ = "the restored state does not match the prompt token-exactly (verification miss: "
                          "a key-hash collision or a stale manifest index)";
            drop_spilled(index);
            return false;
        }
        if (mount <= 0) {   // intact file, nothing to mount: keep the file and the record (B-F2)
            last_error_ = "the parked conversation is longer than this prompt and holds no checkpoint at or "
                          "before its boundary";
            return false;
        }
        if (mount_tokens) *mount_tokens = mount;
        ++spilled_restores_;
        if (hooks_.remove) hooks_.remove(spilled_[index].path);   // the file was consumed: it must not leak on the disk
        spilled_bytes_ -= spilled_[index].bytes;
        spilled_.erase(spilled_.begin() + (std::ptrdiff_t) index);
        return true;
    }

    // #342: drop the parked records the outgoing conversation (its live tokens and checkpoint chain) supersedes:
    // the same conversation a turn back, whose checkpoints the outgoing chain still holds - any mark (the live
    // state's or a checkpoint's) that the outgoing chain reproduces at that depth makes the record stale, so all it adds
    // is the tail the client rewrote (the reply as it was generated, before the next request re-rendered it) and
    // checkpoints older than that one.  A record with no matching mark, or with no marks at all (another
    // conversation that only shares the system prompt's root with it), is kept.  Returns
    // how many were dropped.
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                           std::vector<size_t>* dropped_tokens = nullptr, uint64_t loop_key = 0) {
        size_t dropped = 0;
        if (!spilled_.empty()) {
            std::vector<uint64_t> dig;
            conversation_spill_prefix_digests(ids.begin(), ids.end(), dig);
            auto chain_key = [&](int64_t n, const ConversationImageKey* imgs, size_t n_imgs) {
                if (n <= 0 || n > (int64_t) ids.size()) return uint64_t(0);
                return conversation_spill_key_at(dig, n, imgs, n_imgs);
            };
            for (size_t i = spilled_.size(); i-- > 0;) {
                const auto& s = spilled_[i];
                if (s.cvec != cvec || s.loop_key != loop_key) continue;
                bool stale = false;
                // ANY mark the outgoing chain reproduces at that depth makes the record stale: a thinking
                // conversation re-renders the tail every turn, so the deepest mark sits in the rewritten
                // region and never compares equal - a shallower mark (before the fork) still hits.  Two
                // different conversations cannot share a key on a non-empty prefix, so this cannot drop a
                // record that only shares the system root.
                for (const auto& [key, n] : s.marks) {
                    if (n <= 0) continue;
                    if (chain_key(n, images.data(), images.size()) == key) { stale = true; break; }
                    for (const auto& k : checkpoints)
                        if ((int64_t) k.ids.size() == n &&
                            conversation_spill_key(k.ids, k.imgs) == key) { stale = true; break; }
                    if (stale) break;
                }
                if (stale) {
                    if (dropped_tokens) dropped_tokens->push_back((size_t) s.tokens);
                    drop_spilled(i);
                    ++dropped;
                }
            }
        }
        superseded_ += dropped;
        return dropped;
    }

    // Retain only the restored K/V buffers, not duplicate running checkpoints, for the next park's capture.
    // This retention is transient (it dies with the next park or take_reuse) and capped by `reuse_budget`.
    // `stage_kv`: with a layer split, the later stages' restored K/V (one per stage), retained with the first's.
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
#ifdef STRATA_WITH_LOOP
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, std::vector<int32_t> ids = {},
                uint64_t loop_key = 0) {
#else
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, std::vector<int32_t> ids = {}) {
#endif
        reuse_ = {};
#ifdef STRATA_WITH_LOOP
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}, std::move(ids), loop_key};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}, {}, loop_key});
#else
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}, std::move(ids)};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}, {}});
#endif
        if (enabled() && reuse_budget_ != 0 && candidate.bytes() <= reuse_budget_) reuse_ = std::move(candidate);
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        for (auto& s : reuse_.stages) s.unchanged_tokens = std::min(s.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) reuse_ = {};
    }
    ConversationKvReuse take_reuse() { return std::exchange(reuse_, {}); }
    // The retained K/V for parking `live`: limited to the prefix `live` shares with the conversation it was captured
    // from, and nothing when they share none.  Without this a park after a batch slot gave its conversation back to the
    // main session wrote the RESTORED conversation's K/V into the new one's image (#1503, a cross-conversation leak).
    template<class Token>
#ifdef STRATA_WITH_LOOP
    ConversationKvReuse take_reuse_for(const std::vector<Token>& live, uint64_t loop_key = 0) {
#else
    ConversationKvReuse take_reuse_for(const std::vector<Token>& live) {
#endif
        ConversationKvReuse r = std::exchange(reuse_, {});
#ifdef STRATA_WITH_LOOP
        if (r.loop_key != loop_key) return {};
#endif
        const int64_t n = std::min<int64_t>((int64_t) r.ids.size(), (int64_t) live.size());
        int64_t same = 0;
        while (same < n && (int64_t) r.ids[(size_t) same] == (int64_t) live[(size_t) same]) ++same;
        r.unchanged_tokens = std::min(r.unchanged_tokens, same);
        for (auto& st : r.stages) st.unchanged_tokens = std::min(st.unchanged_tokens, same);
        if (r.unchanged_tokens <= 0) return {};
        return r;
    }
    size_t retained_bytes() const { return reuse_.bytes(); }
    int64_t retained_tokens() const { return reuse_.kv.empty() ? 0 : reuse_.unchanged_tokens; }
    // take_reuse_for can use a positive prefix exactly when the first tokens match.
    template<class Token>
#ifdef STRATA_WITH_LOOP
    bool has_reuse_for(const std::vector<Token>& live, uint64_t loop_key = 0) const {
        return retained_tokens() > 0 && reuse_.loop_key == loop_key && !reuse_.ids.empty() && !live.empty() &&
#else
    bool has_reuse_for(const std::vector<Token>& live) const {
        return retained_tokens() > 0 && !reuse_.ids.empty() && !live.empty() &&
#endif
               (int64_t) reuse_.ids.front() == (int64_t) live.front();
    }
    // ---- manifest persistence: survive a restart (the restart-survival patch) ------------------------
    // Phase one cleared the spill directory at startup and the RAM manifest died with the process; now the
    // manifest is dumped beside the parked files (the engine writes the blob) and adopted at the next start,
    // so a returning prompt can restore a conversation the previous run parked.  Fail-open throughout: a
    // missing, unreadable or malformed dump is "no manifest" (the caller clears the directory as before),
    // and a record whose file is not in `present` (file names) is dropped at adoption.
    std::vector<uint8_t> dump_manifest() const {
        ConversationManifestWriter w;
        static const char kMagic[8] = {'S', 'T', 'C', 'M', 'A', 'N', 'P', '1'};
        w.blob(kMagic, 8);
        const bool has_loop = std::any_of(spilled_.begin(), spilled_.end(), [](const Spilled& s) { return s.loop_key != 0; });
        w.u32(has_loop ? 2 : 1);
        w.u32(0);   // reserved
        w.u64(spill_seq_);
        w.u64(spilled_.size());
        for (const auto& s : spilled_) {
            w.u64(s.id);
            w.i64(s.tokens);
            w.u8(s.cvec ? 1 : 0);
            for (int k = 0; k < 7; ++k) w.u8(0);   // pad to 8
            if (has_loop) w.u64(s.loop_key);
            w.u64(s.bytes);
            for (int64_t g : s.geometry) w.i64(g);
            w.u64(s.marks.size());
            for (const auto& [key, n] : s.marks) {
                w.u64(key);
                w.i64(n);
            }
            const std::string leaf = conversation_manifest_leaf(s.path);
            w.u64(leaf.size());
            w.blob(leaf.data(), leaf.size());
        }
        w.u64(conversation_manifest_checksum(w.bytes.data(), w.bytes.size()));
        return std::move(w.bytes);
    }
    bool adopt_manifest(const std::vector<uint8_t>& blob, const std::vector<std::string>& present,
                        std::string& error) {
        ConversationManifestReader r{blob.data(), blob.size()};
        const uint8_t* m = r.take(8);
        if (!m || std::string(reinterpret_cast<const char*>(m), 8) != "STCMANP1") {
            error = "not a parked manifest";
            return false;
        }
        const uint32_t version = r.u32();
        if (version < 1 || version > 2) { error = "unsupported parked manifest version"; return false; }
        (void) r.u32();
        const uint64_t seq = r.u64();
        const uint64_t count = r.u64();
        if (!r.ok || count > 65536) { error = "malformed parked manifest header"; return false; }
        std::deque<Spilled> records;
        for (uint64_t i = 0; i < count; ++i) {
            Spilled s;
            s.id = r.u64();
            s.tokens = r.i64();
            s.cvec = r.u8() != 0;
            for (int k = 0; k < 7; ++k) (void) r.u8();
            if (version >= 2) s.loop_key = r.u64();
            s.bytes = (size_t) r.u64();
            for (int64_t& g : s.geometry) g = r.i64();
            const uint64_t marks = r.u64();
            if (!r.ok || marks > 4096) { error = "malformed parked record"; return false; }
            for (uint64_t k = 0; k < marks; ++k) {
                const uint64_t key = r.u64();
                const int64_t n = r.i64();
                s.marks.push_back({key, n});
            }
            const uint64_t path_len = r.u64();
            if (!r.ok || path_len == 0 || path_len > 4096) { error = "malformed parked record"; return false; }
            const uint8_t* p = r.take((size_t) path_len);
            if (!p) { error = "malformed parked record"; return false; }
            const std::string leaf(reinterpret_cast<const char*>(p), (size_t) path_len);
            if (leaf.find('/') != std::string::npos || leaf.find('\\') != std::string::npos) {
                error = "malformed parked path";
                return false;
            }
            s.path = hooks_.dir.empty() ? leaf : hooks_.dir + "/" + leaf;
            records.push_back(std::move(s));
        }
        const uint64_t sum = r.u64();
        if (!r.ok || r.off != blob.size()) { error = "malformed parked manifest tail"; return false; }
        if (conversation_manifest_checksum(blob.data(), blob.size() - 8) != sum) {
            error = "parked manifest checksum mismatch";
            return false;
        }
        std::deque<Spilled> kept;
        for (auto& s : records) {
            bool here = false;
            for (const auto& p : present)
                if (p == conversation_manifest_leaf(s.path)) { here = true; break; }
            if (here) kept.push_back(std::move(s));
        }
        uint64_t max_id = seq;
        size_t bytes = 0;
        for (const auto& s : kept) {
            max_id = std::max(max_id, s.id);
            bytes += s.bytes;
        }
        spilled_ = std::move(kept);
        spill_seq_ = max_id;   // the next park's id continues past the adopted ones
        spilled_bytes_ = bytes;
        // R4-capacity: an adopted set over the spill budget is evicted at once — nothing is pinned at boot,
        // so refs==0 (all) evict oldest-park-first (the manifest's order), each eviction deleting the file
        // with the record. The caller's keep-list and any future dump then reflect the evicted set.
        evict_to_budget();
        return true;
    }
    // The parked files' names, for the startup keep-list of the directory clear.
    std::vector<std::string> spilled_files() const {
        std::vector<std::string> v;
        v.reserve(spilled_.size());
        for (const auto& s : spilled_) v.push_back(conversation_manifest_leaf(s.path));
        return v;
    }

private:
    void drop_spilled(size_t index) {
        if (hooks_.remove) hooks_.remove(spilled_[index].path);
        spilled_bytes_ -= spilled_[index].bytes;
        spilled_.erase(spilled_.begin() + (std::ptrdiff_t) index);
    }

    double now() const { return spill_clock_ ? spill_clock_() : std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    bool enabled_ = false;
    size_t reuse_budget_ = 0;
    size_t spill_dir_budget_ = 0;   // R4-capacity: the spill directory's byte cap (0 = unbounded)
    int64_t min_tokens_ = 0;   // --conversation-cache-min-tokens: 0 parks every conversation, whatever its size
    ConversationKvReuse reuse_;
    SpillHooks hooks_;
    bool spill_ready_ = false;
    std::function<double()> spill_clock_;
    std::deque<Spilled> spilled_;           // the RAM manifest: oldest park first
    uint64_t spill_seq_ = 0;
    size_t parks_ = 0, failed_parks_ = 0, spilled_bytes_ = 0, spilled_restores_ = 0, refused_restores_ = 0,
           superseded_ = 0, evictions_ = 0;
    size_t dir_bytes_ = 0;
    double park_ms_ = 0;
    std::string last_error_;
};

// Keep the original RAM/SSD policy for configurations without an explicit disk cache directory.
class ConversationCache : public ConversationRamCache {
public:
    using Match = ConversationMatch;
    using SpillHooks = ConversationDiskCache::SpillHooks;

    ConversationCache(size_t budget, size_t slots, int64_t min_tokens = 0,
                      bool disk_authoritative = false, size_t spill_dir_budget = 0)
        : ConversationRamCache(disk_authoritative ? 0 : budget, disk_authoritative ? 0 : slots, min_tokens),
          disk_authoritative_(disk_authoritative),
          disk_(disk_authoritative, budget, spill_dir_budget, min_tokens) {}

    bool enabled() const { return disk_authoritative_ ? disk_.enabled() : ConversationRamCache::enabled(); }
    size_t bytes() const { return disk_authoritative_ ? disk_.bytes() : ConversationRamCache::bytes(); }
    size_t resident_bytes() const { return disk_authoritative_ ? disk_.bytes() : ConversationRamCache::resident_bytes(); }
    size_t size() const { return disk_authoritative_ ? disk_.spilled_entries() : ConversationRamCache::size(); }
    size_t evictions() const { return disk_authoritative_ ? disk_.evictions() : ConversationRamCache::evictions(); }
    int64_t longest_tokens() const { return disk_authoritative_ ? disk_.longest_tokens() : ConversationRamCache::longest_tokens(); }
    size_t clear() { return disk_authoritative_ ? disk_.clear() : ConversationRamCache::clear(); }
    bool put(SavedConversation&& image, size_t held = 0) {
        return disk_authoritative_ ? disk_.park(std::move(image)) : ConversationRamCache::put(std::move(image), held);
    }

    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
               bool cvec, uint64_t loop_key = 0) const {
        if (disk_authoritative_) return best_spilled(prompt, images, cvec, loop_key);
#ifdef STRATA_WITH_LOOP
        return ConversationRamCache::best(prompt, images, cvec, loop_key);
#else
        return ConversationRamCache::best(prompt, images, cvec);
#endif
    }
    template<class Token>
    Match best_spilled(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                       bool cvec, uint64_t loop_key = 0) const {
        return disk_.best(prompt, images, cvec, loop_key);
    }

    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                           std::vector<size_t>* dropped_tokens = nullptr, uint64_t loop_key = 0) {
        if (disk_authoritative_) return disk_.drop_superseded(ids, images, checkpoints, cvec, dropped_tokens, loop_key);
#ifdef STRATA_WITH_LOOP
        return ConversationRamCache::drop_superseded(ids, images, checkpoints, cvec, dropped_tokens, loop_key);
#else
        return ConversationRamCache::drop_superseded(ids, images, checkpoints, cvec, dropped_tokens);
#endif
    }

    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, std::vector<int32_t> ids = {},
                uint64_t loop_key = 0) {
#ifdef STRATA_WITH_LOOP
        if (disk_authoritative_) disk_.retain(std::move(kv), tokens, std::move(stage_kv), std::move(ids), loop_key);
        else ConversationRamCache::retain(std::move(kv), tokens, std::move(stage_kv), std::move(ids), loop_key);
#else
        (void) loop_key;
        if (disk_authoritative_) disk_.retain(std::move(kv), tokens, std::move(stage_kv), std::move(ids));
        else ConversationRamCache::retain(std::move(kv), tokens, std::move(stage_kv), std::move(ids));
#endif
    }
    void limit_reuse(int64_t first_dirty) {
        if (disk_authoritative_) disk_.limit_reuse(first_dirty);
        else ConversationRamCache::limit_reuse(first_dirty);
    }
    ConversationKvReuse take_reuse() { return disk_authoritative_ ? disk_.take_reuse() : ConversationRamCache::take_reuse(); }
    template<class Token>
    ConversationKvReuse take_reuse_for(const std::vector<Token>& live, uint64_t loop_key = 0) {
#ifdef STRATA_WITH_LOOP
        return disk_authoritative_ ? disk_.take_reuse_for(live, loop_key) : ConversationRamCache::take_reuse_for(live, loop_key);
#else
        (void) loop_key;
        return disk_authoritative_ ? disk_.take_reuse_for(live) : ConversationRamCache::take_reuse_for(live);
#endif
    }
    template<class Token>
    bool has_reuse_for(const std::vector<Token>& live, uint64_t loop_key = 0) const {
#ifdef STRATA_WITH_LOOP
        return disk_authoritative_ ? disk_.has_reuse_for(live, loop_key) : ConversationRamCache::has_reuse_for(live, loop_key);
#else
        (void) loop_key;
        return disk_authoritative_ ? disk_.has_reuse_for(live) : ConversationRamCache::has_reuse_for(live);
#endif
    }
    size_t retained_bytes() const {
        return disk_authoritative_ ? disk_.retained_bytes() : ConversationRamCache::retained_bytes();
    }
    int64_t retained_tokens() const {
        return disk_authoritative_ ? disk_.retained_tokens() : ConversationRamCache::retained_tokens();
    }

    void set_spill_hooks(SpillHooks hooks) { disk_.set_spill_hooks(std::move(hooks)); }
    bool spill_ready() const { return disk_.spill_ready(); }
    bool park(SavedConversation&& image) { return disk_.park(std::move(image)); }
    bool park_streamed(SavedConversation&& meta, std::vector<SessionKvSource>&& sources, size_t image_bytes) {
        return disk_.park_streamed(std::move(meta), std::move(sources), image_bytes);
    }
    template<class Token>
    bool restore_spilled_exact(uint64_t id, int64_t tokens, const std::vector<Token>& prompt,
                               const std::vector<ConversationImageKey>& images, SavedConversation& out,
                               int64_t* mount_tokens = nullptr, uint64_t loop_key = 0) {
        return disk_.restore_spilled_exact(id, tokens, prompt, images, out, mount_tokens, loop_key);
    }
    size_t parks() const { return disk_.parks(); }
    size_t failed_parks() const { return disk_.failed_parks(); }
    size_t spilled_entries() const { return disk_.spilled_entries(); }
    size_t spilled_bytes() const { return disk_.spilled_bytes(); }
    size_t spilled_restores() const { return disk_.spilled_restores(); }
    size_t refused_restores() const { return disk_.refused_restores(); }
    double park_ms() const { return disk_.park_ms(); }
    size_t dir_bytes() const { return disk_.dir_bytes(); }
    size_t max_snapshot_bytes() const { return disk_.max_snapshot_bytes(); }
    const std::string& last_error() const { return disk_.last_error(); }
    size_t ref(uint64_t id) { return disk_.ref(id); }
    void unref(uint64_t id) { disk_.unref(id); }
    size_t evict_for_admission(size_t incoming) { return disk_.evict_for_admission(incoming); }
    size_t evict_to_budget() { return disk_.evict_to_budget(); }
    std::vector<uint8_t> dump_manifest() const { return disk_.dump_manifest(); }
    bool adopt_manifest(const std::vector<uint8_t>& blob, const std::vector<std::string>& present,
                        std::string& error) { return disk_.adopt_manifest(blob, present, error); }
    std::vector<std::string> spilled_files() const { return disk_.spilled_files(); }

private:
    bool disk_authoritative_;
    ConversationDiskCache disk_;
};

} // namespace strata::core

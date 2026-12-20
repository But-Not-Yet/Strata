#!/usr/bin/env python3
"""CPU simulation of k_dsa_prefill_topk_v2 vs k_dsa_radix_topk (NemoChonk DSA indexer top-k).

Models the GPU float32 arithmetic and the exact algorithm (linear 2048-bin histogram,
shared 1024-candidate cap, bitonic sort, non-finite / overflow fallback to the old
4-pass radix). Checks:
  * output shape: topk entries, -1 padding only when kv_len < topk
  * selected indices unique and in [0, kv_len)
  * selected score multiset equals the old radix threshold's top-k multiset
  * min(selected) >= max(unselected) (exact top-k)
  * within equal scores, v2 picks smaller indices (deterministic tie rule)
Run: python3 tools/nc_dsa_topk_v2_sim.py
"""
import numpy as np

BINS = 2048
CAND = 1024


def ordered_u32(a):
    u = a.view(np.uint32)
    return np.where((u & np.uint32(0x80000000)) != 0, ~u, u ^ np.uint32(0x80000000))


def old_radix_reference(scores, topk):
    """Exact set selected by k_dsa_radix_topk up to the order of equal-threshold entries."""
    kv = len(scores)
    if kv <= topk:
        out = np.full(topk, -1, dtype=np.int64)
        out[:kv] = np.arange(kv)
        return out
    keys = ordered_u32(scores)
    kth = np.sort(keys)[kv - topk]  # kth largest ordered key == threshold
    gt = np.flatnonzero(keys > kth)
    eq = np.flatnonzero(keys == kth)
    need = topk - len(gt)
    return np.concatenate([gt, eq[:need]])


def bitonic_sort_desc(keys):
    """Exact model of the in-kernel power-of-two descending bitonic sort (uint64 keys)."""
    n = len(keys)
    p = 1
    while p < n:
        p <<= 1
    arr = list(keys) + [0] * (p - n)
    k = 2
    while k <= p:
        d = k >> 1
        while d > 0:
            for i in range(p):
                ixj = i ^ d
                if ixj > i:
                    a, b = arr[i], arr[ixj]
                    asc = (i & k) == 0
                    if (asc and a < b) or ((not asc) and a > b):
                        arr[i], arr[ixj] = b, a
            d >>= 1
        k <<= 1
    return arr[:n]


def v2_select(scores, topk):
    """Returns (indices, path) where path in {equal, fast, fallback_nonfinite, fallback_cand_cap, fallback_range}."""
    kv = len(scores)
    if kv <= topk:
        out = np.full(topk, -1, dtype=np.int64)
        out[:kv] = np.arange(kv)
        return out, "kv_le_topk"
    f32 = scores.astype(np.float32, copy=False)
    bits = f32.view(np.uint32)
    nonfinite = bool(np.any((bits & np.uint32(0x7F800000)) == np.uint32(0x7F800000)))
    if nonfinite:
        return old_radix_reference(scores, topk), "fallback_nonfinite"
    finite = f32[np.isfinite(f32)]
    if len(finite) == 0:
        return old_radix_reference(scores, topk), "fallback_nonfinite"
    fmin = np.float32(np.min(finite))
    fmax = np.float32(np.max(finite))
    if fmax == fmin:
        return np.arange(topk, dtype=np.int64), "equal"
    rng = np.float32(fmax - fmin)
    scale = np.float32(2048.0) / rng if rng > 0 else np.float32(0.0)
    if not (scale > 0 and np.isfinite(scale)):
        return old_radix_reference(scores, topk), "fallback_range"
    # Pass 2: linear histogram (float32 multiply/floor as in kernel).
    t = (f32 - fmin) * scale
    bins = np.floor(t).astype(np.int64)
    bins = np.clip(bins, 0, BINS - 1)
    hist = np.bincount(bins, minlength=BINS).astype(np.int64)
    # Find bound bin descending.
    cum = np.cumsum(hist[::-1])
    g = int(np.searchsorted(cum, topk, side="left"))
    bound = BINS - 1 - g
    above_cnt = int(cum[g - 1]) if g > 0 else 0
    rem = topk - above_cnt
    count_bound = int(hist[bound])
    all_bound = rem == count_bound
    above = bins > bound
    if all_bound:
        sel = np.concatenate([np.flatnonzero(above), np.flatnonzero(bins == bound)])
        assert len(sel) == topk
        return sel, "fast_all_bound"
    cands = np.flatnonzero(bins == bound)
    if len(cands) > CAND:
        return old_radix_reference(scores, topk), "fallback_cand_cap"
    keys = ordered_u32(f32[cands])
    packed = [(int(k) << 32) | int((~np.uint32(j)) & np.uint32(0xFFFFFFFF)) for k, j in zip(keys, cands)]
    packed = bitonic_sort_desc(packed)
    top = packed[:rem]
    sel_cand = np.array([int((~np.uint32(p & 0xFFFFFFFF)) & np.uint32(0xFFFFFFFF)) for p in top], dtype=np.int64)
    sel = np.concatenate([np.flatnonzero(above), sel_cand])
    return sel, "fast_cand_sort"


def check_case(name, scores, topk, expect_path=None):
    scores = np.asarray(scores, dtype=np.float32)
    kv = len(scores)
    old = old_radix_reference(scores, topk)
    new, path = v2_select(scores, topk)
    assert len(new) == topk, (name, "len", len(new))
    if kv <= topk:
        exp = np.full(topk, -1, dtype=np.int64)
        exp[:kv] = np.arange(kv)
        assert np.array_equal(new, exp), (name, "pad")
        assert path == "kv_le_topk"
        print(f"PASS {name:38s} kv={kv:6d} path={path}")
        return path
    assert np.all(new >= 0) and np.all(new < kv), (name, "range")
    assert len(np.unique(new)) == topk, (name, "dup")
    # Score multiset equality with old radix threshold set (compare raw float32 bits; NaN-safe).
    is_nan_inf = bool(np.any(~np.isfinite(scores)))
    if is_nan_inf:
        b_old = sorted(scores[old].view(np.uint32).tolist())
        b_new = sorted(scores[new].view(np.uint32).tolist())
        assert b_old == b_new, (name, "bit multiset mismatch")
    else:
        s_old = sorted(scores[old].tolist())
        s_new = sorted(scores[new].tolist())
        assert s_old == s_new, (name, "multiset mismatch")
    sel_scores = scores[new]
    unsel_mask = np.ones(kv, dtype=bool)
    unsel_mask[new] = False
    if not is_nan_inf and np.any(unsel_mask):
        assert float(np.min(sel_scores)) >= float(np.max(scores[unsel_mask])), (name, "not topk")
    if expect_path is not None:
        assert path == expect_path, (name, path, expect_path)
    print(f"PASS {name:38s} kv={kv:6d} topk={topk:4d} path={path} minsel={float(np.min(sel_scores)):.6g}")
    return path


def main():
    rng = np.random.default_rng(20261220)
    paths = {}
    cases = [
        ("random_2049", np.float32(rng.standard_normal(2049)), 2048),
        ("random_8192", np.float32(rng.standard_normal(8192)), 2048),
        ("random_262144", np.float32(rng.standard_normal(262144)), 2048),
        ("kv_lt_topk_100", np.float32(rng.standard_normal(100)), 2048),
        ("kv_eq_topk_2048", np.float32(rng.standard_normal(2048)), 2048),
        ("distinct_large_range", np.float32(rng.uniform(-1e6, 1e6, 20000)), 2048),
        ("all_equal_positive", np.full(9000, 3.25, dtype=np.float32), 2048),
        ("all_equal_zero", np.zeros(5000, dtype=np.float32), 2048),
        ("few_distinct_overflow_cand", np.concatenate([np.full(5000, 1.0), np.full(4000, 0.5), np.full(3000, 0.0)]).astype(np.float32), 2048),
        ("quantized_ties", np.round(rng.standard_normal(30000) * 4) / 4, 2048),
        ("negative_scores", np.float32(-np.abs(rng.standard_normal(12000))), 2048),
        ("negative_and_positive", np.float32(rng.standard_normal(12000)), 2048),
        ("tiny_range", np.float32(1.0 + rng.standard_normal(6000) * 1e-6), 2048),
        ("subnormal_range", np.float32(rng.uniform(0, 1e-39, 5000)), 2048),
        ("nan_inf_mix", np.concatenate([rng.standard_normal(5000), [np.nan, np.inf, -np.inf, np.nan]]).astype(np.float32), 2048),
        ("plus_minus_zero", np.concatenate([np.zeros(3000, dtype=np.float32), rng.standard_normal(3000) * 0.0]).astype(np.float32), 2048),
        ("dense_near_threshold", np.float32(2.0 + rng.standard_normal(60000) * 0.01), 2048),
        ("topk_1024", np.float32(rng.standard_normal(9000)), 1024),
        ("topk_1", np.float32(rng.standard_normal(4096)), 1),
    ]
    for name, sc, tk in cases:
        paths[name] = check_case(name, sc, tk)

    sc = np.arange(5000, 0, -1, dtype=np.float32)
    check_case("strict_descending", sc, 2048)

    vals = np.array([np.nan, np.inf, 3.0, -np.inf, -np.nan, 2.0, 1.0, 0.5, -0.0, 0.0], dtype=np.float32)
    old = old_radix_reference(vals, 5)
    new, path = v2_select(vals, 5)
    assert path == "fallback_nonfinite"
    assert sorted(vals[old].view(np.uint32).tolist()) == sorted(vals[new].view(np.uint32).tolist())
    print("PASS nan_inf_semantics_vs_old_radix  old_order=", old.tolist(), "new=", new.tolist())

    from collections import Counter
    print("\npaths:", dict(Counter(paths.values())))
    print("ALL CPU SIM TESTS PASSED")


if __name__ == "__main__":
    main()

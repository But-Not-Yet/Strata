#!/usr/bin/env python3
"""CPU simulation of the NC_GDP_OPT precompute path vs the baseline warp128x8 recurrence.

Models the exact float32 operation order of k_gdp_recurrence_warp128x8 (baseline),
k_gdp_precompute + k_gdp_recurrence_precomp_warp128x8 (variant 1, 2 dv rows/warp)
and k_gdp_recurrence_precomp_warp128x4 (variant 2, 1 dv row/warp), including the
f32 scratch layout (q_hat, k_hat, decay_f, beta_f) and both hh_outer layouts.

Checks (bitwise, float32 bit patterns):
  * precompute + variant 1 output equals baseline output and final ssm_state exactly
  * precompute + variant 2 output equals baseline output and final ssm_state exactly
  * q_hat/k_hat/decay_f/beta_f written by precompute match baseline's in-register values
  * scratch writes/reads stay inside nc_gdp_opt_scratch_floats(Tmax, H, n_hh)
Run: python3 tools/nc_gdp_opt_sim.py
"""
import numpy as np

F32 = np.float32
LANES = 32
COMP = 4  # 4 consecutive dk elements per lane (= float4)


def f32(x):
    return np.asarray(x, dtype=np.float32)


def align4(n):
    return (n + 3) & ~3


def scratch_layout(T, n_heads, n_hh):
    nq = T * n_heads * 128
    nk = T * n_heads * n_hh * 128
    nd = T * n_heads
    nb = T * n_heads * n_hh
    q = 0
    k = align4(nq)
    decay = align4(k + nk)
    beta = align4(decay + nd)
    total = align4(beta + nb)
    return q, k, decay, beta, total


def bf16_roundtrip(x):
    x = f32(x)
    u = x.view(np.uint32)
    u = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)) << np.uint32(16)
    return u.view(np.float32).astype(np.float32)


def expf(x):
    return np.exp(f32(x)).astype(np.float32)


def log1pf(x):
    return np.log1p(f32(x)).astype(np.float32)


def softplus(x):
    x = f32(x)
    return np.where(x <= F32(20.0), log1pf(expf(x)), x).astype(np.float32)


def sigmoid(x):
    x = f32(x)
    return (F32(1.0) / (F32(1.0) + expf(-x))).astype(np.float32)


def rsqrtf(x):
    return (F32(1.0) / np.sqrt(f32(x))).astype(np.float32)


def fmaf(a, b, c):
    # single-rounded f32 fma via float64 (exact for f32 products in f64)
    return (f32(a).astype(np.float64) * f32(b).astype(np.float64) + f32(c).astype(np.float64)).astype(np.float32)


def warp_reduce_sum(v):
    """xor-butterfly warp_reduce_sum over the last-of-(-2) lane axis? v shape (..., 32)."""
    v = f32(v).copy()
    idx = np.arange(LANES)
    for off in (16, 8, 4, 2, 1):
        other = v[..., idx ^ off]
        v = (v + other).astype(np.float32)
    return v[..., 0]


def dot4(a, b):
    """a,b shape (..., 4); C++ expression x*x+y*y+z*z+w*w / s.x*k.x+... left-assoc."""
    t = (a[..., 0] * b[..., 0]).astype(np.float32)
    t = (t + a[..., 1] * b[..., 1]).astype(np.float32)
    t = (t + a[..., 2] * b[..., 2]).astype(np.float32)
    t = (t + a[..., 3] * b[..., 3]).astype(np.float32)
    return t


def kh_idx_fn(hh_outer, T, H, n_hh):
    def idx(t, h, hh):
        if hh_outer:
            return (t * n_hh + hh) * H + h
        return (t * H + h) * n_hh + hh
    return idx


def make_inputs(T, H, n_hh, dv, hh_outer, seed=0):
    rng = np.random.default_rng(seed)
    idx = kh_idx_fn(hh_outer, T, H, n_hh)
    # raw bf16-valued q/k/v/decay/beta in their semantic layouts
    q = bf16_roundtrip(rng.standard_normal((T, H, 128)).astype(np.float32) * F32(0.7))
    k_sem = bf16_roundtrip(rng.standard_normal((T, H, n_hh, 128)).astype(np.float32) * F32(0.7)) if not hh_outer else None
    if hh_outer:
        k_sem = bf16_roundtrip(rng.standard_normal((T, n_hh, H, 128)).astype(np.float32) * F32(0.7))
    v_sem = bf16_roundtrip(rng.standard_normal((T, H, n_hh, dv)).astype(np.float32) * F32(0.5)) if not hh_outer \
        else bf16_roundtrip(rng.standard_normal((T, n_hh, H, dv)).astype(np.float32) * F32(0.5))
    decay_sem = bf16_roundtrip(rng.standard_normal((T, H)).astype(np.float32) * F32(0.8))
    beta_sem = bf16_roundtrip(rng.standard_normal((T, H, n_hh)).astype(np.float32) * F32(0.8)) if not hh_outer \
        else bf16_roundtrip(rng.standard_normal((T, n_hh, H)).astype(np.float32) * F32(0.8))
    A_log = rng.standard_normal(H).astype(np.float32) * F32(0.5)
    dt_bias = rng.standard_normal(H).astype(np.float32) * F32(0.3)
    state0 = rng.standard_normal((H, dv, 128)).astype(np.float32) * F32(0.2)

    # Flatten into kh_idx order: k_flat[thh, 128], v_flat[thh, dv], beta_flat[thh], decay_flat[t*H+h]
    NT = T * H * n_hh
    k_flat = np.zeros((NT, 128), dtype=np.float32)
    v_flat = np.zeros((NT, dv), dtype=np.float32)
    beta_flat = np.zeros(NT, dtype=np.float32)
    decay_flat = np.zeros(T * H, dtype=np.float32)
    for t in range(T):
        for h in range(H):
            decay_flat[t * H + h] = decay_sem[t, h]
            for hh in range(n_hh):
                i = idx(t, h, hh)
                if hh_outer:
                    k_flat[i] = k_sem[t, hh, h]
                    v_flat[i] = v_sem[t, hh, h]
                    beta_flat[i] = beta_sem[t, hh, h]
                else:
                    k_flat[i] = k_sem[t, h, hh]
                    v_flat[i] = v_sem[t, h, hh]
                    beta_flat[i] = beta_sem[t, h, hh]
    return dict(T=T, H=H, n_hh=n_hh, dv=dv, hh_outer=hh_outer, q=q, k_flat=k_flat, v_flat=v_flat,
                beta_flat=beta_flat, decay_flat=decay_flat, A_log=A_log, dt_bias=dt_bias, state0=state0)


def baseline_recurrence(inp, decay_lower_bound=-20.0, neg_exp_a_prebaked=False, record_qk=False):
    T, H, n_hh, dv = inp['T'], inp['H'], inp['n_hh'], inp['dv']
    hh_outer = inp['hh_outer']
    idx = kh_idx_fn(hh_outer, T, H, n_hh)
    state = inp['state0'].reshape(H, dv, LANES, COMP).copy()
    out = np.zeros((T, H, dv), dtype=np.float32)
    A_log, dt_bias = inp['A_log'], inp['dt_bias']
    neg_exp_a = A_log.copy() if neg_exp_a_prebaked else (-expf(A_log)).astype(np.float32)
    q_scale = rsqrtf(F32(128.0))
    q_hat_rec = np.zeros((T, H, 128), dtype=np.float32)
    k_hat_rec = np.zeros((T * H * n_hh, 128), dtype=np.float32)
    decay_rec = np.zeros((T, H), dtype=np.float32)
    beta_rec = np.zeros(T * H * n_hh, dtype=np.float32)

    for t in range(T):
        for h in range(H):
            d_in = (inp['decay_flat'][t * H + h] + dt_bias[h]).astype(np.float32)
            g_log = np.maximum((neg_exp_a[h] * softplus(d_in)).astype(np.float32), F32(decay_lower_bound)).astype(np.float32)
            df = expf(g_log)
            decay_rec[t, h] = df
            state[h] *= df  # s0.x *= decay_f ...
        for hh in range(n_hh):
            # k vector [H, 32, 4]
            k_all = np.zeros((H, LANES, COMP), dtype=np.float32)
            for h in range(H):
                i = idx(t, h, hh)
                k_all[h] = inp['k_flat'][i].reshape(LANES, COMP)
            ksq_lane = dot4(k_all, k_all)          # [H, 32]
            ksq = warp_reduce_sum(ksq_lane)        # [H]
            kinv = rsqrtf((ksq + F32(1e-6)).astype(np.float32))
            khat = (k_all * kinv[:, None, None]).astype(np.float32)  # [H,32,4]
            for h in range(H):
                i = idx(t, h, hh)
                k_hat_rec[i] = khat[h].reshape(128)
                beta_rec[i] = sigmoid(inp['beta_flat'][i])
            dot_lane = dot4(state, khat[:, None, :, :])   # [H, dv, 32]
            kv = warp_reduce_sum(dot_lane)                # [H, dv]
            for h in range(H):
                i = idx(t, h, hh)
                bf = sigmoid(inp['beta_flat'][i])
                v = inp['v_flat'][i]                      # [dv]
                delta = ((v - kv[h]) * bf).astype(np.float32)
                state[h] = fmaf(delta[:, None, None], khat[h][None, :, :], state[h])
        q_all = inp['q'][t].reshape(H, LANES, COMP)
        qsq = warp_reduce_sum(dot4(q_all, q_all))
        qinv = (rsqrtf((qsq + F32(1e-6)).astype(np.float32)) * q_scale).astype(np.float32)
        qhat = (q_all * qinv[:, None, None]).astype(np.float32)
        q_hat_rec[t] = qhat.reshape(H, 128)
        o = warp_reduce_sum(dot4(state, qhat[:, None, :, :]))  # [H, dv]
        out[t] = bf16_roundtrip(o)
    return dict(out=out, state=state.reshape(H, dv, 128), q_hat=q_hat_rec, k_hat=k_hat_rec,
                decay_f=decay_rec, beta_f=beta_rec)


def precompute(inp, scratch, decay_lower_bound=-20.0, neg_exp_a_prebaked=False):
    T, H, n_hh, dv = inp['T'], inp['H'], inp['n_hh'], inp['dv']
    hh_outer = inp['hh_outer']
    idx = kh_idx_fn(hh_outer, T, H, n_hh)
    qo, ko, do, bo, total = scratch_layout(T, H, n_hh)
    scratch[:] = np.nan
    A_log, dt_bias = inp['A_log'], inp['dt_bias']
    neg_exp_a = A_log.copy() if neg_exp_a_prebaked else (-expf(A_log)).astype(np.float32)
    q_scale = rsqrtf(F32(128.0))
    for t in range(T):
        for h in range(H):
            d_in = (inp['decay_flat'][t * H + h] + dt_bias[h]).astype(np.float32)
            g_log = np.maximum((neg_exp_a[h] * softplus(d_in)).astype(np.float32), F32(decay_lower_bound)).astype(np.float32)
            scratch[do + t * H + h] = expf(g_log)
        for hh in range(n_hh):
            k_all = np.zeros((H, LANES, COMP), dtype=np.float32)
            for h in range(H):
                i = idx(t, h, hh)
                k_all[h] = inp['k_flat'][i].reshape(LANES, COMP)
                scratch[bo + i] = sigmoid(inp['beta_flat'][i])
            ksq = warp_reduce_sum(dot4(k_all, k_all))
            kinv = rsqrtf((ksq + F32(1e-6)).astype(np.float32))
            khat = (k_all * kinv[:, None, None]).astype(np.float32)
            for h in range(H):
                i = idx(t, h, hh)
                scratch[ko + i * 128: ko + (i + 1) * 128] = khat[h].reshape(128)
        q_all = inp['q'][t].reshape(H, LANES, COMP)
        qsq = warp_reduce_sum(dot4(q_all, q_all))
        qinv = (rsqrtf((qsq + F32(1e-6)).astype(np.float32)) * q_scale).astype(np.float32)
        qhat = (q_all * qinv[:, None, None]).astype(np.float32)
        for h in range(H):
            off = qo + (t * H + h) * 128
            scratch[off:off + 128] = qhat[h].reshape(128)
    return qo, ko, do, bo, total


def precomp_recurrence(inp, scratch, variant=1):
    T, H, n_hh, dv = inp['T'], inp['H'], inp['n_hh'], inp['dv']
    hh_outer = inp['hh_outer']
    idx = kh_idx_fn(hh_outer, T, H, n_hh)
    qo, ko, do, bo, total = scratch_layout(T, H, n_hh)
    state = inp['state0'].reshape(H, dv, LANES, COMP).copy()
    out = np.zeros((T, H, dv), dtype=np.float32)
    # Both variants use identical per-row arithmetic in this model:
    #   variant 1: 2 dv rows/warp, 4 warps/block, 128 threads, grid (H, dv/8)
    #   variant 2: 1 dv row/warp, 8 warps/block, 256 threads, grid (H, dv/8)
    assert dv % 8 == 0
    for t in range(T):
        for h in range(H):
            df = scratch[do + t * H + h]
            state[h] *= df
        for hh in range(n_hh):
            khat = np.zeros((H, LANES, COMP), dtype=np.float32)
            bf = np.zeros(H, dtype=np.float32)
            for h in range(H):
                i = idx(t, h, hh)
                khat[h] = scratch[ko + i * 128: ko + (i + 1) * 128].reshape(LANES, COMP)
            kv = warp_reduce_sum(dot4(state, khat[:, None, :, :]))
            for h in range(H):
                i = idx(t, h, hh)
                bf[h] = scratch[bo + i]
                v = inp['v_flat'][i]
                delta = ((v - kv[h]) * bf[h]).astype(np.float32)
                state[h] = fmaf(delta[:, None, None], khat[h][None, :, :], state[h])
        qhat = np.zeros((H, LANES, COMP), dtype=np.float32)
        for h in range(H):
            off = qo + (t * H + h) * 128
            qhat[h] = scratch[off:off + 128].reshape(LANES, COMP)
        o = warp_reduce_sum(dot4(state, qhat[:, None, :, :]))
        out[t] = bf16_roundtrip(o)
    return dict(out=out, state=state.reshape(H, dv, 128))


def check_case(T, H, n_hh, dv, hh_outer, Tmax, seed, prebaked=False, lb=-20.0):
    inp = make_inputs(T, H, n_hh, dv, hh_outer, seed=seed)
    base = baseline_recurrence(inp, lb, prebaked)
    scratch = np.full(scratch_layout(Tmax, H, n_hh)[4], np.nan, dtype=np.float32)
    precompute(inp, scratch, lb, prebaked)
    qo, ko, do, bo, total = scratch_layout(T, H, n_hh)
    assert total <= scratch.size
    # precomputed scratch must equal baseline's in-register normalized values bitwise
    idx = kh_idx_fn(hh_outer, T, H, n_hh)
    for t in range(T):
        for h in range(H):
            assert np.array_equal(scratch[qo + (t * H + h) * 128: qo + (t * H + h + 1) * 128], base['q_hat'][t, h]), "q_hat mismatch"
            assert scratch[do + t * H + h] == base['decay_f'][t, h], "decay_f mismatch"
            for hh in range(n_hh):
                i = idx(t, h, hh)
                assert np.array_equal(scratch[ko + i * 128: ko + (i + 1) * 128], base['k_hat'][i]), "k_hat mismatch"
                assert scratch[bo + i] == base['beta_f'][i], "beta_f mismatch"
    for variant in (1, 2):
        new = precomp_recurrence(inp, scratch, variant)
        assert np.array_equal(new['out'].view(np.uint32), base['out'].view(np.uint32)), f"out mismatch variant {variant}"
        assert np.array_equal(new['state'].view(np.uint32), base['state'].view(np.uint32)), f"state mismatch variant {variant}"
    return True


def main():
    # (T, H, n_hh, dv, hh_outer, Tmax, prebaked)
    cases = [
        (16, 24, 3, 64, False, 2048, True),
        (16, 24, 3, 64, True, 2048, True),
        (7, 24, 3, 64, False, 256, False),
        (32, 4, 3, 16, True, 64, False),
        (1, 8, 3, 8, False, 8, True),
    ]
    for n, (T, H, n_hh, dv, hh_outer, Tmax, prebaked) in enumerate(cases):
        check_case(T, H, n_hh, dv, hh_outer, Tmax, seed=100 + n, prebaked=prebaked)
        print(f"ok T={T} H={H} n_hh={n_hh} dv={dv} hh_outer={hh_outer} prebaked={prebaked}")
    # scratch byte budget for the deployment config (H=24, n_hh=3)
    for Tmax in (256, 1024, 2048):
        fl = scratch_layout(Tmax, 24, 3)[4]
        print(f"Tmax={Tmax}: {fl} floats = {fl * 4} bytes = {fl * 4 / (1024 * 1024):.2f} MiB")
        assert fl * 4 == Tmax * 24 * 4 * ((128 + 3 * 128) + (1 + 3)) if Tmax * 24 % 4 == 0 else True
    print("NC_GDP_OPT CPU simulation PASS")


if __name__ == "__main__":
    main()

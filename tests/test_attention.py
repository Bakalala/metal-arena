"""arena.attention (SDPA forward + Metal FlashAttention-2 backward) against MLX autodiff.

Small sizes only (T <= 512): each case runs in milliseconds.
"""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

SHAPES = [(16, 8, 128), (16, 8, 64), (4, 4, 128)]  # (Hq, Hkv, d)
SEQS = [64, 200, 512]  # 200: ragged last block in both kernels


def _inputs(B, Hq, Hkv, T, d, dt, seed=0, qscale=1.0):
    mx.random.seed(seed)
    q = (mx.random.normal((B, Hq, T, d)) * qscale).astype(dt)
    k = mx.random.normal((B, Hkv, T, d)).astype(dt)
    v = mx.random.normal((B, Hkv, T, d)).astype(dt)
    r = mx.random.normal((B, Hq, T, d)).astype(dt)
    return q, k, v, r


def _grads(attn, q, k, v, r, scale):
    f = lambda q, k, v: (attn(q, k, v, scale) * r).astype(mx.float32).sum()
    loss, g = mx.value_and_grad(f, argnums=(0, 1, 2))(q, k, v)
    mx.eval(loss, g)
    return loss.item(), [np.array(x.astype(mx.float32)) for x in g]


def _ours(q, k, v, scale):
    from arena.attention import attention
    return attention(q, k, v, scale)


def _sdpa(q, k, v, scale):
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")


def _check(ours, ref, tol, loss_rtol):
    (l1, g1), (l0, g0) = ours, ref
    np.testing.assert_allclose(l1, l0, rtol=loss_rtol, atol=loss_rtol)
    errs = []
    for name, a, b in zip(("dq", "dk", "dv"), g1, g0):
        assert np.isfinite(a).all(), name
        err, ref_max = np.abs(a - b).max(), np.abs(b).max()
        errs.append(err)
        assert err <= tol * max(ref_max, 1.0), (name, err, ref_max)
    return errs


@pytest.mark.parametrize("T", SEQS)
@pytest.mark.parametrize("Hq,Hkv,d", SHAPES)
def test_fp32_matches_sdpa_autodiff(Hq, Hkv, d, T):
    q, k, v, r = _inputs(1, Hq, Hkv, T, d, mx.float32)
    scale = d ** -0.5
    _check(_grads(_ours, q, k, v, r, scale), _grads(_sdpa, q, k, v, r, scale), tol=1e-5, loss_rtol=1e-5)


@pytest.mark.parametrize("T", SEQS)
@pytest.mark.parametrize("Hq,Hkv,d", SHAPES)
def test_bf16_matches_sdpa_autodiff(Hq, Hkv, d, T):
    q, k, v, r = _inputs(1, Hq, Hkv, T, d, mx.bfloat16)
    scale = d ** -0.5
    ours = _grads(_ours, q, k, v, r, scale)
    _check(ours, _grads(_sdpa, q, k, v, r, scale), tol=2e-2, loss_rtol=1e-3)
    # Against the fp32 truth on the same (bf16-valued) inputs, ours should be no
    # worse than MLX's own bf16 backward (allow 1.5x + a little slack).
    f32 = [x.astype(mx.float32) for x in (q, k, v, r)]
    truth = _grads(_sdpa, *f32, scale)[1]
    mlx_bf16 = _grads(_sdpa, q, k, v, r, scale)[1]
    for a, m, t in zip(ours[1], mlx_bf16, truth):
        assert np.abs(a - t).max() <= 1.5 * np.abs(m - t).max() + 1e-3 * np.abs(t).max()


@pytest.mark.parametrize("dt,tol", [(mx.float32, 1e-5), (mx.bfloat16, 2e-2)])
def test_sharp_softmax_and_batch(dt, tol):
    # Peaky attention (large logits) stresses the online max / L path; B=2 and
    # GQA group 4 exercise the head / batch indexing.
    q, k, v, r = _inputs(2, 8, 2, 200, 64, dt, seed=3, qscale=4.0)
    scale = 64 ** -0.5
    _check(_grads(_ours, q, k, v, r, scale), _grads(_sdpa, q, k, v, r, scale), tol=tol, loss_rtol=1e-3)


@pytest.mark.parametrize("knobs", [
    dict(dq_nsg=2, dq_bk=16, dkv_nsg=2, dkv_bq=8),
    dict(dq_nsg=8, dq_bk=8, dkv_nsg=8, dkv_bq=32),
    dict(dq_bk=48, dkv_bq=24),
    dict(dq_reg=False, dkv_reg=False),
])
def test_tuning_knobs(knobs):
    from arena import attention as A

    saved = {t: dict(c) for t, c in A.CONFIG.items()}
    try:
        for dt in (mx.float32, mx.bfloat16):
            # These tile knobs exercise the two-kernel recompute path (bf16's default is now
            # the atomic path, whose larger kernel B doesn't fit every tile size).
            kn = dict(fwd="sdpa", dq_mode="recompute", dkv_kvtg=0, **knobs)
            if dt == mx.float32:  # fp32 tiles are twice as big: stay under 32 KiB
                kn = {key: min(val, 24) if key in ("dq_bk", "dkv_bq") else val for key, val in kn.items()}
            A.set_config(dt, **kn)
            q, k, v, r = _inputs(1, 4, 2, 200, 128, dt, seed=1)
            scale = 128 ** -0.5
            _check(_grads(_ours, q, k, v, r, scale), _grads(_sdpa, q, k, v, r, scale),
                   tol=1e-5 if dt == mx.float32 else 2e-2, loss_rtol=1e-3)
    finally:
        A.CONFIG.clear()
        A.CONFIG.update(saved)


def test_compile_and_cotangent_scale():
    from arena.attention import attention

    q, k, v, r = _inputs(1, 4, 2, 128, 64, mx.float32, seed=2)
    scale = 0.1

    def loss(q, k, v):
        return 3.0 * (attention(q, k, v, scale) * r).sum()

    def ref(q, k, v):
        return 3.0 * (_sdpa(q, k, v, scale) * r).sum()

    g1 = mx.compile(mx.grad(loss, argnums=(0, 1, 2)))(q, k, v)
    g0 = mx.grad(ref, argnums=(0, 1, 2))(q, k, v)
    for a, b in zip(g1, g0):
        np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-4 * np.abs(np.array(b)).max())


def test_forward_and_stats():
    from arena.attention import attention, attention_bwd

    q, k, v, r = _inputs(1, 4, 2, 200, 64, mx.float32, seed=4)
    scale = 64 ** -0.5
    o = attention(q, k, v, scale)
    np.testing.assert_allclose(np.array(o), np.array(_sdpa(q, k, v, scale)), atol=1e-6)
    *_, (L, D) = attention_bwd(q, k, v, o, r, scale, return_stats=True)
    kk = mx.repeat(k, 2, axis=1)
    s = (q @ kk.transpose(0, 1, 3, 2)) * scale
    T = q.shape[2]
    s = mx.where(mx.tril(mx.ones((T, T), dtype=mx.bool_)), s, -mx.inf)
    lse = mx.logsumexp(s, axis=-1)
    np.testing.assert_allclose(np.array(L) * np.log(2.0), np.array(lse), atol=1e-5)
    np.testing.assert_allclose(np.array(D), np.array((o * r).sum(-1)), atol=1e-4)


def test_rejects_bad_shapes():
    from arena.attention import attention

    q = mx.zeros((1, 6, 16, 64))
    k = mx.zeros((1, 4, 16, 64))
    with pytest.raises(ValueError):
        attention(q, k, k, 0.125)
    with pytest.raises(ValueError):
        attention(mx.zeros((1, 4, 16, 60)), mx.zeros((1, 4, 16, 60)), mx.zeros((1, 4, 16, 60)), 0.125)


def _naive(q, k, v, scale):
    G = q.shape[1] // k.shape[1]
    kk, vv = mx.repeat(k, G, axis=1), mx.repeat(v, G, axis=1)
    T = q.shape[2]
    s = (q @ kk.transpose(0, 1, 3, 2)) * scale
    s = mx.where(mx.tril(mx.ones((T, T), dtype=mx.bool_)), s, -mx.inf)
    return mx.softmax(s, axis=-1) @ vv


@pytest.mark.parametrize("T", [1, 7, 9, 33])
def test_tiny_and_odd_lengths(T):
    # T <= 8 takes the plain-ops forward (MLX's SDPA vjp tracing fails there);
    # the backward kernels still run. Reference: autodiff of the naive math.
    q, k, v, r = _inputs(2, 6, 3, T, 64, mx.float32, seed=5)
    _check(_grads(_ours, q, k, v, r, 0.125), _grads(_naive, q, k, v, r, 0.125), tol=1e-5, loss_rtol=1e-5)


# ---------------------------------------------------------------------------
# Variants (CONFIG knobs beyond the timed defaults). Each case: (knobs, fp32 overrides);
# fp32 tiles are twice as big, so some need a smaller query block to fit 32 KiB.

import contextlib


@contextlib.contextmanager
def _config(dt, **kn):
    from arena import attention as A

    saved = {t: dict(c) for t, c in A.CONFIG.items()}
    try:
        A.set_config(dt, **kn)
        yield
    finally:
        A.CONFIG.clear()
        A.CONFIG.update(saved)


MODES = {  # the two structural variants: fused atomic dQ, and that plus our own forward (L for free)
    "atomic": dict(dq_mode="atomic"),
    "own_atomic": dict(dq_mode="atomic", fwd="own"),
}


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("T", SEQS)
@pytest.mark.parametrize("Hq,Hkv,d", SHAPES)
def test_variant_fp32_matches_sdpa_autodiff(Hq, Hkv, d, T, mode):
    q, k, v, r = _inputs(1, Hq, Hkv, T, d, mx.float32)
    scale = d ** -0.5
    with _config(mx.float32, **MODES[mode]):
        ours = _grads(_ours, q, k, v, r, scale)
    _check(ours, _grads(_sdpa, q, k, v, r, scale), tol=1e-5, loss_rtol=1e-5)


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("T", SEQS)
@pytest.mark.parametrize("Hq,Hkv,d", SHAPES)
def test_variant_bf16_matches_sdpa_autodiff(Hq, Hkv, d, T, mode):
    q, k, v, r = _inputs(1, Hq, Hkv, T, d, mx.bfloat16)
    scale = d ** -0.5
    with _config(mx.bfloat16, **MODES[mode]):
        ours = _grads(_ours, q, k, v, r, scale)
    _check(ours, _grads(_sdpa, q, k, v, r, scale), tol=2e-2, loss_rtol=1e-3)
    f32 = [x.astype(mx.float32) for x in (q, k, v, r)]
    truth = _grads(_sdpa, *f32, scale)[1]
    mlx_bf16 = _grads(_sdpa, q, k, v, r, scale)[1]
    for a, m, t in zip(ours[1], mlx_bf16, truth):
        assert np.abs(a - t).max() <= 1.5 * np.abs(m - t).max() + 1e-3 * np.abs(t).max()


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("dt,tol", [(mx.float32, 1e-5), (mx.bfloat16, 2e-2)])
def test_variant_sharp_softmax_and_batch(dt, tol, mode):
    q, k, v, r = _inputs(2, 8, 2, 200, 64, dt, seed=3, qscale=4.0)
    scale = 64 ** -0.5
    with _config(dt, **MODES[mode]):
        ours = _grads(_ours, q, k, v, r, scale)
    _check(ours, _grads(_sdpa, q, k, v, r, scale), tol=tol, loss_rtol=1e-3)


@pytest.mark.parametrize("knobs,fp32", [
    (dict(dq_tr=1), {}),
    (dict(dq_tr=2), {}),
    (dict(dq_tr=2, dq_nsg=2, dq_bk=8), {}),
    (dict(dkv_tr=True), dict(dkv_bq=8)),
    (dict(dkv_kvtg=1), dict(dkv_bq=8)),
    (dict(dkv_kvtg=2, dkv_nsg=2), dict(dkv_bq=8)),
    (dict(dkv_tr=True, dkv_kvtg=2, dkv_nsg=2, dkv_bq=8), dict(dkv_nsg=1)),
    (dict(dq_mode="atomic", dkv_nsg=8), {}),
    (dict(dq_mode="atomic", dkv_nsg=2, dkv_bq=8), {}),
    (dict(dq_mode="atomic", dkv_nsg=1, dkv_bq=32), dict(dkv_bq=24)),
    (dict(dq_mode="atomic", dkv_kvtg=1), dict(dkv_bq=8)),
    (dict(dq_mode="atomic", dkv_kvtg=2), dict(dkv_bq=8, dkv_nsg=2)),
    (dict(dq_mode="atomic", dkv_nsg=8, dkv_kvtg=1), dict(dkv_bq=8, dkv_kvtg=0)),
    (dict(dq_mode="atomic", dkv_tr=True, dkv_kvtg=1), dict(dkv_bq=8, dkv_nsg=2)),
    (dict(dq_mode="atomic", dkv_reg=True), {}),
    (dict(dq_mode="atomic", st_tr=False, st_bk=48), dict(st_bk=24)),
    (dict(dq_mode="atomic", st_nsg=8, st_bk=16), {}),
    (dict(dq_mode="atomic", st_nsg=2, st_bk=8), {}),
    (dict(fwd="own"), {}),                                    # own forward, recompute backward
    (dict(fwd="own", dq_mode="atomic", fwd_tr=False, fwd_bk=32), dict(fwd_bk=24)),
    (dict(fwd="own", dq_mode="atomic", fwd_nsg=8, fwd_bk=8), {}),
    (dict(fwd="own", dq_mode="atomic", fwd_nsg=2, fwd_bk=48, dkv_nsg=8), dict(fwd_bk=16)),
])
@pytest.mark.parametrize("Hq,Hkv,d", [(4, 2, 128), (4, 4, 64)])
def test_variant_knobs(knobs, fp32, Hq, Hkv, d):
    for dt in (mx.float32, mx.bfloat16):
        kn = dict(knobs, **fp32) if dt == mx.float32 else knobs
        q, k, v, r = _inputs(1, Hq, Hkv, 200, d, dt, seed=1)
        scale = d ** -0.5
        with _config(dt, **kn):
            ours = _grads(_ours, q, k, v, r, scale)
        _check(ours, _grads(_sdpa, q, k, v, r, scale),
               tol=1e-5 if dt == mx.float32 else 2e-2, loss_rtol=1e-3)


@pytest.mark.parametrize("mode", list(MODES))
def test_variant_compile_and_cotangent_scale(mode):
    from arena.attention import attention

    q, k, v, r = _inputs(1, 4, 2, 128, 64, mx.float32, seed=2)
    scale = 0.1

    def loss(q, k, v):
        return 3.0 * (attention(q, k, v, scale) * r).sum()

    def ref(q, k, v):
        return 3.0 * (_sdpa(q, k, v, scale) * r).sum()

    with _config(mx.float32, **MODES[mode]):
        g1 = mx.compile(mx.grad(loss, argnums=(0, 1, 2)))(q, k, v)
        mx.eval(g1)
    g0 = mx.grad(ref, argnums=(0, 1, 2))(q, k, v)
    for a, b in zip(g1, g0):
        np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-4 * np.abs(np.array(b)).max())


@pytest.mark.parametrize("dt,atol", [(mx.float32, 1e-6), (mx.bfloat16, 1e-2)])
def test_own_forward_and_stats(dt, atol):
    from arena.attention import attention, attention_bwd, attention_fwd

    q, k, v, r = _inputs(1, 4, 2, 200, 64, dt, seed=4)
    scale = 64 ** -0.5
    with _config(dt, fwd="own", dq_mode="atomic"):
        o, L = attention_fwd(q, k, v, scale)
        np.testing.assert_allclose(np.array(attention(q, k, v, scale).astype(mx.float32)),
                                   np.array(o.astype(mx.float32)))
        *_, (L2, D) = attention_bwd(q, k, v, o, r, scale, return_stats=True, lse=L)   # row-dot D
        *_, (L3, D3) = attention_bwd(q, k, v, o, r, scale, return_stats=True)         # stats kernel
    np.testing.assert_allclose(np.array(o.astype(mx.float32)),
                               np.array(_sdpa(q, k, v, scale).astype(mx.float32)), atol=atol)
    qf, kf = q.astype(mx.float32), mx.repeat(k.astype(mx.float32), 2, axis=1)
    s = (qf @ kf.transpose(0, 1, 3, 2)) * scale
    T = q.shape[2]
    s = mx.where(mx.tril(mx.ones((T, T), dtype=mx.bool_)), s, -mx.inf)
    lse = np.array(mx.logsumexp(s, axis=-1))
    np.testing.assert_allclose(np.array(L) * np.log(2.0), lse, atol=1e-5)
    np.testing.assert_allclose(np.array(L3) * np.log(2.0), lse, atol=1e-5)
    dref = np.array((o.astype(mx.float32) * r.astype(mx.float32)).sum(-1))
    np.testing.assert_allclose(np.array(D), dref, atol=1e-4)
    np.testing.assert_allclose(np.array(D3), dref, atol=1e-4)


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("T", [1, 7, 9, 33])
def test_variant_tiny_and_odd_lengths(T, mode):
    q, k, v, r = _inputs(2, 6, 3, T, 64, mx.float32, seed=5)
    with _config(mx.float32, **MODES[mode]):
        ours = _grads(_ours, q, k, v, r, 0.125)
    _check(ours, _grads(_naive, q, k, v, r, 0.125), tol=1e-5, loss_rtol=1e-5)


def test_rejects_bad_knobs():
    from arena import attention as A

    q, k, v, r = _inputs(1, 4, 2, 64, 128, mx.bfloat16)
    for kn in (dict(dq_mode="bogus"), dict(fwd="bogus"), dict(dq_tr=3),
               dict(dq_mode="atomic", dkv_tr=True, dkv_kvtg=2, dkv_nsg=8, dkv_bq=32)):  # > 32 KiB
        with _config(mx.bfloat16, **kn), pytest.raises(ValueError):
            _grads(_ours, q, k, v, r, 0.1)
    with pytest.raises(ValueError):
        A.set_config(mx.bfloat16, not_a_knob=1)

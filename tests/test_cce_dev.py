"""arena.cce_dev (dev copy of arena.cce; cut cross-entropy: fused LM head + CE, Metal kernels) against MLX autodiff of
nn.losses.cross_entropy(h @ W.T, t).

Small sizes only (N * V <= ~1.2M): each case runs in milliseconds.
"""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

SIZES = [(64, 64, 1000), (300, 128, 4099), (300, 64, 1000), (64, 128, 4099)]  # (N, D, V); ragged blocks


def _inputs(N, D, V, dt, seed=0, wscale=0.2):
    mx.random.seed(seed)
    h = mx.random.normal((N, D)).astype(dt)
    W = (mx.random.normal((V, D)) * wscale).astype(dt)
    t = mx.random.randint(0, V, (N,)).astype(mx.int32)
    return h, W, t


def _ref_loss(h, W, t):
    return nn.losses.cross_entropy(h @ W.T, t).astype(mx.float32).mean()


def _grads(f, h, W, t, argnums=(0, 1), compile=False):
    vg = mx.value_and_grad(lambda h, W: f(h, W, t), argnums=argnums)
    if compile:
        vg = mx.compile(vg)
    loss, g = vg(h, W)
    if not isinstance(g, (list, tuple)):
        g = (g,)
    mx.eval(loss, g)
    return loss.item(), [np.array(x.astype(mx.float32)) for x in g]


def _errs(ours, ref):
    """Max abs error per gradient and the max |ref| it is relative to."""
    return [(float(np.abs(a - b).max()), float(np.abs(b).max())) for a, b in zip(ours[1], ref[1])]


def _check(ours, ref, tol, loss_rtol):
    (l1, g1), (l0, g0) = ours, ref
    np.testing.assert_allclose(l1, l0, rtol=loss_rtol, atol=loss_rtol)
    for a in g1:
        assert np.isfinite(a).all()
    for err, ref_max in _errs(ours, ref):
        assert err <= tol * max(ref_max, 1e-6), (err, ref_max)


@pytest.mark.parametrize("N,D,V", SIZES)
@pytest.mark.parametrize("head_grad", [True, False])
def test_fp32_matches_autodiff(N, D, V, head_grad):
    from arena.cce_dev import make_cce

    h, W, t = _inputs(N, D, V, mx.float32)
    argnums = (0, 1) if head_grad else 0
    ours = _grads(make_cce(head_grad=head_grad), h, W, t, argnums)
    ref = _grads(_ref_loss, h, W, t, argnums)
    _check(ours, ref, tol=1e-4, loss_rtol=1e-5)


@pytest.mark.parametrize("N,D,V", SIZES)
@pytest.mark.parametrize("head_grad", [True, False])
def test_bf16_matches_autodiff(N, D, V, head_grad):
    from arena.cce_dev import make_cce

    h, W, t = _inputs(N, D, V, mx.bfloat16)
    argnums = (0, 1) if head_grad else 0
    ours = _grads(make_cce(head_grad=head_grad), h, W, t, argnums)
    mlx_bf16 = _grads(_ref_loss, h, W, t, argnums)
    _check(ours, mlx_bf16, tol=3e-2, loss_rtol=1e-2)
    # Against the fp32 truth on the same (bf16-valued) inputs, ours should be no worse
    # than MLX's own bf16 autodiff (1.5x + a little slack), as in test_attention.py.
    truth = _grads(_ref_loss, h.astype(mx.float32), W.astype(mx.float32), t, argnums)
    np.testing.assert_allclose(ours[0], truth[0], rtol=1e-4)
    for (e_ours, m), (e_mlx, _) in zip(_errs(ours, truth), _errs(mlx_bf16, truth)):
        assert e_ours <= 1.5 * e_mlx + 1e-3 * m, (e_ours, e_mlx, m)


@pytest.mark.parametrize("dt,tol", [(mx.float32, 1e-4), (mx.bfloat16, 3e-2)])
@pytest.mark.parametrize("head_grad", [True, False])
def test_compiled_value_and_grad(dt, tol, head_grad):
    from arena.cce_dev import make_cce

    h, W, t = _inputs(300, 128, 4099, dt, seed=1)
    argnums = (0, 1) if head_grad else 0
    f = make_cce(head_grad=head_grad)
    ours = _grads(f, h, W, t, argnums, compile=True)
    _check(ours, _grads(_ref_loss, h, W, t, argnums), tol=tol, loss_rtol=1e-5 if dt == mx.float32 else 1e-2)
    eager = _grads(f, h, W, t, argnums)
    np.testing.assert_allclose(ours[0], eager[0], rtol=1e-6)
    for a, b in zip(ours[1], eager[1]):
        np.testing.assert_allclose(a, b, atol=1e-6 * max(np.abs(b).max(), 1e-6))


def test_frozen_head_returns_zero_dW():
    from arena.cce_dev import make_cce

    h, W, t = _inputs(64, 64, 1000, mx.float32, seed=2)
    _, (dh, dW) = mx.value_and_grad(lambda h, W: make_cce(head_grad=False)(h, W, t), argnums=(0, 1))(h, W)
    assert not np.array(dW).any()


@pytest.mark.parametrize("knobs", [
    dict(bwd="atomic"),
    dict(fwd_splits=1, dh_splits=1, dw_slots=1),
    dict(fwd_splits=7, dh_splits=5, dw_slots=3),
    dict(fwd_wm=1, fwd_wn=4, fwd_tm=2, fwd_tn=2, dh_wm=4, dh_wn=1, dh_tm=2, dh_tn=4, dh_tnd=2,
         dw_wm=1, dw_wn=2, dw_tm=8, dw_tn=2, dw_tnd=8),
    dict(fwd_bk=8, dh_bk=8, dw_bk=8, bwd="atomic", dh_tnd=1, dh_splits=3),
    dict(fwd_tm=1, fwd_tn=1, dh_tm=1, dh_tn=1, dw_tm=1, dw_tn=1, dh_tnd=1, dw_tnd=1),
    dict(filter_eps=1e-30),
    dict(filter_eps=1e-30, bwd="atomic"),
    # register-accumulator ("acc") kernels vs the tile kernels, and their tiles / layouts
    dict(fwd_impl="tile", dh_impl="tile", dw_impl="tile"),
    dict(fwd_impl="tile"),
    dict(fwd_impl="tile", dw_impl="tile"),
    dict(dw_impl="tile"),
    dict(afw_splits=1, adh_splits=1, fwd_impl="tile"),
    dict(afw_splits=5, adh_splits=3),
    dict(afw_wm=1, afw_wn=4, afw_tm=2, afw_tn=1, afw_bk=8, afw_pwm=2,
         adw_wm=4, adw_wn=1, adw_tm=1, adw_tn=4, adw_bk=8, adw_pwm=4),
    dict(fwd_impl="tile", adh_wm=2, adh_wn=2, adh_tm=4, adh_tn=1, adh_bk=16, adh_pwm=1,
         adw_wm=1, adw_wn=8, adw_tm=1, adw_tn=1),
])
@pytest.mark.parametrize("dt,tol", [(mx.float32, 1e-4), (mx.bfloat16, 3e-2)])
def test_knobs(knobs, dt, tol):
    from arena.cce_dev import make_cce

    h, W, t = _inputs(300, 64, 1000, dt, seed=3)
    for head_grad in (True, False):
        argnums = (0, 1) if head_grad else 0
        ours = _grads(make_cce(head_grad=head_grad, **knobs), h, W, t, argnums)
        _check(ours, _grads(_ref_loss, h, W, t, argnums), tol=tol, loss_rtol=1e-5 if dt == mx.float32 else 1e-2)


def test_gradient_filtering():
    from arena.cce_dev import make_cce

    # (1) Vocab blocks 2.. get logits around -100 (p ~ 1e-44): skipping them is exact.
    h, W, t = _inputs(300, 64, 4099, mx.float32, seed=4)
    h = mx.abs(h)
    W = mx.concatenate([W[:128], -2.0 * mx.ones((4099 - 128, 64))])
    t = t % 128
    ref = _grads(_ref_loss, h, W, t)
    for bwd in ("split", "atomic"):
        _check(_grads(make_cce(filter_eps=2.0 ** -12, bwd=bwd), h, W, t), ref, tol=1e-4, loss_rtol=1e-5)

    # (2) Peaky random logits, confident targets: some tiles skipped, gradients stay close.
    h, W, t = _inputs(300, 64, 4099, mx.float32, seed=4, wscale=3.0)
    t = mx.argmax(h @ W.T, axis=-1).astype(mx.int32)
    ref = _grads(_ref_loss, h, W, t)
    for bwd in ("split", "atomic"):
        ours = _grads(make_cce(filter_eps=2.0 ** -12, bwd=bwd), h, W, t)
        np.testing.assert_allclose(ours[0], ref[0], rtol=1e-5)
        for err, m in _errs(ours, ref):
            assert err <= 1e-2 * m, (bwd, err, m)
        # A huge eps drops real gradient: proves the skip path is live.
        coarse = _grads(make_cce(filter_eps=0.5, bwd=bwd), h, W, t)
        assert max(e / m for e, m in _errs(coarse, ref)) > 1e-2


def test_reduction_none_with_mask_and_cotangent():
    from arena.cce_dev import make_cce

    h, W, t = _inputs(300, 128, 4099, mx.float32, seed=5)
    mask = (mx.arange(300) % 3 != 0).astype(mx.float32)
    f = make_cce(reduction="none")

    def ours(h, W, t):
        return 2.5 * (f(h, W, t) * mask).sum() / mask.sum()

    def ref(h, W, t):
        return 2.5 * (nn.losses.cross_entropy(h @ W.T, t) * mask).sum() / mask.sum()

    _check(_grads(ours, h, W, t, compile=True), _grads(ref, h, W, t), tol=1e-4, loss_rtol=1e-5)


def test_forward_stats():
    from arena.cce_dev import cce_forward

    h, W, t = _inputs(300, 128, 4099, mx.float32, seed=6)
    lse, tl = cce_forward(h, W, t)
    logits = h @ W.T
    np.testing.assert_allclose(np.array(lse), np.array(mx.logsumexp(logits, axis=-1)), rtol=1e-5)
    np.testing.assert_allclose(np.array(tl), np.array(mx.take_along_axis(logits, t[:, None], -1)[:, 0]),
                               rtol=1e-5, atol=1e-5)


def test_rejects_bad_config():
    from arena.cce_dev import make_cce

    h, W, t = _inputs(64, 64, 1000, mx.float32)
    with pytest.raises(ValueError):
        make_cce(not_a_knob=1)
    with pytest.raises(ValueError):
        make_cce(fwd_bk=48, fwd_impl="tile")(h, W, t)        # D=64 not a multiple of 48
    with pytest.raises(ValueError):
        make_cce(afw_bk=48)(h, W, t)
    with pytest.raises(ValueError):  # 128 x 128 fp32 dh tile: > 32 KiB of threadgroup memory
        mx.grad(lambda h: make_cce(dh_tm=8, dh_tn=8, fwd_impl="tile", dh_impl="tile")(h, W, t))(h)
    with pytest.raises(ValueError):  # acc forward: P [32, 512] fp32 > 32 KiB
        make_cce(afw_tn=4)(h, W, t)
    with pytest.raises(ValueError):  # acc dW: O [8, 64] has no layout over 16 simdgroups (D=64)
        mx.grad(lambda W: make_cce(adw_wm=1, adw_wn=16, adw_tm=1, adw_tn=1)(h, W, t))(W)
    with pytest.raises(ValueError):
        make_cce(fwd_impl="fast")(h, W, t)

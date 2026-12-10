"""arena.fused.linear_cross_entropy against MLX autodiff of the naive loss."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")


def _naive(h, W, t):
    return nn.losses.cross_entropy((h @ W.T).astype(mx.float32), t).mean()


@pytest.mark.parametrize("dtype,tol", [("float32", 1e-4), ("bfloat16", 3e-2)])
@pytest.mark.parametrize("N", [512, 300])  # 300: ragged last chunk
def test_fused_lce_matches_autodiff(dtype, tol, N):
    from arena.fused import make_linear_cross_entropy

    mx.random.seed(0)
    D, V = 128, 1024
    dt = getattr(mx, dtype)
    h = (mx.random.normal((N, D)) * 0.5).astype(dt)
    W = (mx.random.normal((V, D)) * 0.05).astype(dt)
    t = mx.random.randint(0, V, (N,))
    lce = make_linear_cross_entropy(chunk=128)
    # scale by 3 so the cotangent path (not just cotangent = 1) is checked
    f_ours = mx.value_and_grad(lambda h, W: 3 * lce(h, W, t), argnums=(0, 1))
    f_ref = mx.value_and_grad(lambda h, W: 3 * _naive(h.astype(mx.float32), W.astype(mx.float32), t), argnums=(0, 1))
    (l1, (dh1, dW1)), (l0, (dh0, dW0)) = f_ours(h, W), f_ref(h, W)
    assert dh1.dtype == dt and dW1.dtype == dt
    np.testing.assert_allclose(l1.item(), l0.item(), rtol=1e-4 if dtype == "float32" else 1e-2)
    for a, b in ((dh1, dh0), (dW1, dW0)):
        a, b = np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))
        assert np.abs(a - b).max() <= tol * np.abs(b).max(), (np.abs(a - b).max(), np.abs(b).max())


def test_fused_lce_frozen_head():
    from arena.fused import make_linear_cross_entropy

    mx.random.seed(1)
    N, D, V = 256, 128, 1024
    h = mx.random.normal((N, D)) * 0.5
    W = mx.random.normal((V, D)) * 0.05
    t = mx.random.randint(0, V, (N,))
    lce = make_linear_cross_entropy(chunk=64, W=W)
    l1, dh1 = mx.value_and_grad(lambda h: lce(h, t))(h)
    l0, dh0 = mx.value_and_grad(lambda h: _naive(h, W, t))(h)
    np.testing.assert_allclose(l1.item(), l0.item(), rtol=1e-4)
    assert np.abs(np.array(dh1) - np.array(dh0)).max() <= 1e-4 * np.abs(np.array(dh0)).max()

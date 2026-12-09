"""Sanity checks of the numpy references themselves (run anywhere)."""

import numpy as np
import pytest

from arena import kernels as K


def _fd_grad(f, x, eps=1e-3):
    """Central finite differences of scalar f wrt every element of x (float64)."""
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f(x)
        x[i] = old - eps
        fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def test_softmax_bwd_matches_finite_differences():
    r = np.random.default_rng(0)
    x = r.standard_normal((3, 7))
    dy = r.standard_normal((3, 7))
    sm = lambda x: np.exp(x - x.max(-1, keepdims=True)) / np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True)
    num = _fd_grad(lambda x: float(np.sum(sm(x) * dy)), x.copy())
    ana = K.softmax_bwd_ref(sm(x), dy)
    np.testing.assert_allclose(ana, num, rtol=1e-4, atol=1e-6)


def test_rmsnorm_bwd_matches_finite_differences():
    r = np.random.default_rng(1)
    x = r.standard_normal((4, 6))
    w = 1 + 0.1 * r.standard_normal(6)
    dy = r.standard_normal((4, 6))

    def fwd(x, w):
        return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + K.EPS) * w

    num_dx = _fd_grad(lambda xx: float(np.sum(fwd(xx, w) * dy)), x.copy())
    num_dw = _fd_grad(lambda ww: float(np.sum(fwd(x, ww) * dy)), w.copy())
    out = K.rmsnorm_bwd_ref(x, w, dy)
    np.testing.assert_allclose(out["dx"], num_dx, rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(out["dw"], num_dw, rtol=1e-3, atol=1e-5)


def test_cross_entropy_matches_finite_differences():
    r = np.random.default_rng(2)
    logits = r.standard_normal((5, 11))
    t = r.integers(0, 11, 5)

    def loss(l):
        m = l.max(-1, keepdims=True)
        lse = np.log(np.exp(l - m).sum(-1)) + m[:, 0]
        return float(np.mean(lse - l[np.arange(5), t]))

    out = K.cross_entropy_ref(logits, t)
    assert abs(float(out["loss"]) - loss(logits)) < 1e-5
    np.testing.assert_allclose(out["dlogits"], _fd_grad(loss, logits.copy()), rtol=1e-3, atol=1e-6)


def test_adamw_matches_hand_unrolled_step():
    h = K.ADAM
    p, g, m, v = 0.5, -0.2, 0.01, 0.003
    # hand-unrolled PyTorch AdamW (decoupled weight decay, bias correction)
    p1 = p * (1 - h["lr"] * h["wd"])
    m1 = 0.9 * m + 0.1 * g
    v1 = 0.999 * v + 0.001 * g * g
    mhat = m1 / (1 - 0.9 ** 10)
    vhat = v1 / (1 - 0.999 ** 10)
    p1 = p1 - h["lr"] * mhat / (vhat ** 0.5 + h["eps"])
    out = K.adamw_ref(*(np.array([a], np.float32) for a in (p, g, m, v)), **h)
    np.testing.assert_allclose([out["p"][0], out["m"][0], out["v"][0]], [p1, m1, v1], rtol=1e-6)


def test_adamw_matches_torch_optimizer():
    torch = pytest.importorskip("torch")
    spec = K.REGISTRY["adamw_step"]
    i = spec.inputs("quick")
    p = torch.tensor(i["p"], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.AdamW([p], lr=K.ADAM["lr"], betas=(K.ADAM["beta1"], K.ADAM["beta2"]),
                            eps=K.ADAM["eps"], weight_decay=K.ADAM["wd"])
    p.grad = torch.tensor(i["g"], dtype=torch.float64)
    opt.step()  # creates state at step 1; overwrite to emulate step 10
    st = opt.state[p]
    with torch.no_grad():
        p.copy_(torch.tensor(i["p"], dtype=torch.float64))
    st["exp_avg"] = torch.tensor(i["m"], dtype=torch.float64)
    st["exp_avg_sq"] = torch.tensor(i["v"], dtype=torch.float64)
    st["step"] = torch.tensor(float(K.ADAM["step"] - 1))
    opt.step()
    ref = spec.reference(i, spec.configs["quick"])
    np.testing.assert_allclose(p.detach().numpy(), ref["p"], rtol=1e-5, atol=1e-7)


def test_q4_pack_unpack_roundtrip():
    r = np.random.default_rng(3)
    q = r.integers(0, 16, size=(4, 128), dtype=np.uint8)
    wq = K.q4_pack(q)
    assert wq.dtype == np.uint32 and wq.shape == (4, 16)
    np.testing.assert_array_equal(K.q4_unpack(wq), q)
    # element 0 is the low nibble of word 0
    assert (wq[0, 0] & 0xF) == q[0, 0] and ((wq[0, 0] >> 28) & 0xF) == q[0, 7]


def test_q4_matches_mlx_dequantize():
    mx = pytest.importorskip("mlx.core")
    i = K.REGISTRY["q4_gemv"].inputs("quick")
    ours = K.q4_dequant(i["wq"], i["scales"], i["biases"])
    theirs = mx.dequantize(mx.array(i["wq"]), mx.array(i["scales"]), mx.array(i["biases"]),
                           group_size=K.Q4_GROUP, bits=4)
    np.testing.assert_allclose(ours, np.array(theirs.astype(mx.float32)), rtol=1e-3, atol=1e-3)


def test_q4_matches_mlx_quantize_packing():
    """Quantize with MLX, unpack with our convention, and compare to MLX's dequantize."""
    mx = pytest.importorskip("mlx.core")
    w = mx.random.normal((8, 256), key=mx.random.key(0))
    wq, s, b = mx.quantize(w, group_size=K.Q4_GROUP, bits=4)
    ours = K.q4_dequant(np.array(wq), np.array(s), np.array(b))
    theirs = np.array(mx.dequantize(wq, s, b, group_size=K.Q4_GROUP, bits=4))
    np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", list(K.REGISTRY))
def test_spec_is_well_formed(name):
    spec = K.REGISTRY[name]
    assert "quick" in spec.configs
    for cfg_name, cfg in spec.configs.items():
        assert spec.flops(cfg) > 0 and spec.bytes(cfg) > 0
    i = spec.inputs("quick", seed=0)
    j = spec.inputs("quick", seed=0)
    for k in i:
        np.testing.assert_array_equal(i[k], j[k])  # seeded
    out = spec.reference(i, spec.configs["quick"])
    assert set(out) == set(spec.outputs)
    for v in out.values():
        assert np.all(np.isfinite(v))

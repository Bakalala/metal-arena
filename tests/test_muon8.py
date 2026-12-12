"""arena/muon8.py: Muon with 8-bit momentum. CPU only (GPU timing queues may be running)."""

import math

import mlx.core as mx

_PREV_DEVICE = mx.default_device()
mx.set_default_device(mx.cpu)

import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
import pytest  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from arena.big_ft import TINY, LayerwiseTrainer, build_model, ce_loss  # noqa: E402
from arena.muon8 import Muon8bit, newton_schulz5, ns_flops  # noqa: E402

mx.set_default_device(_PREV_DEVICE)
V = TINY["vocab_size"]


@pytest.fixture(autouse=True, scope="module")
def _cpu_only():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def flat(tree):
    return dict(tree_flatten(tree))


def max_rel(a, b):
    return mx.abs(a - b).max().item() / max(mx.abs(b).max().item(), 1e-30)


class Mats(nn.Module):
    def __init__(self, shapes, seed=0):
        super().__init__()
        mx.random.seed(seed)
        self.ws = [mx.random.normal(s) * 0.05 for s in shapes]


SHAPES = [(64, 32), (32, 96), (48, 48)]


def grads_for(model, seed):
    mx.random.seed(seed)
    return {"ws": [mx.random.normal(w.shape) for w in model.ws]}


def test_newton_schulz_matches_mlx():
    X = mx.random.normal((40, 72), key=mx.random.key(1))
    ref = optim.Muon(1e-2)._zeropower_via_newtonschulz5(X, 5)
    assert mx.array_equal(newton_schulz5(X, 5), ref)
    ref_t = optim.Muon(1e-2)._zeropower_via_newtonschulz5(X.T, 5)
    assert mx.array_equal(newton_schulz5(X.T, 5), ref_t)


def test_newton_schulz_is_nearly_orthogonal():
    X = mx.random.normal((64, 128), key=mx.random.key(2))
    s = mx.linalg.svd(newton_schulz5(X, 5), compute_uv=False)
    # the quintic is tuned for speed, not exactness: singular values land near 1
    assert 0.5 < s.min().item() and s.max().item() < 1.3


@pytest.mark.parametrize("compile", [False, True])
def test_fp32_state_equals_mlx_muon(compile):
    a, b = Mats(SHAPES), Mats(SHAPES)
    ours = Muon8bit(1e-2, state_format="fp32", scale="mlx", weight_decay=0.0, compile=compile)
    ref = optim.Muon(1e-2, weight_decay=0.0)
    for s in range(4):
        g = grads_for(a, s)
        ours.update(a, g)
        ref.update(b, g)
        mx.eval(a.parameters(), b.parameters())
    for k, v in flat(b.parameters()).items():
        assert max_rel(flat(a.parameters())[k], v) < 1e-6, k


def test_non_nesterov_equals_mlx_muon():
    a, b = Mats(SHAPES), Mats(SHAPES)
    ours = Muon8bit(1e-2, state_format="fp32", scale="mlx", nesterov=False, compile=False)
    ref = optim.Muon(1e-2, weight_decay=0.0, nesterov=False)
    for s in range(3):
        g = grads_for(a, s)
        ours.update(a, g)
        ref.update(b, g)
    for k, v in flat(b.parameters()).items():
        assert max_rel(flat(a.parameters())[k], v) < 1e-6, k


@pytest.mark.parametrize("fmt,bound", [("int8_linear", 0.5 / 127), ("int8_log", 0.05)])
def test_8bit_momentum_tracks_fp32(fmt, bound):
    q, f = Mats(SHAPES), Mats(SHAPES)
    oq = Muon8bit(1e-2, state_format=fmt, compile=False)
    of = Muon8bit(1e-2, state_format="fp32", compile=False)
    for s in range(3):
        g = grads_for(q, s)
        oq.update(q, g)
        of.update(f, g)
    # one more step from identical weights: the stored momentum differs only by its code
    for i, w in enumerate(q.ws):
        m_q = oq.codec.decode(oq.state["ws"][i]["mq"], oq.state["ws"][i]["ms"], w.shape)
        m_f = of.state["ws"][i]["m"]
        # linear: |err| <= blockmax / (2*127) per element; log: relative step of 1e4^(1/126)
        assert (mx.abs(m_q - m_f).max() / mx.abs(m_f).max()).item() < bound + 0.02


def test_int8_state_is_one_byte_per_element():
    m = Mats([(256, 128)])
    o = Muon8bit(1e-2)
    o.init(m.trainable_parameters())
    n = 256 * 128
    per_param = sum(v.nbytes for v in o.state["ws"][0].values())
    assert per_param == n + 4 * (n // 64)  # int8 codes + one fp32 scale per 64


def test_match_adam_scale_gives_update_rms_near_0p2_lr():
    m = Mats([(96, 160)])
    w0 = m.ws[0]
    o = Muon8bit(1e-3, scale="match_adam", state_format="fp32", compile=False)
    o.update(m, grads_for(m, 0))
    rms = mx.sqrt(mx.mean(mx.square(m.ws[0] - w0))).item() / 1e-3
    assert 0.1 < rms < 0.3


def test_vectors_get_adamw_with_fp32_state():
    class V1(nn.Module):
        def __init__(self):
            super().__init__()
            self.b = mx.random.normal((37,), key=mx.random.key(3))

    a, b = V1(), V1()
    b.b = mx.array(a.b)
    ours = Muon8bit(1e-2, compile=False)
    ref = optim.Adam(1e-2, bias_correction=True)
    for s in range(3):
        g = {"b": mx.random.normal((37,), key=mx.random.key(10 + s))}
        ours.update(a, g)
        ref.update(b, g)
    assert max_rel(a.b, b.b) < 1e-6


def test_decoupled_weight_decay():
    a, b = Mats(SHAPES), Mats(SHAPES)
    o_wd = Muon8bit(1e-2, state_format="fp32", weight_decay=0.1, compile=False)
    o = Muon8bit(1e-2, state_format="fp32", weight_decay=0.0, compile=False)
    w0 = [mx.array(w) for w in a.ws]
    g = grads_for(a, 0)
    o_wd.update(a, g)
    o.update(b, g)
    for w, w_nd, w_0 in zip(a.ws, b.ws, w0):
        assert max_rel(w, w_nd - 1e-2 * 0.1 * w_0) < 1e-5


def test_layerwise_trainer_equals_whole_model_update():
    """Muon is per-tensor, so per-group optimizers in the layer-wise backward must give the
    same update as one optimizer over the whole model's gradients."""
    cfgd = dict(TINY, tie_word_embeddings=True, num_hidden_layers=3)
    mx.random.seed(0)
    x = mx.random.randint(0, V, (2, 17))
    inputs, targets = x[:, :-1], x[:, 1:]

    def ref_loss(model, inputs, targets):
        h = model.model(inputs)
        return ce_loss(h.reshape(-1, h.shape[-1]), model.model.embed_tokens.weight, targets.reshape(-1))

    a = build_model(cfgd, mx.float32)
    b = build_model(cfgd, mx.float32)
    make = lambda: Muon8bit(1e-2, state_format="fp32", compile=False)  # noqa: E731
    tr = LayerwiseTrainer(a, make, compile=False)
    ob = make()
    for _ in range(2):
        tr.step(inputs, targets)
        _, g = nn.value_and_grad(b, ref_loss)(b, inputs, targets)
        ob.update(b, g)
        mx.eval(a.parameters(), b.parameters())
    pa, pb = flat(a.parameters()), flat(b.parameters())
    for k in pb:
        assert max_rel(pa[k], pb[k]) < 1e-4, k


def test_ns_flops_arithmetic():
    assert ns_flops((2048, 6144)) == 5 * (4 * 2048 * 2048 * 6144 + 2 * 2048 ** 3)
    assert ns_flops((6144, 2048)) == ns_flops((2048, 6144))
    assert math.isclose(ns_flops((10, 10), steps=1), 6 * 1000)


def test_muon_factory_groups():
    from arena.big_ft import Adam8bit, muon_factory
    cfgd = dict(TINY, tie_word_embeddings=True, num_hidden_layers=2)
    m = build_model(cfgd, mx.float32)
    tr = LayerwiseTrainer(m, muon_factory(1e-3, "int8_linear", compile=False), compile=False)
    assert isinstance(tr.opts["model.embed_tokens"], Adam8bit)
    assert all(isinstance(tr.opts[k], Muon8bit) for k in tr.opts if k != "model.embed_tokens")
    mx.random.seed(0)
    x = mx.random.randint(0, V, (2, 17))
    l0 = tr.step(x[:, :-1], x[:, 1:])["loss"]
    for _ in range(4):
        out = tr.step(x[:, :-1], x[:, 1:])
    assert float(out["loss"]) < float(l0)

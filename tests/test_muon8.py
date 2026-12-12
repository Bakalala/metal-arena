"""arena/muon8.py: Muon with 8-bit momentum. CPU only (GPU timing queues may be running)."""

import math

import mlx.core as mx

_PREV_DEVICE = mx.default_device()
mx.set_default_device(mx.cpu)

import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
import pytest  # noqa: E402
from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402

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


# ---------------------------------------------------------------------------
# 4-bit momentum (state_format "int4_linear" / "int4_log")
# ---------------------------------------------------------------------------

def test_pack4_roundtrip_and_zero_byte():
    from arena.muon8 import pack4, unpack4
    codes = mx.array([list(range(-7, 8)) + [0]] * 3, mx.int8)  # every code, 16 per row
    packed = pack4(codes)
    assert packed.dtype == mx.uint8 and packed.shape == (3, 8)
    assert mx.array_equal(unpack4(packed), codes).item()
    # element 2i -> low nibble, 2i+1 -> high nibble; sign-magnitude
    assert pack4(mx.array([[3, -2]], mx.int8)).item() == 3 | ((8 | 2) << 4)
    assert mx.array_equal(unpack4(mx.zeros((2, 4), mx.uint8)), mx.zeros((2, 8), mx.int8)).item()


@pytest.mark.parametrize("shape,block", [((256, 128), 128), ((37, 29), 128), ((3, 7), 128), ((100, 130), 64)])
def test_int4_state_bytes_per_param(shape, block):
    m = Mats([shape])
    o = Muon8bit(1e-2, state_format="int4_linear", block=block)
    o.init(m.trainable_parameters())
    n = math.prod(shape)
    nb = -(-n // block)
    st = o.state["ws"][0]
    assert st["mq"].dtype == mx.uint8 and st["mq"].shape == (nb, block // 2)
    assert sum(v.nbytes for v in st.values()) == nb * block // 2 + 4 * nb  # half a byte + fp32 scale per block
    if n % block == 0:  # 0.5 + 4/128 = 0.53125 B/param at the default block
        assert sum(v.nbytes for v in st.values()) == n * (0.5 + 4 / block)


def test_int4_defaults_and_int8_unchanged():
    assert Muon8bit(1e-2, state_format="int4_linear").codec.block == 128
    assert Muon8bit(1e-2, state_format="int4_linear").codec.K == 7
    assert math.isclose(Muon8bit(1e-2, state_format="int4_log").codec.R, math.log(10.0))
    c8 = Muon8bit(1e-2).codec
    assert (c8.block, c8.K, c8.R, c8.qdtype) == (64, 127, None, mx.int8)
    c8l = Muon8bit(1e-2, state_format="int8_log").codec
    assert (c8l.block, c8l.K) == (64, 127) and math.isclose(c8l.R, math.log(1e4))
    with pytest.raises(ValueError):
        Muon8bit(1e-2, state_format="int4_linear", block=63)


def test_int4_log_levels():
    c = Muon8bit(1e-2, state_format="int4_log", log_range=10.0).codec
    lev = c._level(mx.arange(8).astype(mx.float32))
    want = [0.0] + [10.0 ** (-(7 - k) / 6) for k in range(1, 8)]
    assert all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(lev.tolist(), want))


def test_int4_linear_one_encode_error_bound():
    """One encode/decode: |error| <= blockmax / (2 * 7) per element (nearest of 15 levels)."""
    o = Muon8bit(1e-2, state_format="int4_linear")
    x = mx.random.normal((37, 29), key=mx.random.key(5)) * (10.0 ** mx.random.uniform(-3, 0, (37, 29), key=mx.random.key(6)))
    q, s = o.encode_momentum(x)
    err = mx.abs(o.decode_momentum({"mq": q, "ms": s}, x.shape) - x)
    bmax = mx.repeat(s, o.codec.block)[: x.size].reshape(x.shape)
    assert mx.all(err <= bmax / 14 * (1 + 1e-6)).item()


@pytest.mark.parametrize("fmt", ["int4_linear", "int4_log"])
def test_int4_momentum_tracks_fp32(fmt):
    """Stored 4-bit momentum vs the fp32 one, same gradients.
    Hard bound (linear): each re-encode errs by <= blockmax_t / 14, and an old error decays by mu
    per step, so |m_q - m_f| <= sum_t mu^(T-t) * max|m_t| / 14 elementwise.
    Statistical (both): after 20 steps of Gaussian gradients the relative norm error stays
    < 0.5 and the cosine > 0.9 (measured 0.31-0.33 / 0.95; int8_linear: 0.016-0.017 / 1.00)."""
    shapes = [(64, 32), (37, 29), (128, 128)]
    q, f = Mats(shapes), Mats(shapes)
    oq = Muon8bit(1e-2, state_format=fmt, compile=False)
    of = Muon8bit(1e-2, state_format="fp32", compile=False)
    mu = oq.momentum
    bound = [0.0] * len(shapes)
    for s in range(20):
        g = grads_for(q, s)
        prev = [oq.decode_momentum(oq.state["ws"][i], w.shape) if s else mx.zeros(w.shape)
                for i, w in enumerate(q.ws)]
        oq.update(q, g)
        of.update(f, g)
        for i in range(len(shapes)):
            m_pre = mu * prev[i] + (1 - mu) * g["ws"][i]
            bound[i] = mu * bound[i] + mx.abs(m_pre).max().item() / 14
            if fmt == "int4_linear":
                m_q = oq.decode_momentum(oq.state["ws"][i], shapes[i])
                assert mx.abs(m_q - of.state["ws"][i]["m"]).max().item() <= bound[i] * (1 + 1e-4) + 1e-7
    for i, w in enumerate(q.ws):
        m_q = oq.decode_momentum(oq.state["ws"][i], w.shape)
        m_f = of.state["ws"][i]["m"]
        rel = (mx.linalg.norm(m_q - m_f) / mx.linalg.norm(m_f)).item()
        cos = (mx.sum(m_q * m_f) / (mx.linalg.norm(m_q) * mx.linalg.norm(m_f))).item()
        assert rel < 0.5 and cos > 0.9, (fmt, i, rel, cos)


def test_int4_python_path_matches_manual_math():
    """The Python path's 4-bit step = decode -> fp32 EMA -> encode -> pack, op for op."""
    from arena.muon8 import pack4, unpack4
    m = Mats([(37, 29)])
    o = Muon8bit(1e-2, state_format="int4_linear", compile=False)
    g = grads_for(m, 0)
    o.update(m, g)
    g2 = grads_for(m, 1)
    st = o.state["ws"][0]
    m_prev = o.codec.decode(unpack4(st["mq"]), st["ms"], (37, 29))
    want_q, want_s = o.codec.encode(o.momentum * m_prev + (1 - o.momentum) * g2["ws"][0])
    o.update(m, g2)
    assert mx.array_equal(o.state["ws"][0]["mq"], pack4(want_q)).item()
    assert mx.array_equal(o.state["ws"][0]["ms"], want_s).item()


def test_muon_factory_int4_trains():
    from arena.big_ft import Adam8bit, muon_factory
    cfgd = dict(TINY, tie_word_embeddings=True, num_hidden_layers=2)
    m = build_model(cfgd, mx.float32)
    tr = LayerwiseTrainer(m, muon_factory(1e-3, "int4_linear", compile=False), compile=False)
    assert isinstance(tr.opts["model.embed_tokens"], Adam8bit)
    assert tr.opts["model.layers.0"].state_format == "int4_linear"
    mx.random.seed(0)
    x = mx.random.randint(0, V, (2, 17))
    l0 = tr.step(x[:, :-1], x[:, 1:])["loss"]
    for _ in range(4):
        out = tr.step(x[:, :-1], x[:, 1:])
    assert float(out["loss"]) < float(l0)


@pytest.mark.parametrize("fmt,bits", [("int8_linear", 8), ("int4_linear", 4)])
def test_muon_state_arithmetic_matches_allocated(fmt, bits):
    from arena.big_ft import muon_factory, muon_state_arithmetic
    cfgd = dict(TINY, tie_word_embeddings=True, num_hidden_layers=2, hidden_size=128, head_dim=32)
    tr = LayerwiseTrainer(build_model(cfgd, mx.float32), muon_factory(1e-3, fmt, compile=False), compile=False)
    x = mx.random.randint(0, V, (1, 9), key=mx.random.key(0))
    tr.step(x[:, :-1], x[:, 1:])
    assert tr.state_nbytes() == muon_state_arithmetic(cfgd, bits)["total"]


# ---------------------------------------------------------------------------
# update_inplace (one matrix at a time) == update (one graph per group)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", ["int8_linear", "int4_linear", "fp32"])
@pytest.mark.parametrize("wd", [0.0, 0.1])
@pytest.mark.parametrize("pipeline", [0, 1, 3])
def test_update_inplace_equals_update(fmt, wd, pipeline):
    """Muon8bit.update_inplace: weights and state bitwise equal to update() over 4 steps
    (matrices of several shapes plus a vector, which goes to AdamW)."""
    shapes = [(48, 32), (32, 80), (17, 9), (64,)]
    mods = [Mats(shapes, seed=1) for _ in range(2)]
    opts = [Muon8bit(1e-2, state_format=fmt, weight_decay=wd, pipeline=pipeline) for _ in range(2)]
    mx.random.seed(5)
    for _ in range(4):
        g = {k: mx.random.normal(v.shape) for k, v in flat(mods[0].parameters()).items()}
        opts[0].update(mods[0], tree_unflatten(list(g.items())))
        opts[1].update_inplace(mods[1], tree_unflatten(list(g.items())))
        mx.eval(mods[0].parameters(), mods[1].parameters(), opts[0].state, opts[1].state)
    p0, p1 = flat(mods[0].parameters()), flat(mods[1].parameters())
    for k in p0:
        assert mx.array_equal(p0[k], p1[k]).item(), k
    s0, s1 = flat(opts[0].state), flat(opts[1].state)
    assert s0.keys() == s1.keys()
    for k in s0:
        assert mx.array_equal(s0[k], s1[k]).item(), k


def test_update_inplace_rejects_partial_gradients():
    m = Mats([(8, 8), (4, 8)])
    g = {k: mx.zeros(v.shape) for k, v in list(flat(m.parameters()).items())[:1]}
    with pytest.raises(ValueError):
        Muon8bit(1e-2).update_inplace(m, tree_unflatten(list(g.items())))


@pytest.mark.parametrize("fmt", ["int8_linear", "int4_linear"])
def test_trainer_muon_inplace_equals_update(fmt):
    """LayerwiseTrainer.step with muon_factory(inplace=True) (per-matrix updates, the norm
    evaluated before each group's update) vs inplace=False: identical weights, optimizer
    state, losses and grad norms over 3 steps (CPU: the backward is deterministic)."""
    from arena.big_ft import muon_factory
    out = {}
    for inplace in (False, True):
        model = build_model(TINY, mx.float32, seed=2)
        tr = LayerwiseTrainer(model, muon_factory(3e-3, fmt, inplace=inplace), compile=True)
        mx.random.seed(7)
        logs = []
        for _ in range(3):
            x = mx.random.randint(0, V, (2, 17))
            logs.append(tr.step(x[:, :-1], x[:, 1:]))
        out[inplace] = (flat(model.parameters()), {k: flat(o.state) for k, o in tr.opts.items()}, logs)
    (p0, s0, l0), (p1, s1, l1) = out[False], out[True]
    assert l0 == l1
    for k in p0:
        assert mx.array_equal(p0[k], p1[k]).item(), k
    for grp in s0:
        for k in s0[grp]:
            assert mx.array_equal(s0[grp][k], s1[grp][k]).item(), (grp, k)

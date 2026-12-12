"""arena/muon8_metal.py on the GPU: Muon8bit's fused 8-bit momentum kernel against the
Python path (decode -> _muon_fn -> encode), bitwise: the Newton-Schulz input u, the new
codes and scales, and the weights after several steps; and the trainer
(big_ft.muon_factory) with it. Skips itself without a Metal GPU."""
import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten, tree_unflatten

if not mx.metal.is_available():
    pytest.skip("needs a Metal GPU (custom Metal kernel)", allow_module_level=True)

from arena.big_ft import TINY, Adam8bit, LayerwiseTrainer, build_model, muon_factory  # noqa: E402
from arena.muon8 import Muon8bit  # noqa: E402
from arena.muon8_metal import muon8_momentum  # noqa: E402


@pytest.fixture(autouse=True)
def _gpu():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _grad(shape, dtype, seed):
    k1, k2 = mx.random.split(mx.random.key(seed))
    g = mx.random.normal(shape, key=k1) * (10.0 ** mx.random.uniform(-6, 0, shape, key=k2))
    return g.astype(dtype)


def _python_u(codec, g, mq, ms, mu, nesterov):
    """The Python path's pre-Newton-Schulz math, op for op as Muon8bit._muon_fn (eager)."""
    m_prev = codec.decode(mq, ms, g.shape)
    gf = g.astype(mx.float32)
    m = mu * m_prev
    m = m + (1 - mu) * gf
    u = gf * (1 - mu) + m * mu if nesterov else m
    mq2, ms2 = codec.encode(m)
    return u.astype(g.dtype), mq2, ms2


# (37, 29), (100, 130), (3, 7): sizes not divisible by 64 (padded last block)
SHAPES = [(64, 32), (37, 29), (100, 130), (3, 7), (1024, 384)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32, mx.float16])
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("fmt", ["int8_linear", "int8_log"])
def test_kernel_bitwise_equals_python_math(shape, dtype, nesterov, fmt):
    """4 steps, each side fed its own previous codes/scales: u, codes, scales identical."""
    opt = Muon8bit(1e-2, state_format=fmt, nesterov=nesterov)
    codec = opt.codec
    st = {}
    opt.init_single(mx.zeros(shape, dtype), st)
    q_py, s_py = q_k, s_k = st["mq"], st["ms"]
    for s in range(4):
        g = _grad(shape, dtype, s)
        u_py, q_py, s_py = _python_u(codec, g, q_py, s_py, opt.momentum, nesterov)
        u_k, q_k, s_k = muon8_momentum(g, q_k, s_k, codec, mu=opt.momentum, nesterov=nesterov)
        mx.eval(u_py, q_py, s_py, u_k, q_k, s_k)
        assert u_k.shape == u_py.shape and u_k.dtype == u_py.dtype == dtype
        assert q_k.dtype == q_py.dtype and s_k.dtype == s_py.dtype
        assert mx.array_equal(u_k, u_py).item(), (s, "u")
        assert mx.array_equal(q_k, q_py).item(), (s, "codes")
        assert mx.array_equal(s_k, s_py).item(), (s, "scales")


class Mats(nn.Module):
    def __init__(self, shapes, dtype, seed=0):
        super().__init__()
        mx.random.seed(seed)
        self.ws = [(mx.random.normal(s) * 0.05).astype(dtype) for s in shapes]
        self.b = (mx.random.normal((37,)) * 0.05).astype(dtype)  # a vector: AdamW, not Muon


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("fmt,compile", [("int8_linear", True), ("int8_linear", False), ("int8_log", True)])
@pytest.mark.parametrize("wd", [0.0, 0.1])
def test_optimizer_fused_equals_python_multistep(dtype, nesterov, fmt, compile, wd):
    """10 optimizer steps through Muon8bit.update, fused vs Python path: weights and every
    state tensor bitwise equal after each step."""
    shapes = [(64, 32), (37, 29), (100, 130), (256, 96)]
    models = [Mats(shapes, dtype), Mats(shapes, dtype)]
    opts = [Muon8bit(1e-2, state_format=fmt, nesterov=nesterov, compile=compile, weight_decay=wd, fused=f)
            for f in (False, True)]
    assert not opts[0]._use_fused() and opts[1]._use_fused()
    for s in range(10):
        g = {"ws": [_grad(sh, dtype, 100 * s + i) for i, sh in enumerate(shapes)],
             "b": _grad((37,), dtype, 100 * s + 99)}
        for m, o in zip(models, opts):
            o.update(m, g)
            mx.eval(m.parameters(), o.state)
        pa, pb = dict(tree_flatten(models[0].parameters())), dict(tree_flatten(models[1].parameters()))
        for k in pa:
            assert mx.array_equal(pa[k], pb[k]).item(), (s, k)
        sa, sb = dict(tree_flatten(opts[0].state)), dict(tree_flatten(opts[1].state))
        assert sa.keys() == sb.keys()
        for k in sa:
            assert mx.array_equal(sa[k], sb[k]).item(), (s, k)


def test_auto_is_on_for_int8_on_gpu_only():
    assert Muon8bit(1e-2)._use_fused()
    assert Muon8bit(1e-2, state_format="int8_log")._use_fused()
    assert not Muon8bit(1e-2, state_format="fp32")._use_fused()
    assert not Muon8bit(1e-2, state_format="bf16", fused=True)._use_fused()  # no codes to fuse
    assert not Muon8bit(1e-2, fused=False)._use_fused()
    mx.set_default_device(mx.cpu)  # the fixture restores the GPU
    assert not Muon8bit(1e-2)._use_fused()


def test_bad_block_rejected():
    opt = Muon8bit(1e-2, block=48, fused=True)
    st = {}
    opt.init_single(mx.zeros((48, 4)), st)
    with pytest.raises(ValueError):
        muon8_momentum(mx.zeros((48, 4)), st["mq"], st["ms"], opt.codec, mu=0.95)
    assert not Muon8bit(1e-2, block=48)._use_fused()  # auto falls back to the Python path


def _model():
    return build_model(dict(TINY, hidden_size=128, head_dim=32), mx.bfloat16)


def test_trainer_muon_factory_fused_equals_python():
    """The trainer's optimizers (big_ft.muon_factory: Muon8bit for the layers and the final
    norm, Adam8bit for the embedding) on a bf16 tiny model, 3 steps with the same
    precomputed gradients, Muon fused vs Python: weights and states bitwise equal.
    (Gradients are computed once up front: the GPU backward is not bitwise reproducible
    run to run, so the two runs must not recompute them.)"""
    grads = []
    tr = LayerwiseTrainer(_model(), compile=True)
    mx.random.seed(3)
    for _ in range(3):
        x = mx.random.randint(0, TINY["vocab_size"], (2, 33))
        _, g = tr.value_and_grad(x[:, :-1], x[:, 1:])
        mx.eval(g)
        grads.append(g)
    out = {}
    for fused in (False, True):
        model = _model()
        tr = LayerwiseTrainer(model, muon_factory(1e-3, "int8_linear", fused=fused), compile=True)
        for name, o in tr.opts.items():
            if isinstance(o, Muon8bit):
                assert o._use_fused() is fused, name
            else:
                assert isinstance(o, Adam8bit), name
        for g in grads:
            for name, mod in tr.groups.items():
                sub = g
                for part in name.split("."):
                    sub = sub[int(part)] if part.isdigit() else sub[part]
                tr.opts[name].update(mod, sub)
                mx.eval(mod.parameters(), tr.opts[name].state)
        out[fused] = (dict(tree_flatten(model.parameters())),
                      {k: dict(tree_flatten(o.state)) for k, o in tr.opts.items()})
    (p_py, s_py), (p_k, s_k) = out[False], out[True]
    for k in p_py:
        assert mx.array_equal(p_py[k], p_k[k]).item(), k
    for grp in s_py:
        assert s_py[grp].keys() == s_k[grp].keys()
        for k in s_py[grp]:
            assert mx.array_equal(s_py[grp][k], s_k[grp][k]).item(), (grp, k)


def test_trainer_with_fused_muon_trains():
    model = _model()
    tr = LayerwiseTrainer(model, muon_factory(3e-3), compile=True)
    assert tr.opts["model.layers.0"]._use_fused()
    mx.random.seed(3)
    x = mx.random.randint(0, TINY["vocab_size"], (4, 33))
    losses = [tr.step(x[:, :-1], x[:, 1:])["loss"] for _ in range(10)]
    assert losses[-1] < 0.8 * losses[0]
    assert all(p.dtype == mx.bfloat16 for _, p in tree_flatten(model.parameters()))


# ---------------------------------------------------------------------------
# 4-bit momentum: muon4_momentum vs the Python path (unpack -> decode -> EMA -> encode -> pack)
# ---------------------------------------------------------------------------
from arena.muon8 import pack4, unpack4  # noqa: E402
from arena.muon8_metal import muon4_momentum  # noqa: E402


def _python_u4(codec, g, mq, ms, mu, nesterov):
    u, q2, s2 = _python_u(codec, g, unpack4(mq), ms, mu, nesterov)
    return u, pack4(q2), s2


# odd sizes (padded last block, incl. a block that is mostly padding), and one size
# whose tail ends mid-byte (odd element count)
SHAPES4 = [(64, 32), (37, 29), (100, 130), (3, 7), (1024, 384), (129, 1)]


@pytest.mark.parametrize("shape", SHAPES4)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32, mx.float16])
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("fmt", ["int4_linear", "int4_log"])
def test_kernel4_bitwise_equals_python_math(shape, dtype, nesterov, fmt):
    opt = Muon8bit(1e-2, state_format=fmt, nesterov=nesterov)
    codec = opt.codec
    st = {}
    opt.init_single(mx.zeros(shape, dtype), st)
    q_py, s_py = q_k, s_k = st["mq"], st["ms"]
    for s in range(4):
        g = _grad(shape, dtype, s)
        u_py, q_py, s_py = _python_u4(codec, g, q_py, s_py, opt.momentum, nesterov)
        u_k, q_k, s_k = muon4_momentum(g, q_k, s_k, codec, mu=opt.momentum, nesterov=nesterov)
        mx.eval(u_py, q_py, s_py, u_k, q_k, s_k)
        assert u_k.shape == u_py.shape and u_k.dtype == u_py.dtype == dtype
        assert q_k.dtype == q_py.dtype == mx.uint8 and q_k.shape == q_py.shape
        assert mx.array_equal(u_k, u_py).item(), (s, "u")
        assert mx.array_equal(q_k, q_py).item(), (s, "codes")
        assert mx.array_equal(s_k, s_py).item(), (s, "scales")


@pytest.mark.parametrize("block", [64, 128, 256, 512])
def test_kernel4_block_sizes(block):
    opt = Muon8bit(1e-2, state_format="int4_linear", block=block)
    assert opt._use_fused()
    shape = (77, 53)
    st = {}
    opt.init_single(mx.zeros(shape), st)
    q_py, s_py = q_k, s_k = st["mq"], st["ms"]
    for s in range(3):
        g = _grad(shape, mx.bfloat16, 10 + s)
        u_py, q_py, s_py = _python_u4(opt.codec, g, q_py, s_py, opt.momentum, True)
        u_k, q_k, s_k = muon4_momentum(g, q_k, s_k, opt.codec, mu=opt.momentum)
        for a, b in ((u_k, u_py), (q_k, q_py), (s_k, s_py)):
            assert mx.array_equal(a, b).item(), (block, s)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("fmt,compile", [("int4_linear", True), ("int4_linear", False), ("int4_log", True)])
@pytest.mark.parametrize("wd", [0.0, 0.1])
def test_optimizer4_fused_equals_python_multistep(dtype, nesterov, fmt, compile, wd):
    shapes = [(64, 32), (37, 29), (100, 130), (256, 96)]
    models = [Mats(shapes, dtype), Mats(shapes, dtype)]
    opts = [Muon8bit(1e-2, state_format=fmt, nesterov=nesterov, compile=compile, weight_decay=wd, fused=f)
            for f in (False, True)]
    assert not opts[0]._use_fused() and opts[1]._use_fused()
    for s in range(10):
        g = {"ws": [_grad(sh, dtype, 100 * s + i) for i, sh in enumerate(shapes)],
             "b": _grad((37,), dtype, 100 * s + 99)}
        for m, o in zip(models, opts):
            o.update(m, g)
            mx.eval(m.parameters(), o.state)
        pa, pb = dict(tree_flatten(models[0].parameters())), dict(tree_flatten(models[1].parameters()))
        for k in pa:
            assert mx.array_equal(pa[k], pb[k]).item(), (s, k)
        sa, sb = dict(tree_flatten(opts[0].state)), dict(tree_flatten(opts[1].state))
        assert sa.keys() == sb.keys()
        for k in sa:
            assert mx.array_equal(sa[k], sb[k]).item(), (s, k)


def test_auto_fused_int4_and_bad_block():
    assert Muon8bit(1e-2, state_format="int4_linear")._use_fused()
    assert Muon8bit(1e-2, state_format="int4_log")._use_fused()
    opt = Muon8bit(1e-2, state_format="int4_linear", block=96)  # not 64 * P
    assert not opt._use_fused()
    st = {}
    opt.init_single(mx.zeros((96, 4)), st)
    with pytest.raises(ValueError):
        muon4_momentum(mx.zeros((96, 4)), st["mq"], st["ms"], opt.codec, mu=0.95)
    with pytest.raises(ValueError):  # an 8-bit codec is refused
        muon4_momentum(mx.zeros((128,)), mx.zeros((1, 64), mx.uint8), mx.zeros((1,)), Muon8bit(1e-2).codec, mu=0.95)
    mx.set_default_device(mx.cpu)
    assert not Muon8bit(1e-2, state_format="int4_linear")._use_fused()


def test_trainer_muon4_fused_equals_python():
    """As test_trainer_muon_factory_fused_equals_python, with 4-bit momentum."""
    grads = []
    tr = LayerwiseTrainer(_model(), compile=True)
    mx.random.seed(4)
    for _ in range(3):
        x = mx.random.randint(0, TINY["vocab_size"], (2, 33))
        _, g = tr.value_and_grad(x[:, :-1], x[:, 1:])
        mx.eval(g)
        grads.append(g)
    out = {}
    for fused in (False, True):
        model = _model()
        tr = LayerwiseTrainer(model, muon_factory(1e-3, "int4_linear", fused=fused), compile=True)
        for g in grads:
            for name, mod in tr.groups.items():
                sub = g
                for part in name.split("."):
                    sub = sub[int(part)] if part.isdigit() else sub[part]
                tr.opts[name].update(mod, sub)
                mx.eval(mod.parameters(), tr.opts[name].state)
        out[fused] = (dict(tree_flatten(model.parameters())),
                      {k: dict(tree_flatten(o.state)) for k, o in tr.opts.items()})
    (p_py, s_py), (p_k, s_k) = out[False], out[True]
    for k in p_py:
        assert mx.array_equal(p_py[k], p_k[k]).item(), k
    for grp in s_py:
        for k in s_py[grp]:
            assert mx.array_equal(s_py[grp][k], s_k[grp][k]).item(), (grp, k)


@pytest.mark.parametrize("fmt", ["int8_linear", "int4_linear"])
@pytest.mark.parametrize("pipeline", [0, 1])
def test_trainer_update_inplace_equals_update_gpu(fmt, pipeline):
    """The trainer's Muon groups on the GPU (fused momentum kernel): update_inplace (one
    matrix at a time) vs update (one graph), 3 steps of the same precomputed gradients:
    weights and states bitwise equal."""
    grads = []
    tr = LayerwiseTrainer(_model(), compile=True)
    mx.random.seed(4)
    for _ in range(3):
        x = mx.random.randint(0, TINY["vocab_size"], (2, 33))
        _, g = tr.value_and_grad(x[:, :-1], x[:, 1:])
        mx.eval(g)
        grads.append(g)
    out = {}
    for inplace in (False, True):
        model = _model()
        tr = LayerwiseTrainer(model, muon_factory(1e-3, fmt, inplace=inplace, pipeline=pipeline), compile=True)
        for g in grads:
            for name, mod in tr.groups.items():
                sub = g
                for part in name.split("."):
                    sub = sub[int(part)] if part.isdigit() else sub[part]
                opt = tr.opts[name]
                if inplace and isinstance(opt, Muon8bit):
                    assert opt._use_fused()
                    opt.update_inplace(mod, tree_unflatten(tree_flatten(sub)))
                else:
                    opt.update(mod, sub)
                mx.eval(mod.parameters(), opt.state)
        out[inplace] = (dict(tree_flatten(model.parameters())),
                        {k: dict(tree_flatten(o.state)) for k, o in tr.opts.items()})
    (p0, s0), (p1, s1) = out[False], out[True]
    for k in p0:
        assert mx.array_equal(p0[k], p1[k]).item(), k
    for grp in s0:
        for k in s0[grp]:
            assert mx.array_equal(s0[grp][k], s1[grp][k]).item(), (grp, k)

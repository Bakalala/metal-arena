"""arena/adam8_metal.py on the GPU: the fused 8-bit Adam kernel against the Python
Adam8bit path (same codebook, same rounding), bitwise; and LayerwiseTrainer /
update_inplace with it. Skips itself without a Metal GPU."""
import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

if not mx.metal.is_available():
    pytest.skip("needs a Metal GPU (custom Metal kernel)", allow_module_level=True)

from arena.adam8_metal import adam8_update  # noqa: E402
from arena.big_ft import TINY, Adam8bit, LayerwiseTrainer, build_model  # noqa: E402


@pytest.fixture(autouse=True)
def _gpu():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _steps(n, dtype=mx.bfloat16, steps=3, block=64, **kw):
    """Run `steps` updates of one flat tensor through the Python core and the kernel
    side by side (each fed its own previous outputs); return per-step mismatch counts."""
    mx.random.seed(0)
    p0 = (mx.random.normal((n,)) * 0.02).astype(dtype)
    opt = Adam8bit(1e-3, min_8bit_size=0, block=block, **kw)
    st_py = {}
    opt.init_single(p0, st_py)
    st_k = {k: (list(v) if isinstance(v, list) else v) for k, v in st_py.items()}
    p_py = p_k = p0
    b1, b2 = opt.betas
    out = []
    for s in range(steps):
        g = (mx.random.normal((n,)) * (10.0 ** mx.random.uniform(-6, 0, (n,)))).astype(dtype)
        opt.state["step"] = mx.array(s + 1, mx.uint64)
        sc = opt._scalars()
        key = opt._key(st_py)
        new_py, s_py = opt._core(p_py, g, {k: v[0] for k, v in st_py.items() if isinstance(v, list)}, sc, key)
        res = adam8_update(p_k, g, st_k["mq"][0], st_k["ms"][0], st_k["vq"][0], st_k["vs"][0], sc,
                           opt.m_codec, opt.v_codec, b1=b1, b2=b2, eps=opt.eps,
                           weight_decay=opt.weight_decay, bias_correction=opt.bias_correction, key=key)
        mx.eval(new_py, s_py, res)
        py = [new_py, s_py["mq"], s_py["ms"], s_py["vq"], s_py["vs"]]
        for a, b in zip(py, res):
            assert a.shape == b.shape and a.dtype == b.dtype
        out.append([int((a != b).sum().item()) for a, b in zip(py, res)])
        for i, k in enumerate(["mq", "ms", "vq", "vs"]):
            st_py[k][0], st_k[k][0] = s_py[k], res[i + 1]
        p_py, p_k = new_py, res[0]
    return out


@pytest.mark.parametrize("n", [64, 1000, 12305, 1 << 20])  # 1000, 12305: padded last block
def test_kernel_bitwise_equals_python_bf16(n):
    assert _steps(n) == [[0] * 5] * 3


@pytest.mark.parametrize("dtype,kw", [
    (mx.float32, dict(weight_decay=0.1)),
    (mx.float16, dict(bias_correction=False)),
    (mx.bfloat16, dict(m_range=None, v_range=None)),  # linear maps
    (mx.bfloat16, dict(stochastic=True)),  # same keys -> same uniforms
    (mx.bfloat16, dict(m_range=1e2, v_range=1e6, betas=(0.8, 0.99), eps=1e-6)),
    (mx.bfloat16, dict(block=128)),
    (mx.bfloat16, dict(block=32)),
])
def test_kernel_bitwise_equals_python_options(dtype, kw):
    assert _steps(5000, dtype, **kw) == [[0] * 5] * 3


def _model():
    return build_model(dict(TINY, hidden_size=128, head_dim=32), mx.bfloat16)


@pytest.mark.parametrize("chunk_elems", [1 << 24, 4096])  # 4096: the embedding in 16 chunks
def test_fused_inplace_equals_python_update_on_model(chunk_elems):
    """3 steps on a bf16 tiny model, the same gradients fed to (a) the Python path via
    opt.update and (b) the kernel via opt.update_inplace: weights and states bitwise
    equal. (Gradients are computed once up front: the GPU backward is not bitwise
    reproducible run to run (scatter-add of duplicate token rows), so the two runs
    must not recompute them.)"""
    grads = []
    m0 = _model()
    tr = LayerwiseTrainer(m0, compile=True)
    mx.random.seed(3)
    for s in range(3):
        x = mx.random.randint(0, TINY["vocab_size"], (2, 33))
        _, g = tr.value_and_grad(x[:, :-1], x[:, 1:])
        mx.eval(g)
        grads.append(g)
    out = {}
    for fused, how in ((False, "update"), (True, "update_inplace")):
        model = _model()
        groups = {"embed": model.model.embed_tokens, "norm": model.model.norm,
                  **{f"l{i}": l for i, l in enumerate(model.model.layers)}}
        opts = {k: Adam8bit(1e-3, fused=fused, chunk_elems=chunk_elems) for k in groups}
        for g in grads:
            gg = {"embed": g["model"]["embed_tokens"], "norm": g["model"]["norm"],
                  **{f"l{i}": lg for i, lg in enumerate(g["model"]["layers"])}}
            for k, mod in groups.items():
                getattr(opts[k], how)(mod, gg[k])
                mx.eval(mod.parameters(), opts[k].state)
        out[fused] = (dict(tree_flatten(model.parameters())),
                      {k: dict(tree_flatten(o.state)) for k, o in opts.items()})
    (p_py, s_py), (p_k, s_k) = out[False], out[True]
    for k in p_py:
        assert mx.array_equal(p_py[k], p_k[k]).item(), k
    for g in s_py:
        assert s_py[g].keys() == s_k[g].keys()
        for k in s_py[g]:
            assert mx.array_equal(s_py[g][k], s_k[g][k]).item(), (g, k)


def test_trainer_with_kernel_trains():
    model = _model()
    tr = LayerwiseTrainer(model, lambda: Adam8bit(3e-3, chunk_elems=4096), compile=True)
    mx.random.seed(3)
    x = mx.random.randint(0, TINY["vocab_size"], (4, 33))
    losses = [tr.step(x[:, :-1], x[:, 1:])["loss"] for _ in range(10)]
    assert tr.opts["model.embed_tokens"]._use_fused()
    assert losses[-1] < 0.8 * losses[0]
    assert all(p.dtype == mx.bfloat16 for _, p in tree_flatten(model.parameters()))


def test_update_inplace_equals_update_and_saves_a_copy():
    """update_inplace == update, bitwise; and (measured with MLX's peak counter, after
    mx.synchronize so deferred frees have landed) the in-place path needs far less than
    one extra table, the plain path at least one (its output buffer)."""
    V, D, chunk = 1 << 16, 512, 1 << 20  # 33.5M elements (64 MiB bf16), 32 chunks
    table = V * D * 2
    res = {}
    for how in ("update", "update_inplace"):
        mx.random.seed(0)
        emb = nn.Embedding(V, D)
        emb.set_dtype(mx.bfloat16)
        opt = Adam8bit(1e-3, chunk_elems=chunk)
        for _ in range(2):
            g = {"weight": mx.random.normal((V, D), dtype=mx.bfloat16, scale=1e-3)}
            mx.eval(emb.parameters(), g, opt.state)
            mx.synchronize()
            mx.clear_cache()
            base = mx.get_active_memory()
            mx.reset_peak_memory()
            getattr(opt, how)(emb, g)
            mx.eval(emb.parameters(), opt.state)
            mx.synchronize()
            extra = mx.get_peak_memory() - base
        res[how] = (emb.weight, extra)
        del emb, opt, g
    assert mx.array_equal(res["update"][0], res["update_inplace"][0]).item()
    assert res["update"][1] >= table
    assert res["update_inplace"][1] < 0.25 * table, res["update_inplace"][1] / table


@pytest.mark.parametrize("chunk", [1 << 24, 128 * 128])
def test_split_rows_update_with_kernel_equals_update(chunk):
    """begin_rows_update(g) + finish_rows_update(g_rows) == update_inplace(g with those
    rows replaced), bitwise, on the GPU kernel path (3 steps)."""
    import numpy as np

    V, D = 1024, 128
    res = []
    for split in (False, True):
        mx.random.seed(0)
        emb = nn.Embedding(V, D)
        emb.set_dtype(mx.bfloat16)
        opt = Adam8bit(1e-3, chunk_elems=chunk)
        assert opt.rows_ok((V, D))
        for s in range(3):
            g = mx.random.normal((V, D), dtype=mx.bfloat16, scale=1e-3)
            rows = np.unique(np.random.default_rng(s).integers(0, V, 300))
            g_rows = g[mx.array(rows)] + mx.random.normal((rows.size, D), dtype=mx.bfloat16, scale=1e-3)
            mx.eval(g, g_rows)
            if split:
                opt.begin_rows_update(emb, g, rows)
                opt.finish_rows_update(emb, g_rows)
            else:
                gf = mx.array(g)
                gf[mx.array(rows)] = g_rows
                opt.update_inplace(emb, {"weight": gf})
            mx.eval(emb.parameters(), opt.state)
        res.append((emb.weight, dict(tree_flatten(opt.state))))
    assert mx.array_equal(res[0][0], res[1][0]).item()
    for k in res[0][1]:
        assert mx.array_equal(res[0][1][k], res[1][1][k]).item(), k


@pytest.mark.parametrize("T,chunk", [(2048, 512), (4096, 1024)])
def test_chunked_mlp_backward_bitwise_on_gpu(T, chunk):
    """layer_vjp="split" + mlp_chunk at Qwen3-1.7B layer shapes, bf16, compiled: the
    MLP half's dh and weight gradients bitwise equal to the one-shot compiled vjp, and
    it uses less memory (MLX peak counter)."""
    from arena.big_ft import QWEN3_1_7B

    model = build_model(dict(QWEN3_1_7B, num_hidden_layers=1), mx.bfloat16)
    tr = LayerwiseTrainer(model, layer_vjp="split", mlp_chunk=chunk)
    params = tr._flat(model.model.layers[0])
    pm = [params[i] for i in tr._im]
    mx.random.seed(0)
    h = mx.random.normal((1, T, 2048), dtype=mx.bfloat16)
    dy = mx.random.normal((1, T, 2048), dtype=mx.bfloat16) * 1e-2
    mx.eval(h, dy)
    res = []
    for f in (tr._mvjp, tr._mlp_backward_chunked):
        mx.synchronize()
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        dh, g = f(pm, h, dy)
        mx.eval(dh, g)
        mx.synchronize()
        res.append(([dh] + list(g), mx.get_peak_memory() - base))
    for a, b in zip(res[0][0], res[1][0]):
        assert mx.array_equal(a, b).item()
    assert res[1][1] < 0.75 * res[0][1], (res[1][1], res[0][1])

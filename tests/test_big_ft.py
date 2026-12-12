"""arena/big_ft.py on the CPU: layer-wise backward == autodiff, fused per-layer Adam ==
mlx.optimizers.Adam, the 8-bit codec's error bounds and sizes, and 8-bit Adam's loss
curves against fp32 Adam. Tiny Qwen3-shaped models in fp32; no Metal kernels."""
import math

import mlx.core as mx

_PREV_DEVICE = mx.default_device()
mx.set_default_device(mx.cpu)  # GPU timing queues may be running: never touch the GPU here

import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
import pytest  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from arena.big_ft import (  # noqa: E402
    QWEN3_1_7B, QWEN3_ARCH_3B, TINY, Adam8bit, AdamTyped, LayerwiseTrainer, _Codec, build_model, ce_loss,
    memory_arithmetic, param_counts,
)

V = TINY["vocab_size"]
# Restore the default for whatever pytest collects next (other modules' Metal kernel
# tests need the GPU); this module's tests run on the CPU through the fixture below.
mx.set_default_device(_PREV_DEVICE)


@pytest.fixture(autouse=True, scope="module")
def _cpu_only():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def cfg(tied=True, layers=3):
    return dict(TINY, tie_word_embeddings=tied, num_hidden_layers=layers)


def data(B, T, seed=0):
    mx.random.seed(seed)
    x = mx.random.randint(0, V, (B, T + 1))
    return x[:, :-1], x[:, 1:]


def ref_loss(model, inputs, targets):
    """Whole-model loss for nn.value_and_grad: the same ce_loss on model(...)'s head."""
    h = model.model(inputs)
    W = model.model.embed_tokens.weight if model.args.tie_word_embeddings else model.lm_head.weight
    return ce_loss(h.reshape(-1, h.shape[-1]), W, targets.reshape(-1))


def flat(tree):
    return dict(tree_flatten(tree))


def max_rel(a, b):
    return mx.abs(a - b).max().item() / max(mx.abs(b).max().item(), 1e-30)


# ---------------------------------------------------------------- gradients

@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("B,T", [(1, 16), (3, 32)])
@pytest.mark.parametrize("compile", [False, True])
def test_layerwise_grads_equal_autodiff(tied, B, T, compile):
    model = build_model(cfg(tied), mx.float32)
    inputs, targets = data(B, T)
    l_ref, g_ref = nn.value_and_grad(model, ref_loss)(model, inputs, targets)
    trainer = LayerwiseTrainer(model, compile=compile, compile_head=compile)
    loss, grads = trainer.value_and_grad(inputs, targets)
    g_ref, grads = flat(g_ref), flat(grads)
    assert set(grads) == set(g_ref)
    assert abs(loss.item() - l_ref.item()) <= 1e-6 * abs(l_ref.item())
    tol = 1e-5 if compile else 1e-6  # compile fuses ops: last-bit fp32 differences
    for k in g_ref:
        assert grads[k].shape == g_ref[k].shape
        assert max_rel(grads[k], g_ref[k]) < tol, k
    if tied:  # the shared weight carries head grad + lookup grad
        assert "model.embed_tokens.weight" in grads and "lm_head.weight" not in grads


@pytest.mark.parametrize("compile", [False, True])
@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("layer_vjp,save_every,mlp_chunk", [
    ("split", 1, None), ("whole", 2, None), ("whole", 3, None), ("split", 2, None),
    ("split", 1, 4), ("split", 2, 8)])
def test_split_vjp_and_checkpointing_are_bitwise_identical(compile, tied, layer_vjp, save_every, mlp_chunk):
    """layer_vjp="split" / save_every>1 change what is held, not what is computed:
    gradients (value_and_grad) and 2 Adam steps (step(), where layers are updated during
    the backward that recomputes from them) bitwise equal to the defaults (CPU, 4 layers:
    save_every=3 leaves a short last segment; mlp_chunk: the MLP half's per-token
    backward in chunks, weight gradients over all tokens; NB chunks of an odd number of
    rows (5, or 1) did change last bits on the CPU: the matmul takes another path for
    such row counts). Except split + compile: splitting the
    compiled layer vjp in two moves mx.compile's fusion boundaries, which changes last
    fp32 bits (the same effect as compile vs eager above); held to the same 1e-5."""
    inputs, targets = data(2, 16)
    res = []
    for kw in ({}, dict(layer_vjp=layer_vjp, save_every=save_every, mlp_chunk=mlp_chunk)):
        model = build_model(cfg(tied, layers=4), mx.float32)
        tr = LayerwiseTrainer(model, compile=compile, **kw)
        loss, g = tr.value_and_grad(inputs, targets)
        tr2 = LayerwiseTrainer(model, lambda: AdamTyped(1e-2, state_dtype=mx.float32), compile=compile, **kw)
        losses = [tr2.step(inputs, targets)["loss"] for _ in range(2)]
        res.append((loss.item(), flat(g), losses, flat(model.parameters())))
    (l0, g0, s0, p0), (l1, g1, s1, p1) = res
    assert l0 == l1
    if compile and layer_vjp == "split":
        assert s1 == pytest.approx(s0, rel=1e-6)
        for k in g0:
            assert max_rel(g1[k], g0[k]) < 1e-5, k
        return
    assert s0 == s1
    for k in g0:
        assert mx.array_equal(g0[k], g1[k]).item(), k
    for k in p0:
        assert mx.array_equal(p0[k], p1[k]).item(), k


def test_per_layer_clipping_bounds_each_group():
    model = build_model(cfg(), mx.float32)
    inputs, targets = data(2, 16)
    _, raw = LayerwiseTrainer(model, compile=False).value_and_grad(inputs, targets)
    clip = 1e-3
    _, clipped = LayerwiseTrainer(model, compile=False, clip_norm=clip).value_and_grad(inputs, targets)
    raw, clipped = flat(raw), flat(clipped)
    groups = {}
    for k in raw:
        g = k.split(".self_attn")[0].split(".mlp")[0].split(".input_layernorm")[0] \
             .split(".post_attention_layernorm")[0].rsplit(".weight", 1)[0]
        groups.setdefault(g, []).append(k)
    assert len(groups) == 2 + TINY["num_hidden_layers"]  # embed, norm, each layer
    for g, keys in groups.items():
        n_raw = math.sqrt(sum(mx.square(raw[k]).sum().item() for k in keys))
        n_clip = math.sqrt(sum(mx.square(clipped[k]).sum().item() for k in keys))
        assert n_raw > clip  # so every group was actually clipped
        assert n_clip == pytest.approx(clip, rel=1e-3), g
        for k in keys:  # direction unchanged
            assert max_rel(clipped[k] * (n_raw / n_clip), raw[k]) < 1e-5


def test_compiled_layer_fn_is_traced_once_and_reused():
    model = build_model(dict(TINY, num_hidden_layers=4), mx.float32)
    counts = {}
    for comp in (True, False):
        tr = LayerwiseTrainer(model, lambda: AdamTyped(1e-3, state_dtype=mx.float32), compile=comp)
        n, orig = [0], tr._call_layer

        def counted(*a, n=n, orig=orig):
            n[0] += 1
            return orig(*a)

        tr._call_layer = counted  # Python body runs only while tracing when compiled
        inputs, targets = data(2, 16)
        for _ in range(3):
            tr.step(inputs, targets)
        counts[comp] = n[0]
        inputs, targets = data(1, 8)  # new shape -> one retrace each for fwd and vjp
        tr.step(inputs, targets)
        counts[(comp, "new shape")] = n[0]
    assert counts[True] == 2 and counts[(True, "new shape")] == 4  # fwd + vjp, shared by 4 layers
    assert counts[False] == 3 * 4 * 2


# ---------------------------------------------------------------- plain Adam through the loop

@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("wd", [0.0, 0.1])
@pytest.mark.parametrize("compile", [False, True])
def test_layerwise_adam_equals_mlx_adam(tied, wd, compile):
    """Eager: 3 layer-wise steps == 3 steps of mlx Adam/AdamW on autodiff grads, to 1e-3
    of one lr step per weight. Compiled layer vjp: its grads differ from autodiff in the
    last fp32 bits (test above), and Adam's first step lr*g/(|g|+eps) turns that into a
    visible difference only where |g| is near eps=1e-8; measured on this model: 4 weights
    with |g| ~ 3e-8, none with |g| > 1e-6. So compiled: 1 step, weights with |g| > 1e-6
    held to the same tolerance, the rest only to the trivial |step| <= lr bound."""
    lr = 1e-2
    steps = 1 if compile else 3
    inputs, targets = data(2, 16)
    make_mlx = (lambda: optim.AdamW(lr, weight_decay=wd, bias_correction=True)) if wd else \
        (lambda: optim.Adam(lr, bias_correction=True))
    ref_model = build_model(cfg(tied), mx.float32)
    ref_opt = make_mlx()
    vg = nn.value_and_grad(ref_model, ref_loss)
    ref_losses, g0 = [], None
    for _ in range(steps):
        l, g = vg(ref_model, inputs, targets)
        g0 = g0 or flat(g)
        ref_opt.update(ref_model, g)
        mx.eval(ref_model.parameters(), ref_opt.state)
        ref_losses.append(l.item())
    b = flat(ref_model.parameters())

    for make in (lambda: AdamTyped(lr, state_dtype=mx.float32, weight_decay=wd, compile=compile),
                 make_mlx):  # ours, and mlx's own Adam as the per-group optimizer
        model = build_model(cfg(tied), mx.float32)
        trainer = LayerwiseTrainer(model, make, compile=compile)
        losses = [trainer.step(inputs, targets)["loss"] for _ in range(steps)]
        assert losses == pytest.approx(ref_losses, rel=1e-5)
        a = flat(model.parameters())
        for k in b:
            diff = mx.abs(a[k] - b[k])
            if compile:
                assert mx.where(mx.abs(g0[k]) > 1e-6, diff, 0).max().item() < 1e-3 * lr, k
                assert diff.max().item() <= 2 * lr, k
            else:
                assert diff.max().item() < 1e-3 * lr, k


def test_step_reports_exact_global_grad_norm():
    model = build_model(cfg(), mx.float32)
    inputs, targets = data(2, 16)
    _, g = nn.value_and_grad(model, ref_loss)(model, inputs, targets)
    want = math.sqrt(sum(mx.square(v).sum().item() for _, v in tree_flatten(g)))
    out = LayerwiseTrainer(model, lambda: AdamTyped(1e-3), compile=False).step(inputs, targets)
    assert out["grad_norm"] == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("make", [
    lambda c: AdamTyped(1e-2, state_dtype=mx.float32, chunk_elems=c),
    lambda c: Adam8bit(1e-2, chunk_elems=c, min_8bit_size=0),
])
def test_chunked_update_equals_unchunked(make):
    # the 512x64 embedding (32768 elements) is updated in 32 chunks of 1024
    inputs, targets = data(2, 16)
    params = []
    for chunk in (None, 1024):
        model = build_model(cfg(), mx.float32)
        tr = LayerwiseTrainer(model, lambda: make(chunk), compile=False)
        for _ in range(3):
            tr.step(inputs, targets)
        params.append(flat(model.parameters()))
    for k in params[0]:
        assert max_rel(params[1][k], params[0][k]) < 1e-6, k


@pytest.mark.parametrize("make", [
    lambda c: AdamTyped(1e-2, state_dtype=mx.float32, chunk_elems=c, weight_decay=0.1),
    lambda c: Adam8bit(1e-2, chunk_elems=c, min_8bit_size=0),
    lambda c: Adam8bit(1e-2, chunk_elems=c),  # norm weights keep fp32 states
])
@pytest.mark.parametrize("chunk", [None, 4096])
def test_split_embedding_update_is_bitwise_identical(make, chunk):
    """split_embed (rows the lookup gradient can't touch updated right after the head,
    token rows at the end) == the one-shot embedding update: weights and optimizer
    states bitwise equal after 3 steps (CPU: the gradients are deterministic). The
    reported grad norm is summed in another order: equal to 1e-6."""
    inputs, targets = data(2, 16)
    res = []
    for split in (False, True):
        model = build_model(cfg(), mx.float32)
        tr = LayerwiseTrainer(model, lambda: make(chunk), split_embed=split)
        assert (tr._split_embed_opt() is not None) == split
        norms = [tr.step(inputs, targets)["grad_norm"] for _ in range(3)]
        res.append((flat(model.parameters()), {k: flat(o.state) for k, o in tr.opts.items()}, norms))
    (p0, s0, n0), (p1, s1, n1) = res
    for k in p0:
        assert mx.array_equal(p0[k], p1[k]).item(), k
    for g in s0:
        assert s0[g].keys() == s1[g].keys()
        for k in s0[g]:
            assert mx.array_equal(s0[g][k], s1[g][k]).item(), (g, k)
    assert n1 == pytest.approx(n0, rel=1e-6)


def test_chunked_grad_sumsq_matches():
    model = build_model(cfg(), mx.float32)
    g = mx.random.normal((512, 64))
    norms = []
    for sq_chunk in (None, 1000):  # 1000: a 32768-element tensor in 33 pieces
        tr = LayerwiseTrainer(model, compile=False)
        tr.sq_chunk = sq_chunk
        norms.append(tr._sumsq(g).item())
    assert norms[1] == pytest.approx(norms[0], rel=1e-6)


# ---------------------------------------------------------------- 8-bit codec

def heavy_tailed(n, seed=0):
    mx.random.seed(seed)
    mag = 10.0 ** mx.random.uniform(-8, 0, (n,))
    return mag * mx.where(mx.random.uniform(shape=(n,)) < 0.5, -1.0, 1.0)


def test_codec_sizes_and_dtypes():
    for signed in (True, False):
        c = _Codec(signed, block=64)
        x = mx.abs(heavy_tailed(1000))  # 1000 = 15 blocks + 40, padded to 1024
        q, s = c.encode(x)
        assert q.dtype == (mx.int8 if signed else mx.uint8) and q.shape == (16, 64)
        assert s.dtype == mx.float32 and s.shape == (16,)
        assert q.nbytes == 1024 and s.nbytes == 64
        assert c.decode(q, s, (10, 100)).shape == (10, 100)


@pytest.mark.parametrize("signed", [True, False])
@pytest.mark.parametrize("log_range", [1e4, 1e2])
def test_codec_error_bounds(signed, log_range):
    c = _Codec(signed, block=64, log_range=log_range)
    x = heavy_tailed(64 * 512, seed=1)
    if not signed:
        x = mx.abs(x)
    b = c.blocks(x)
    q, s = c.encode_blocks(b)
    d = c.decode_blocks(q, s)
    K = 127 if signed else 255
    r = log_range ** (1 / (K - 1 if signed else K))
    floor = s[:, None] / log_range  # smallest nonzero level of each block
    big = mx.abs(b) >= floor
    rel = mx.abs(d - b) / mx.maximum(mx.abs(b), 1e-38)
    assert mx.all(mx.where(big, rel <= (r - 1) / 2 * (1 + 1e-4), True)).item()
    err_small = mx.abs(d - b)
    lim = floor / 2 if signed else floor
    assert mx.all(mx.where(big, True, err_small <= lim * (1 + 1e-4))).item()
    assert mx.all(mx.sign(d) * mx.sign(b) >= 0).item()  # never flips a sign
    if not signed:
        assert mx.all(d >= b * (1 - (r - 1) / 2) - 1e-38).item()  # sub-floor values clamp UP
    # block maxima are exact
    amax = mx.argmax(mx.abs(b), axis=1)
    rows = mx.arange(b.shape[0])
    assert mx.array_equal(d[rows, amax], b[rows, amax]).item()


def test_codec_zero_and_linear_map():
    c = _Codec(True, block=64)
    q, s = c.encode(mx.zeros((128,)))
    assert mx.array_equal(c.decode(q, s, (128,)), mx.zeros((128,))).item()
    lin = _Codec(True, block=64, log_range=None)
    x = mx.random.normal((64 * 32,))
    b = lin.blocks(x)
    q, s = lin.encode_blocks(b)
    err = mx.abs(lin.decode_blocks(q, s) - b)
    assert mx.all(err <= s[:, None] / 127 / 2 * (1 + 1e-5)).item()


def test_codec_stochastic_rounding_is_unbiased():
    c = _Codec(False, block=64)
    x = mx.abs(heavy_tailed(64 * 4, seed=3)) * 0.5 + 1e-3
    b = c.blocks(x)
    keys = mx.random.split(mx.random.key(0), 2000)
    acc = mx.zeros(b.shape)
    for i in range(2000):
        q, s = c.encode_blocks(b, keys[i])
        acc = acc + c.decode_blocks(q, s)
        if i % 100 == 0:
            mx.eval(acc)
    mean = acc / 2000
    floor = mx.max(b, axis=1, keepdims=True) / 1e4
    ok = b >= floor
    # one draw has error <= one grid step (<= 3.7% of x); the mean of 2000 is far tighter
    assert mx.all(mx.where(ok, mx.abs(mean - b) / b < 4e-3, True)).item()


# ---------------------------------------------------------------- 8-bit Adam

def test_adam8bit_state_bytes():
    model = build_model(dict(TINY, hidden_size=128, head_dim=32), mx.float32)
    tr = LayerwiseTrainer(model, lambda: Adam8bit(1e-3), compile=False)
    inputs, targets = data(1, 16)
    tr.step(inputs, targets)
    want = 0
    n_q = n_small = 0
    for _, p in tree_flatten(model.parameters()):
        if p.size >= 4096:
            nb = -(-p.size // 64)
            want += 2 * (nb * 64 + 4 * nb)
            n_q += p.size
        else:
            want += 2 * 4 * p.size
            n_small += p.size
    assert tr.state_nbytes() == want
    assert n_small < 0.01 * (n_q + n_small)
    # all tensors here are multiples of 64: exactly 1 + 4/64 bytes per element per state
    assert want - 8 * n_small == pytest.approx(2 * 1.0625 * n_q)
    bf16 = LayerwiseTrainer(model, lambda: AdamTyped(1e-3), compile=False)
    bf16.step(inputs, targets)
    assert bf16.state_nbytes() == 4 * (n_q + n_small)


def tiny_lm_curve(make, steps=200, lr=1e-3):
    mx.random.seed(1)
    pool = mx.random.randint(0, V, (64, 33))
    model = build_model(TINY, mx.float32, seed=0)
    tr = LayerwiseTrainer(model, lambda: make(lr), compile=True)
    out = []
    for s in range(steps):
        b = pool[(s * 8) % 64:(s * 8) % 64 + 8]
        out.append(tr.step(b[:, :-1], b[:, 1:])["loss"])
    return out


def test_adam8bit_tracks_fp32_adam_tiny_lm(capsys):
    """200 steps, batches of 8 from 64 random sequences (T=32), lr 1e-3, every state
    8-bit (min_8bit_size=0). Numbers when written (MLX 0.32.5, CPU): fp32 6.688 -> 0.324,
    8-bit 6.688 -> 0.293; max relative gap over the 200 losses 0.099; bf16 states: 0.011."""
    ref = tiny_lm_curve(lambda lr: AdamTyped(lr, state_dtype=mx.float32))
    q8 = tiny_lm_curve(lambda lr: Adam8bit(lr, min_8bit_size=0))
    gap = [abs(a - b) / b for a, b in zip(q8, ref)]
    with capsys.disabled():
        print(f"\n[tiny LM] fp32 {ref[0]:.4f}->{ref[-1]:.4f}  8bit {q8[0]:.4f}->{q8[-1]:.4f}  "
              f"max rel gap {max(gap):.4f}  mean rel gap {sum(gap)/len(gap):.4f}")
    assert ref[-1] < 0.1 * ref[0]  # it learned
    assert max(gap[:100]) < 0.05
    assert max(gap) < 0.2
    assert abs(sum(q8[-20:]) - sum(ref[-20:])) / sum(ref[-20:]) < 0.15


def regression_curve(make, steps=200, lr=1e-2):
    """Standalone use (nn.value_and_grad + opt.update): least squares whose input
    features span 4 decades of scale, so gradient magnitudes inside a block do too."""
    mx.random.seed(2)
    X = mx.random.normal((512, 256)) * (10.0 ** mx.random.uniform(-3, 1, (256,)))
    Y = X @ (mx.random.normal((256, 64)) * 0.1) + 0.01 * mx.random.normal((512, 64))
    lin = nn.Linear(256, 64)
    opt = make(lr)
    vg = nn.value_and_grad(lin, lambda m, x, y: nn.losses.mse_loss(m(x), y))
    out = []
    for s in range(steps):
        sl = slice((s * 64) % 512, (s * 64) % 512 + 64)
        l, g = vg(lin, X[sl], Y[sl])
        opt.update(lin, g)
        mx.eval(lin.parameters(), opt.state)
        out.append(l.item())
    return out


def test_adam8bit_standalone_regression_and_why_log(capsys):
    """Log map tracks fp32 Adam; a linear 8-bit map (same blocks) diverges, because
    small sqrt(v) entries round to 0 and their step becomes m / eps."""
    ref = regression_curve(lambda lr: AdamTyped(lr, state_dtype=mx.float32))
    q8 = regression_curve(lambda lr: Adam8bit(lr, min_8bit_size=0))
    lin = regression_curve(lambda lr: Adam8bit(lr, min_8bit_size=0, m_range=None, v_range=None))
    with capsys.disabled():
        print(f"\n[regression] fp32 {ref[0]:.4f}->{ref[-1]:.5f}  8bit-log ->{q8[-1]:.5f}  "
              f"8bit-linear ->{lin[-1]:.5f}  (mean of last 20: {sum(ref[-20:])/20:.5f} / "
              f"{sum(q8[-20:])/20:.5f} / {sum(lin[-20:])/20:.5f})")
    assert ref[-1] < 1e-3 * ref[0]
    assert sum(q8[-20:]) < 1.5 * sum(ref[-20:])
    assert sum(lin[-20:]) > 10 * sum(ref[-20:])


@pytest.mark.parametrize("compile", [False, True])
@pytest.mark.parametrize("stochastic", [False, True])
def test_adam8bit_compile_and_rounding_modes_run(compile, stochastic):
    inputs, targets = data(2, 16)
    model = build_model(cfg(), mx.float32)
    tr = LayerwiseTrainer(model, lambda: Adam8bit(3e-3, compile=compile, stochastic=stochastic,
                                                   min_8bit_size=0), compile=compile)
    losses = [tr.step(inputs, targets)["loss"] for _ in range(10)]
    assert all(math.isfinite(x) for x in losses) and losses[-1] < losses[0]


def test_bf16_model_runs():
    model = build_model(cfg(), mx.bfloat16)
    inputs, targets = data(2, 16)
    tr = LayerwiseTrainer(model, lambda: Adam8bit(1e-3), compile=True)
    out = [tr.step(inputs, targets) for _ in range(3)]
    assert all(math.isfinite(o["loss"]) for o in out)
    assert all(p.dtype == mx.bfloat16 for _, p in tree_flatten(model.parameters()))


# ---------------------------------------------------------------- arithmetic

def test_qwen3_1_7b_param_count():
    c = param_counts(QWEN3_1_7B)
    assert c["total"] == 1_720_574_976
    assert c["total"] - c["embed"] == 1_409_410_048
    m = memory_arithmetic(QWEN3_1_7B, B=1, T=1024)
    assert m["weights"] == 2 * c["total"]
    assert m["adam_states_8bit"] < 0.55 * m["adam_states_bf16"]


def test_qwen3_arch_3b_param_count_and_flops():
    """3B config: Qwen3 block with Qwen2.5-3B sizes; the count is from the shapes."""
    from arena.big_ft import configs
    from arena.mfu import layer_weights, step_flops

    assert configs()["3b"] is QWEN3_ARCH_3B
    c = param_counts(QWEN3_ARCH_3B)
    assert c["layer"] == 77_074_688 and c["L"] == 36
    assert c["embed"] == 311_164_928
    assert c["total"] == 3_085_855_744
    # mfu counts the matmul weights (no norms) plus the tied head once
    w = 36 * layer_weights(QWEN3_ARCH_3B) + c["embed"]
    assert w == c["total"] - 36 * sum(c["layer_small"]) - c["D"]
    T = 1024
    attn = 3 * 2.0 * T * T * 16 * 128 * 36
    assert step_flops("full", T, 1, QWEN3_ARCH_3B) == 6.0 * T * w + attn
    m = memory_arithmetic(QWEN3_ARCH_3B, B=1, T=T)
    assert m["weights"] == 2 * c["total"]
    assert 2.12 * c["total"] < m["adam_states_8bit"] < 2.13 * c["total"]


def test_qwen3_arch_3b_builds_one_layer_cpu():
    """mlx-lm's Qwen3 accepts the 3B shapes (one layer, small vocab, so it stays cheap)."""
    cfg = dict(QWEN3_ARCH_3B, num_hidden_layers=1, vocab_size=256)
    model = build_model(cfg, mx.bfloat16)
    n = sum(v.size for _, v in tree_flatten(model.parameters()))
    assert n == param_counts(cfg)["total"]

"""End-to-end training-step benchmark: one model, mlx-lm's own training step.

Builds a model with Qwen3-0.6B's published shapes (random weights: time and
memory don't depend on the values, and nothing is downloaded), then times the
training step exactly as `mlx_lm.tuner.trainer.train` builds it: the loss
function, nn.value_and_grad, Adam, and mx.compile over model/optimizer state.

  python -m arena.train_step --mode full --seq 2048            # one config, JSON line on stdout
  python -m arena.train_step --sweep --out results/train/x.json  # every config, one subprocess each

Modes: full (every weight trained) or lora (mlx-lm's defaults: last 16 layers,
rank 8, scale 20). Losses: mlx_lm (mlx-lm's default_loss: full [B, T, V]
logits), chunked_ckpt (open mlx-lm PR #1983: head + loss in checkpointed chunks,
pure MLX) or fused (our linear + cross-entropy kernel; see fused_loss below).
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time

QWEN3_0_6B = dict(  # Qwen/Qwen3-0.6B config.json
    model_type="qwen3", hidden_size=1024, num_hidden_layers=28, intermediate_size=3072,
    num_attention_heads=16, num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6,
    vocab_size=151936, max_position_embeddings=40960, rope_theta=1000000.0,
    tie_word_embeddings=True,
)
SWAP_LIMIT = 256 << 20  # swapping more than this during the timed steps = "does not fit"


def parse_knobs(spec):
    """'a=1,b=True,c=atomic' -> {'a': 1, 'b': True, 'c': 'atomic'}"""
    def val(v):
        if v in ("True", "False"):
            return v == "True"
        try:
            return int(v)
        except ValueError:
            return v

    return {k: val(v) for k, v in (kv.split("=") for kv in spec.split(","))} if spec else {}


def use_our_attention(config="", module="attention"):
    """Route mlx-lm Qwen3's causal self-attention (no KV cache, i.e. training)
    through arena.attention (MLX forward + our FlashAttention-2-style backward)."""
    import mlx_lm.models.qwen3 as q3

    import mlx.core as mx

    import importlib

    _m = importlib.import_module(f"arena.{module}")
    attention, set_config = _m.attention, _m.set_config

    if config:
        for dt in (mx.bfloat16, mx.float16):
            set_config(dt, **parse_knobs(config))
    orig = q3.scaled_dot_product_attention

    def sdpa(queries, keys, values, cache, scale, mask, sinks=None):
        if cache is None and sinks is None and isinstance(mask, str) and mask == "causal" \
                and queries.shape[2] == keys.shape[2]:
            return attention(queries, keys, values, scale)
        return orig(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)

    q3.scaled_dot_product_attention = sdpa


def build(mode, dtype):
    import mlx.core as mx
    from mlx_lm.models.qwen3 import Model, ModelArgs

    model = Model(ModelArgs(**QWEN3_0_6B))
    model.set_dtype(getattr(mx, dtype))
    if mode == "lora":
        from mlx_lm.tuner.utils import linear_to_lora_layers

        model.freeze()
        linear_to_lora_layers(model, 16, {"rank": 8, "scale": 20.0, "dropout": 0.0})
    mx.eval(model.parameters())
    return model


def mlx_lm_loss(model, batch, lengths):
    from mlx_lm.tuner.trainer import default_loss

    return default_loss(model, batch, lengths)


def run_one(a):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from functools import partial
    from mlx.utils import tree_flatten
    from mlx_lm.utils import maybe_set_recommended_wired_limit

    from arena.harness import phys_footprint, swapped_out_bytes

    maybe_set_recommended_wired_limit()
    if a.cache_limit_mb is not None:
        # MLX keeps freed buffers for reuse; its peak counter doesn't count them, but the OS
        # does. Measured: 0 cuts the real footprint by 1.9-3.0 GiB at long lengths.
        mx.set_cache_limit(int(a.cache_limit_mb * 2**20))
    if a.attn == "ours":
        use_our_attention(a.attn_config, a.attn_module)
    mx.random.seed(0)
    model = build(a.mode, a.dtype)
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    optimizer = optim.Adam(learning_rate=1e-5)
    loss_fn = {"mlx_lm": mlx_lm_loss, "fused": fused_loss, "chunked_ckpt": chunked_ckpt_loss, "seq_ce": seq_ce_loss, "cce": cce_loss,
               "cce_dev": partial(cce_loss, module="arena.cce_dev")}[a.loss]
    if a.grad_checkpoint:
        from mlx_lm.tuner.trainer import grad_checkpoint

        grad_checkpoint(model.layers[0])
    loss_value_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state, mx.random.state]

    def step_fn(batch, lengths):
        (lvalue, toks), grad = loss_value_and_grad(model, batch, lengths)
        optimizer.update(model, grad)
        return lvalue, toks

    if a.loss == "fused":
        a.compile = False  # our fused loss syncs between chunks; mx.compile forbids that
    step = partial(mx.compile, inputs=state, outputs=state)(step_fn) if a.compile else step_fn

    if a.offload_opt:
        # Adam's m and v (2 x the trainable parameters) live on the SSD between steps:
        # forward + backward run without them, then the update loads, applies and saves.
        # Same arithmetic as the in-memory step. Writes 2 x trainable bytes per step.
        from mlx.utils import tree_unflatten

        from arena.harness import require_external_disk

        require_external_disk(a.offload_opt)
        opt_path = os.path.join(a.offload_opt, f"adam-state-{os.getpid()}.safetensors")
        grad_state = [model.state, mx.random.state]

        def grad_fn(batch, lengths):
            (lvalue, toks), grad = loss_value_and_grad(model, batch, lengths)
            return lvalue, toks, grad

        grad_step = partial(mx.compile, inputs=grad_state, outputs=grad_state)(grad_fn) if a.compile else grad_fn

        def step(batch, lengths):
            lvalue, toks, grad = grad_step(batch, lengths)
            mx.eval(lvalue, grad)
            if os.path.exists(opt_path):
                loaded = mx.load(opt_path)
                optimizer.state = tree_unflatten([(k, loaded.get(k, v)) for k, v in tree_flatten(optimizer.state)])
            optimizer.update(model, grad)
            del grad
            flat = tree_flatten(optimizer.state)
            mx.eval([v for _, v in flat], model.parameters())
            mx.save_safetensors(opt_path, {k: v for k, v in flat if v.size > 1})
            optimizer.state = tree_unflatten([(k, v if v.size <= 1 else mx.zeros((), v.dtype)) for k, v in flat])
            return lvalue, toks

    B, T = a.batch, a.seq
    batch = mx.random.randint(0, QWEN3_0_6B["vocab_size"], (B, T + 1))
    lengths = mx.array([[0, T]] * B)  # every token is a target (mlx-lm's [offset, length] format)
    mx.eval(batch, lengths)

    def one():
        lv, toks = step(batch, lengths)
        mx.eval(state, lv)
        return lv.item()

    model.train()
    t0 = time.perf_counter()
    for _ in range(a.warmup):
        loss0 = one()
    warm_s = time.perf_counter() - t0
    mx.clear_cache()
    static = mx.get_active_memory()
    mx.reset_peak_memory()
    sw0 = swapped_out_bytes()
    times = []
    for _ in range(a.steps):
        t = time.perf_counter()
        loss = one()
        times.append(time.perf_counter() - t)
    sw1 = swapped_out_bytes()
    if a.offload_opt and os.path.exists(opt_path):
        os.remove(opt_path)
    swapped = (sw1 - sw0) if sw0 is not None and sw1 is not None else None
    med = statistics.median(times)
    return dict(
        mode=a.mode, loss_impl=a.loss, attn=a.attn, attn_config=a.attn_config, attn_module=a.attn_module, seq=T, batch=B, dtype=a.dtype, compile=a.compile,
        grad_checkpoint=a.grad_checkpoint, params=n_params, trainable_params=n_train,
        step_s_median=med, step_s_all=times, tokens_per_s=B * T / med,
        peak_bytes=mx.get_peak_memory(), static_bytes=static, warmup_s=warm_s,
        loss_first=loss0, loss_last=loss, swapped_out_bytes=swapped, cache_limit_mb=a.cache_limit_mb, offload_opt=bool(a.offload_opt),
        footprint_peak_bytes=(phys_footprint() or (None, None))[1],  # process lifetime max, as the OS counts it
        fits=bool(swapped is not None and swapped < SWAP_LIMIT), status="ok",
    )


def chunked_ckpt_loss(model, batch, lengths):
    """The loss from open mlx-lm PR #1983 (github.com/ml-explore/mlx-lm/pull/1983),
    copied as written: the LM head + cross-entropy run ARENA_CKPT_CHUNK tokens
    (default 512, the PR's main setting) at a time inside mx.checkpoint, so each
    chunk's logits are freed and recomputed in the backward pass. Pure MLX."""
    import mlx.core as mx
    import mlx.nn as nn

    chunk_size = int(os.environ.get("ARENA_CKPT_CHUNK", "512"))
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    hidden = model.model(inputs)
    steps = mx.arange(1, targets.shape[1] + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])
    ntoks = mask.sum()
    hidden = hidden.reshape(-1, hidden.shape[-1])
    targets = targets.reshape(-1)
    mask = mask.reshape(-1)
    head = model.model.embed_tokens if model.args.tie_word_embeddings else model.lm_head
    head_fn = getattr(head, "as_linear", head)

    def checkpointed_ce(t, m):
        def chunk_ce(params, h):
            head.update(params)
            ce = nn.losses.cross_entropy(head_fn(h), t) * m
            return ce.astype(mx.float32).sum()

        return mx.checkpoint(chunk_ce)

    params = head.trainable_parameters()
    ce = 0
    for i in range(0, targets.size, chunk_size):
        sl = slice(i, i + chunk_size)
        ce += checkpointed_ce(targets[sl], mask[sl])(params, hidden[sl])
    head.update(params)
    return ce / ntoks, ntoks


_CCE = {}


def cce_loss(model, batch, lengths, module="arena.cce"):
    """Cut-cross-entropy (arena/cce.py): Metal kernels that never build the [T, V]
    logits; the head gradient is accumulated tile by tile. Every position is a
    target here (lengths = [0, T])."""
    import mlx.core as mx

    import importlib

    make_cce = importlib.import_module(module).make_cce
    inputs, targets = batch[:, :-1], batch[:, 1:]
    hidden = model.model(inputs)
    head = model.model.embed_tokens if model.args.tie_word_embeddings else model.lm_head
    head_grad = "weight" in head.trainable_parameters()
    knobs = os.environ.get("ARENA_CCE_CONFIG", "")  # e.g. "bwd=atomic"
    key = (module, head_grad, knobs)
    if key not in _CCE:
        _CCE[key] = make_cce(head_grad=head_grad, **parse_knobs(knobs))
    h = hidden.reshape(-1, hidden.shape[-1])
    return _CCE[key](h, head.weight, targets.reshape(-1)), mx.array(targets.size)


_SEQ = {}


def seq_ce_loss(model, batch, lengths):
    """LM head + cross-entropy in chunks that run strictly one after another
    (arena/seq_loss.py): peak memory is one chunk's logits, not all of them.
    Chunk size from ARENA_CKPT_CHUNK (default 512). Every position is a target in
    this benchmark (lengths = [0, T]); a padding mask would need per-row weights."""
    import mlx.core as mx

    from arena.seq_loss import make_seq_ce

    chunk = int(os.environ.get("ARENA_CKPT_CHUNK", "512"))
    inputs, targets = batch[:, :-1], batch[:, 1:]
    hidden = model.model(inputs)
    head = model.model.embed_tokens if model.args.tie_word_embeddings else model.lm_head
    head_grad = "weight" in head.trainable_parameters()
    key = (chunk, head_grad)
    if key not in _SEQ:
        _SEQ[key] = make_seq_ce(chunk=chunk, head_grad=head_grad)
    h = hidden.reshape(-1, hidden.shape[-1])
    ntoks = mx.array(targets.size)
    return _SEQ[key](h, head.weight, targets.reshape(-1)), ntoks


_LCE = None


def fused_loss(model, batch, lengths):
    """mlx-lm's default_loss with the LM head + cross-entropy replaced by our
    fused kernel (arena.fused): the [B, T, V] logits are never materialized.
    Only supports the all-tokens mask this benchmark uses."""
    import mlx.core as mx

    from arena.fused import make_linear_cross_entropy

    global _LCE
    head = model.model.embed_tokens if model.args.tie_word_embeddings else model.lm_head
    W = head.weight
    frozen = "weight" not in head.trainable_parameters()  # LoRA: the head is frozen
    if _LCE is None:
        chunk = int(os.environ.get("ARENA_FLCE_CHUNK", "256"))
        _LCE = make_linear_cross_entropy(chunk, W=W if frozen else None)
    inputs, targets = batch[:, :-1], batch[:, 1:]
    h = model.model(inputs)
    B, T, D = h.shape
    if frozen:
        loss = _LCE(h.reshape(B * T, D), targets.reshape(-1))
    else:
        loss = _LCE(h.reshape(B * T, D), W, targets.reshape(-1))
    return loss, mx.array(B * T)


def machine():
    import mlx.core as mx
    import mlx_lm

    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    return dict(chip=info["device_name"], memory_bytes=info["memory_size"],
                max_recommended_working_set=info["max_recommended_working_set_size"],
                macos=platform.mac_ver()[0], mlx=mx.__version__, mlx_lm=mlx_lm.__version__,
                python=platform.python_version())


def sweep(a):
    rows = []
    for mode in a.modes.split(","):
        for loss in a.losses.split(","):
            for seq in [int(s) for s in a.seqs.split(",")]:
                cmd = [sys.executable, "-m", "arena.train_step", "--mode", mode, "--loss", loss,
                       "--seq", str(seq), "--batch", str(a.batch), "--steps", str(a.steps),
                       "--dtype", a.dtype] + (["--grad-checkpoint"] if a.grad_checkpoint else []) + ([] if a.compile else ["--no-compile"]) + ["--attn", a.attn] + (["--attn-config", a.attn_config] if a.attn_config else []) + ["--attn-module", a.attn_module] + ([] if a.cache_limit_mb is None else ["--cache-limit-mb", str(a.cache_limit_mb)]) + (["--offload-opt", a.offload_opt] if a.offload_opt else [])
                t = time.perf_counter()
                try:
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
                    line = [l for l in p.stdout.splitlines() if l.startswith("{")]
                    row = json.loads(line[-1]) if line else dict(
                        status="error", error=(p.stderr.strip().splitlines() or ["?"])[-1][:300])
                except subprocess.TimeoutExpired:
                    row = dict(status="timeout", error=f"over {a.timeout}s")
                row.update(mode=mode, loss_impl=loss, seq=seq, batch=a.batch, wall_s=time.perf_counter() - t)
                rows.append(row)
                ok = row["status"] == "ok"
                print(f"{mode:5s} {loss:7s} T={seq:5d} " + (
                    f"{row['step_s_median']*1e3:8.1f} ms/step {row['tokens_per_s']:7.0f} tok/s "
                    f"peak {row['peak_bytes']/2**30:5.2f} GiB swap {row['swapped_out_bytes']/2**20:6.0f} MiB"
                    f"{'' if row['fits'] else '  DOES NOT FIT'}" if ok else f"{row['status']}: {row.get('error')}"),
                    flush=True)
                if not ok or not row["fits"]:
                    break  # longer sequences won't fit either
    out = dict(timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"), machine=machine(), model="Qwen3-0.6B shapes, random weights",
               settings=vars(a), rows=rows)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        print("# wrote", a.out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="full", choices=["full", "lora"])
    p.add_argument("--loss", default="mlx_lm", choices=["mlx_lm", "fused", "chunked_ckpt", "seq_ce", "cce", "cce_dev"])
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--attn", default="mlx", choices=["mlx", "ours"])
    p.add_argument("--attn-module", default="attention", help="arena.<module> for --attn ours")
    p.add_argument("--attn-config", default="", help="knobs for arena.attention, e.g. fwd=own,dq_mode=atomic")
    p.add_argument("--offload-opt", default="", help="directory: keep Adam state on disk between steps")
    p.add_argument("--cache-limit-mb", type=float, default=None, help="mx.set_cache_limit (MiB); default: MLX's")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--modes", default="full,lora")
    p.add_argument("--losses", default="mlx_lm")
    p.add_argument("--seqs", default="512,1024,2048,4096,8192,16384")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--out")
    a = p.parse_args()
    if a.sweep:
        sweep(a)
    else:
        print(json.dumps(run_one(a)))


if __name__ == "__main__":
    main()

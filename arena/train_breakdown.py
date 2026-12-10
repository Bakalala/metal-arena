"""Where does a training step's time and memory go? Isolated component timing.

Times each part of a Qwen3-0.6B-shaped training step on its own, at the same
shapes as arena.train_step, each compiled with mx.compile like mlx-lm's step:

  body       model.model forward + backward (all transformer layers + final norm),
             with a cheap stand-in loss sum(h * r) so the head is excluded
  head_loss  LM head + cross-entropy forward + backward, given the hidden states
             (mlx-lm's way: full [T, V] logits), or our fused kernel (--fused)
  optimizer  Adam update over all parameters, given gradients
  attn_x28   one layer's attention half (norm + attention + residual), fwd+bwd, x 28
  mlp_x28    one layer's MLP half (norm + SwiGLU MLP + residual), fwd+bwd, x 28

Isolated parts don't sum exactly to a full step (no overlap between parts,
separate peaks); compare their sum with the full-step time from arena.train_step.

  python -m arena.train_breakdown --seq 4096 [--mode full|lora]
"""
import argparse
import json
import statistics
import time


def timeit(fn, warmup=2, reps=5):
    import mlx.core as mx

    for _ in range(warmup):
        mx.eval(fn())
    mx.clear_cache()
    mx.reset_peak_memory()
    base = mx.get_active_memory()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval(fn())
        ts.append(time.perf_counter() - t)
    return dict(s=statistics.median(ts), peak_extra_bytes=mx.get_peak_memory() - base)


def main():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm.utils import maybe_set_recommended_wired_limit

    from arena.train_step import QWEN3_0_6B, build

    p = argparse.ArgumentParser()
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--mode", default="full", choices=["full", "lora"])
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--fused", action="store_true", help="also time our fused head+loss")
    p.add_argument("--attn", default="mlx", choices=["mlx", "ours"])
    a = p.parse_args()
    if a.attn == "ours":
        from arena.train_step import use_our_attention

        use_our_attention()

    maybe_set_recommended_wired_limit()
    mx.random.seed(0)
    model = build(a.mode, a.dtype)
    T, D, V = a.seq, QWEN3_0_6B["hidden_size"], QWEN3_0_6B["vocab_size"]
    dt = getattr(mx, a.dtype)
    tok = mx.random.randint(0, V, (1, T + 1))
    inputs, targets = tok[:, :-1], tok[:, 1:]
    r = mx.random.normal((1, T, D)).astype(dt)
    mx.eval(tok, r)
    out = {}

    # body
    def body_loss(model, x):
        return (model.model(x) * r).astype(mx.float32).sum()

    _bvg = nn.value_and_grad(model, body_loss)
    body_vg = mx.compile(lambda x: _bvg(model, x), inputs=[model.state], outputs=[model.state])
    out["body"] = timeit(lambda: body_vg(inputs))

    # head + loss, mlx-lm style (the tied embedding is the LM head)
    W = model.model.embed_tokens.weight
    h = (mx.random.normal((1, T, D))).astype(dt)
    mx.eval(h)

    def head_naive(h, W):
        logits = h @ W.T
        return nn.losses.cross_entropy(logits, targets).astype(mx.float32).mean()

    head_vg = mx.compile(mx.value_and_grad(head_naive, argnums=(0, 1)))
    out["head_loss"] = timeit(lambda: head_vg(h, W))
    if a.fused:
        from arena.fused import make_linear_cross_entropy

        lce = make_linear_cross_entropy()
        fused_vg = mx.value_and_grad(lambda h, W: lce(h.reshape(T, D), W, targets.reshape(-1)), argnums=(0, 1))
        out["head_loss_fused"] = timeit(lambda: fused_vg(h, W))

    # optimizer: Adam over the trainable parameters, gradients = parameters' shapes
    opt = optim.Adam(learning_rate=1e-5)
    grads = tree_map(lambda x: mx.ones_like(x) * 1e-3, model.trainable_parameters())
    mx.eval(grads)
    opt.init(model.trainable_parameters())
    state = [model.state, opt.state]

    upd =mx.compile(lambda g: (opt.update(model, g), mx.array(0))[1], inputs=state, outputs=state)
    out["optimizer"] = timeit(lambda: (upd(grads), state)[1])

    # attention half and MLP half of one layer, fwd+bwd, x number of layers
    layer = model.model.layers[-1]
    L = len(model.model.layers)
    x = (mx.random.normal((1, T, D))).astype(dt)
    mask = "causal"
    mx.eval(x)

    def attn_half(layer, x):
        return ((x + layer.self_attn(layer.input_layernorm(x), mask)) * r).astype(mx.float32).sum()

    def mlp_half(layer, x):
        return ((x + layer.mlp(layer.post_attention_layernorm(x))) * r).astype(mx.float32).sum()

    for name, f in (("attn", attn_half), ("mlp", mlp_half)):
        _vg = nn.value_and_grad(layer, f)
        vg = mx.compile(lambda x, _vg=_vg: _vg(layer, x), inputs=[layer.state], outputs=[layer.state])
        t = timeit(lambda: vg(x))
        out[f"{name}_x{L}"] = dict(s=t["s"] * L, peak_extra_bytes=t["peak_extra_bytes"], per_layer_s=t["s"])

    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(json.dumps(dict(seq=T, mode=a.mode, attn=a.attn, dtype=a.dtype, trainable_params=n_train, parts=out)))


if __name__ == "__main__":
    main()

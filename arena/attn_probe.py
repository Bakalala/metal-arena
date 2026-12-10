"""Attention forward + backward in MLX at Qwen3-0.6B head shapes: time and memory.

Questions: does mx.fast.scaled_dot_product_attention's backward skip the
masked half of a causal mask (causal time ~ half of no-mask time)? Does it
store the [heads, T, T] attention matrix for the backward pass (peak memory
growing with T^2)? Compared with a plain (softmax(QK^T) V) implementation.

  python -m arena.attn_probe --seqs 512,1024,2048,4096,8192
"""
import argparse
import json
import statistics
import time


def main():
    import mlx.core as mx

    p = argparse.ArgumentParser()
    p.add_argument("--seqs", default="512,1024,2048,4096,8192")
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--impls", default="sdpa_causal,sdpa_nomask,naive_causal")
    p.add_argument("--module", default="attention", help="ours: arena.<module> (attention or attention_dev)")
    p.add_argument("--layout", default="contig", choices=["contig", "model"],
                   help="model: q/k/v and the output gradient are [B,T,H,d] transposed to [B,H,T,d], as in mlx-lm")
    p.add_argument("--config", default="", help="ours: knobs for arena.attention.set_config, e.g. dq_bk=32,dkv_bq=16")
    a = p.parse_args()
    if a.config:
        import importlib

        A = importlib.import_module(f"arena.{a.module}")

        def val(v):
            if v in ("True", "False"):
                return v == "True"
            try:
                return int(v)
            except ValueError:
                return v

        A.set_config(getattr(mx, a.dtype), **{k: val(v) for k, v in (kv.split("=") for kv in a.config.split(","))})
    dt = getattr(mx, a.dtype)
    H, KV, d = a.heads, a.kv_heads, a.head_dim
    rows = []
    for T in [int(s) for s in a.seqs.split(",")]:
        if a.layout == "model":
            tr = lambda x: x.transpose(0, 2, 1, 3)
            q = tr((mx.random.normal((1, T, H, d)) * 0.5).astype(dt))
            k = tr((mx.random.normal((1, T, KV, d)) * 0.5).astype(dt))
            v = tr((mx.random.normal((1, T, KV, d)) * 0.5).astype(dt))
            r = tr(mx.random.normal((1, T, H, d)).astype(dt))
        else:
            q = (mx.random.normal((1, H, T, d)) * 0.5).astype(dt)
            k = (mx.random.normal((1, KV, T, d)) * 0.5).astype(dt)
            v = (mx.random.normal((1, KV, T, d)) * 0.5).astype(dt)
            r = mx.random.normal((1, H, T, d)).astype(dt)
        mx.eval(q, k, v, r)
        scale = d ** -0.5

        def fast(mask):
            def f(q, k, v):
                o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
                return (o * r).astype(mx.float32).sum()
            return f

        def naive(q, k, v):
            kk = mx.repeat(k, H // KV, axis=1)
            vv = mx.repeat(v, H // KV, axis=1)
            s = (q * scale) @ kk.transpose(0, 1, 3, 2)
            causal = mx.triu(mx.full((T, T), -mx.inf, dtype=s.dtype), k=1)
            o = mx.softmax((s + causal).astype(mx.float32), axis=-1).astype(dt) @ vv
            return (o * r).astype(mx.float32).sum()

        def ours(q, k, v):
            import importlib

            attention = importlib.import_module(f"arena.{a.module}").attention
            return (attention(q, k, v, scale) * r).astype(mx.float32).sum()

        impls = {"sdpa_causal": fast("causal"), "sdpa_nomask": fast(None), "naive_causal": naive, "ours_causal": ours}
        for name in a.impls.split(","):
            f = impls[name]
            for part, fn in (("fwd", mx.compile(f)), ("fwd_bwd", mx.compile(mx.value_and_grad(f, argnums=(0, 1, 2))))):
                try:
                    for _ in range(2):
                        mx.eval(fn(q, k, v))
                    mx.clear_cache()
                    mx.reset_peak_memory()
                    base = mx.get_active_memory()
                    ts = []
                    for _ in range(5):
                        t = time.perf_counter()
                        mx.eval(fn(q, k, v))
                        ts.append(time.perf_counter() - t)
                    row = dict(T=T, impl=name, part=part, module=a.module, layout=a.layout, config=a.config, ms=statistics.median(ts) * 1e3,
                               peak_extra_mib=(mx.get_peak_memory() - base) / 2**20)
                except Exception as e:  # noqa: BLE001
                    row = dict(T=T, impl=name, part=part, error=str(e)[:160])
                rows.append(row)
                print(json.dumps(row), flush=True)
        del q, k, v, r
        mx.clear_cache()


if __name__ == "__main__":
    main()

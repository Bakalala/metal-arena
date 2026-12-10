"""Peak memory and time of the LM head + loss alone, forward + backward, per loss variant.

Isolates why mlx-lm PR #1983's chunked loss lowers peak memory for LoRA (frozen
head) but raises it for a full fine-tune (trainable tied head): with a trainable
head, each chunk contributes its own [V, D] weight gradient.

  python -m arena.head_mem --seqs 2048,4096,8192
Prints one JSON line per (variant, trainable head, T).
"""
import argparse
import json
import statistics
import time


def main():
    import mlx.core as mx
    import mlx.nn as nn


    p = argparse.ArgumentParser()
    p.add_argument("--seqs", default="2048,4096,8192")
    p.add_argument("--dim", type=int, default=1024)
    p.add_argument("--vocab", type=int, default=151936)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--variants", default="naive,chunked,sequential,cce")
    p.add_argument("--cce-config", default="", help="knobs for arena.cce.make_cce, e.g. bwd=atomic,dw_slots=128")
    p.add_argument("--heads", default="frozen,trained")
    p.add_argument("--dev-config", default=None, help="knobs for arena.cce_dev.make_cce (default: --cce-config)")
    a = p.parse_args()
    D, V, C = a.dim, a.vocab, a.chunk
    dt = mx.bfloat16

    def naive(h, W, t):
        return nn.losses.cross_entropy(h @ W.T, t).astype(mx.float32).mean()

    def chunked(h, W, t):
        # PR #1983's pattern: per chunk, checkpointed (logits -> CE), summed.
        T = h.shape[0]

        def piece(tc):  # targets closed over: checkpoint differentiates all its arguments
            @mx.checkpoint
            def f(hc, W):
                return nn.losses.cross_entropy(hc @ W.T, tc).astype(mx.float32).sum()

            return f

        tot = mx.array(0.0)
        for s in range(0, T, C):
            tot = tot + piece(t[s:s + C])(h[s:s + C], W)
        return tot / T

    for T in [int(s) for s in a.seqs.split(",")]:
        mx.random.seed(0)
        h = (mx.random.normal((T, D)) * 0.5).astype(dt)
        W = (mx.random.normal((V, D)) * 0.02).astype(dt)
        t = mx.random.randint(0, V, (T,))
        mx.eval(h, W, t)
        from arena.seq_loss import make_seq_ce

        seq_w = make_seq_ce(chunk=C, head_grad=True)
        seq_f = make_seq_ce(chunk=C, head_grad=False)
        from arena.cce import make_cce

        from arena.train_step import parse_knobs

        kn = parse_knobs(a.cce_config)
        cce_w, cce_f = make_cce(head_grad=True, **kn), make_cce(head_grad=False, **kn)
        names = [("naive", naive), ("chunked", chunked), ("sequential", None), ("cce", None)]
        if "cce_dev" in a.variants.split(","):  # dev copy of arena.cce (arena/cce_dev.py)
            from arena.cce_dev import make_cce as make_cce_dev

            dkn = kn if a.dev_config is None else parse_knobs(a.dev_config)
            dev_w, dev_f = make_cce_dev(head_grad=True, **dkn), make_cce_dev(head_grad=False, **dkn)
            names.append(("cce_dev", None))
        for name, f in names:
            for train_w in [h == "trained" for h in a.heads.split(",")]:
                if name not in a.variants.split(","):
                    continue
                if name == "cce":
                    cf = cce_w if train_w else cce_f
                    f = lambda h, W, t, cf=cf: cf(h, W, t)  # noqa: E731
                if name == "cce_dev":
                    cf = dev_w if train_w else dev_f
                    f = lambda h, W, t, cf=cf: cf(h, W, t)  # noqa: E731
                if name == "sequential":
                    sf = seq_w if train_w else seq_f
                    f = lambda h, W, t, sf=sf: sf(h, W, t)  # noqa: E731
                argn = (0, 1) if train_w else 0
                fn = mx.compile(mx.value_and_grad(f, argnums=argn))
                try:
                    mx.eval(fn(h, W, t))
                    mx.clear_cache()
                    mx.reset_peak_memory()
                    base = mx.get_active_memory()
                    ts = []
                    for _ in range(3):
                        t0 = time.perf_counter()
                        mx.eval(fn(h, W, t))
                        ts.append(time.perf_counter() - t0)
                    row = dict(T=T, variant=name, train_head=train_w, cce_config=(a.cce_config if name == "cce" else
                               (a.cce_config if a.dev_config is None else a.dev_config) if name == "cce_dev" else ""), ms=statistics.median(ts) * 1e3,
                               peak_extra_gib=(mx.get_peak_memory() - base) / 2**30)
                except Exception as e:  # noqa: BLE001
                    row = dict(T=T, variant=name, train_head=train_w, error=str(e)[:160])
                print(json.dumps(row), flush=True)
                mx.clear_cache()


if __name__ == "__main__":
    main()

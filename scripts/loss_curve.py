"""Loss curves of the layer-wise full fine-tune with different Adam state precisions.

Trains the same randomly initialised model on the same byte-level text, in the
same order, with fp32, bf16 or 8-bit Adam state, and logs the training loss
every step and a held-out loss every --eval-every steps. The question it answers:
does 8-bit Adam state change how training goes, compared with exact state?

Data: the Python standard library's .py source files, read as bytes (token id =
byte value, so no tokenizer is needed). Deterministic: files sorted by path, the
last --eval-windows windows held out.

  python scripts/loss_curve.py --config 0.6b --opt adam8 --steps 300 --out results/train/loss-curve.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import sysconfig
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def corpus_bytes(max_bytes: int) -> bytes:
    root = sysconfig.get_paths()["stdlib"]
    out, n = [], 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        dirnames[:] = [d for d in dirnames if d not in ("site-packages", "__pycache__", "test", "tests")]
        for f in sorted(filenames):
            if f.endswith(".py"):
                b = open(os.path.join(dirpath, f), "rb").read()
                out.append(b)
                n += len(b)
                if n >= max_bytes:
                    return b"".join(out)[:max_bytes]
    return b"".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="0.6b")
    p.add_argument("--opt", default="adam8", choices=["adam8", "adam8_linear", "adam_bf16", "adam_fp32", "muon8", "muon4", "muon_fp32"])
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-windows", type=int, default=16)
    p.add_argument("--loss", default="cce_dev", choices=["ce", "cce", "cce_dev"])
    p.add_argument("--attn", default="ours", choices=["mlx", "ours"])
    p.add_argument("--cache-limit-mb", type=float, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    import mlx.core as mx

    if a.cpu:
        mx.set_default_device(mx.cpu)
    if a.cache_limit_mb is not None:
        mx.set_cache_limit(int(a.cache_limit_mb * 2**20))
    from arena import big_ft

    if a.attn == "ours":
        from arena.train_step import use_our_attention

        use_our_attention()
    cfg = big_ft.configs()[a.config]
    T, B = a.seq, a.batch
    need = (a.steps * B + a.eval_windows) * (T + 1)
    data = corpus_bytes(need)
    if len(data) < need:
        raise SystemExit(f"corpus has {len(data)} bytes, need {need}")
    arr = mx.array(list(data), dtype=mx.int32)
    train_n = a.steps * B * (T + 1)
    held = arr[train_n:need].reshape(a.eval_windows, T + 1)

    model = big_ft.build_model(cfg, mx.bfloat16, seed=0)
    make_opt = {
        "adam8": lambda: big_ft.Adam8bit(a.lr),
        "adam8_linear": lambda: big_ft.Adam8bit(a.lr, m_range=None, v_range=None),  # negative control
        "adam_bf16": lambda: big_ft.AdamTyped(a.lr, state_dtype=mx.bfloat16),
        "adam_fp32": lambda: big_ft.AdamTyped(a.lr, state_dtype=mx.float32),
        # Muon (int8 linear / fp32 momentum) for the layers, Adam8bit for the embedding
        "muon8": big_ft.muon_factory(a.lr, "int8_linear"),
        "muon4": big_ft.muon_factory(a.lr, "int4_linear"),  # 4-bit momentum, blocks of 128
        "muon_fp32": big_ft.muon_factory(a.lr, "fp32"),
    }[a.opt]
    loss_fn = big_ft.ce_loss if a.loss == "ce" else big_ft.metal_cce_loss(module=f"arena.{a.loss}")
    tr = big_ft.LayerwiseTrainer(model, make_opt, loss_fn=loss_fn, compile=True)

    def held_out():  # forward only: no gradients, no update
        tot = 0.0
        head = model.lm_head.weight if getattr(model, "lm_head", None) is not None else model.model.embed_tokens.weight
        for i in range(0, a.eval_windows, B):
            w = held[i:i + B]
            h = model.model(w[:, :-1])
            loss = loss_fn(h.reshape(-1, h.shape[-1]), head, w[:, 1:].reshape(-1))
            tot += float(loss.item()) * w.shape[0]
        return tot / a.eval_windows

    meta = dict(config=a.config, opt=a.opt, seq=T, batch=B, lr=a.lr, loss_impl=a.loss, attn=a.attn,
                data="python stdlib .py bytes", train_bytes=train_n)
    with open(a.out, "a") as f:
        t0 = time.perf_counter()
        for s in range(a.steps):
            w = arr[s * B * (T + 1):(s + 1) * B * (T + 1)].reshape(B, T + 1)
            out = tr.step(w[:, :-1], w[:, 1:])
            row = dict(meta, step=s + 1, loss=float(out["loss"].item() if hasattr(out["loss"], "item") else out["loss"]),
                       elapsed_s=time.perf_counter() - t0)
            if (s + 1) % a.eval_every == 0 or s == 0:
                row["held_out_loss"] = held_out()
                print(f"step {s + 1:4d}  loss {row['loss']:.4f}  held-out {row['held_out_loss']:.4f}  {row['elapsed_s']:.0f}s", flush=True)
            f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()

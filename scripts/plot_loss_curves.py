"""Plot held-out loss vs step from results/train/loss-curve-0.6b.jsonl (scripts/loss_curve.py),
plus the 4-bit Muon run in results/train/loss-curve-0.6b-muon4.jsonl when it exists.

  python scripts/plot_loss_curves.py [in.jsonl[,more.jsonl]] [out.png]
"""

import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = [  # fixed categorical order (blue, orange, aqua, yellow, magenta; validated with the dataviz palette script)
    ("adam_fp32", "Adam, fp32 state", "#257de0"),
    ("adam8", "Adam, 8-bit state", "#f47230"),
    ("muon_fp32", "Muon, fp32 momentum", "#00b894"),
    ("muon8", "Muon, 8-bit momentum", "#f2a600"),
    ("muon4", "Muon, 4-bit momentum", "#ee7fac"),
]


def main():
    default = ["results/train/loss-curve-0.6b.jsonl", "results/train/loss-curve-0.6b-muon4.jsonl"]
    srcs = sys.argv[1].split(",") if len(sys.argv) > 1 else [f for f in default if os.path.exists(f)]
    out = sys.argv[2] if len(sys.argv) > 2 else "docs/img/loss-curves-0.6b.png"
    pts = defaultdict(list)
    for src in srcs:
        for line in open(src):
            r = json.loads(line)
            if "held_out_loss" in r and r["step"] > 1 and r.get("lr", 3e-4) == 3e-4:
                pts[r["opt"]].append((r["step"], r["held_out_loss"]))
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    last = {}
    for key, label, color in SERIES:
        if key not in pts:
            continue
        xs, ys = zip(*sorted(pts[key]))
        ax.plot(xs, ys, color=color, lw=2, label=label, marker="o", ms=3)
        last[key] = (xs[-1], ys[-1])
    for fam, keys in (("Adam (fp32 and 8-bit)", ("adam_fp32", "adam8")), ("Muon (fp32 and 8-bit)", ("muon_fp32", "muon8")),
                      ("Muon, 4-bit", ("muon4",))):
        ends = [last[k] for k in keys if k in last]
        if ends:  # the two lines of a family overlap: one direct label per family
            ax.annotate(fam, (ends[0][0], sum(y for _, y in ends) / len(ends)), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8, color="#191919")
    ax.set_xlabel("step (2 x 1,024 tokens)", color="#666666")
    ax.set_ylabel("held-out loss (nats per byte)", color="#666666")
    ax.set_title("Qwen3-0.6B-shaped model, trained from random init on byte-level Python source",
                 fontsize=9, color="#191919", loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.set_xlim(0, 1250)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()

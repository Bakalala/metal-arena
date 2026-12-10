"""Spread of median times across repeated full runs.

    python scripts/repeatability.py results/repeat/*.json

For each (kernel, config, backend) that is ok in every run, prints the
spread (max/min - 1) of the per-run median times, and a summary.
"""
import json
import statistics
import sys
from collections import defaultdict


def main(paths):
    runs = [json.load(open(p)) for p in paths]
    times = defaultdict(list)
    for d in runs:
        for r in d["results"]:
            if r["status"] == "ok" and r.get("timing") and r["backend"] != "numpy":
                times[(r["kernel"], r["config"], r["backend"])].append(r["timing"]["median_s"])
    rows = [(k, (max(v) / min(v) - 1) * 100, v) for k, v in times.items() if len(v) == len(runs)]
    rows.sort(key=lambda x: -x[1])
    spreads = [s for _, s, _ in rows]
    print(f"{len(rows)} results ok in all {len(runs)} runs")
    print(f"spread of median time (max/min - 1): median {statistics.median(spreads):.1f}%, "
          f"90th pct {sorted(spreads)[int(0.9 * len(spreads))]:.1f}%, max {max(spreads):.1f}%")
    for t in (2, 5, 10):
        print(f"  within {t}%: {sum(s <= t for s in spreads)}/{len(spreads)}")
    print("largest spreads:")
    for (k, c, b), s, v in rows[:12]:
        print(f"  {k:22s} {c:10s} {b:14s} {s:5.1f}%  " + ", ".join(f"{x * 1e3:.3f}" for x in v) + " ms")


if __name__ == "__main__":
    main(sys.argv[1:])

"""python -m arena {hw, list, run, report}"""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import json
import sys
from pathlib import Path

from arena import hardware
from arena.backends import load_backends
from arena.harness import bench_one
from arena.kernels import REGISTRY


def cmd_hw(args):
    info = hardware.machine_info()
    print(json.dumps(info, indent=2))
    if args.measure:
        print(json.dumps(hardware.measure_ceilings(), indent=2))


def cmd_list(args):
    print("Kernels:")
    for k, s in REGISTRY.items():
        cfgs = ", ".join(c + ("*" if c in s.large else "") for c in s.configs)
        print(f"  {k:18s} [{s.category}] {s.description}\n  {'':18s} configs: {cfgs}")
    print("  (* = large, needs --large)\n\nBackends:")
    for b in load_backends():
        ok, reason = b.available()
        status = "available" if ok else f"unavailable: {reason}"
        ks = ", ".join(k for k in REGISTRY if ok and b.supports(k))
        print(f"  {b.name:14s} {status}\n  {'':14s} {ks}")


def _select(items, csv):
    if not csv:
        return list(items)
    want = csv.split(",")
    unknown = [w for w in want if w not in items]
    if unknown:
        sys.exit(f"unknown: {unknown}; choose from {list(items)}")
    return [i for i in items if i in want]


def cmd_run(args):
    backends = [b for b in load_backends() if not args.backends or b.name in args.backends.split(",")]
    kernels = _select(REGISTRY, args.kernels)
    info = hardware.machine_info()
    print(f"# {info['chip']} ({info['gpu_cores']}-core GPU, {info['memory_gb']} GB), {info['os']}", flush=True)
    ceilings = {}
    if not args.quick and not args.no_ceilings:
        print("# measuring ceilings ...", flush=True)
        ceilings = hardware.measure_ceilings()
        print("# " + json.dumps({k: round(v, 2) for k, v in ceilings.items() if isinstance(v, float)}), flush=True)
    results = []
    for k in kernels:
        spec = REGISTRY[k]
        if args.quick:
            cfgs = ["quick"]
        else:
            cfgs = [c for c in spec.configs if c != "quick" and (args.large or c not in spec.large)]
        if args.configs:
            cfgs = [c for c in cfgs if c in args.configs.split(",")]
        for cfg in cfgs:
            for b in backends:
                if b.name == "numpy" and not args.with_numpy:
                    continue
                r = bench_one(spec, cfg, b, ceilings=ceilings, timing=not args.quick)
                results.append(r)
                line = f"{k:17s} {cfg:8s} {b.name:14s} {r['status']:11s}"
                if r["status"] == "ok" and "timing" in r:
                    m = r["metrics"]
                    line += f" {r['timing']['median_s'] * 1e6:10.1f} us  {m['gbps']:7.1f} GB/s  {m['gflops']:9.1f} GFLOP/s"
                    if "pct_of_roofline" in m:
                        line += f"  {m['pct_of_roofline']:5.1f}% roofline"
                elif r["status"] in ("error", "unavailable"):
                    line += " " + r.get("message", "")[:120]
                elif r["status"] == "incorrect":
                    line += f" max_abs_err={r['correctness'].get('max_abs_err')}"
                print(line, flush=True)
                gc.collect()
    if ceilings:
        from arena.harness import roofline

        refined = hardware.refine_ceilings(results, ceilings)
        if refined != ceilings:
            print("# refined ceilings: " + json.dumps({k: (round(v, 2) if isinstance(v, float) else v)
                                                      for k, v in refined.items() if "source" in k or "peak" in k}))
            ceilings = refined
            for r in results:
                if r.get("status") == "ok" and "timing" in r:
                    r["metrics"] = roofline(REGISTRY[r["kernel"]], REGISTRY[r["kernel"]].configs[r["config"]],
                                            r["timing"]["median_s"], ceilings)
    data = {
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "machine": info,
        "ceilings": ceilings,
        "backends": {b.name: b.label for b in backends},
        "settings": {"quick": args.quick, "large": args.large},
        "results": results,
    }
    out = args.out
    if out is None:
        Path("results").mkdir(exist_ok=True)
        tag = "-quick" if args.quick else ""
        out = f"results/{hardware.chip_slug(info['chip'])}-{_dt.date.today().isoformat()}{tag}.json"
    with open(out, "w") as f:
        json.dump(data, f, indent=1)
    print(f"# wrote {out}")
    if not args.quick:
        from arena.report import write_reports

        md, png = write_reports(out)
        print(f"# wrote {md}" + (f" and {png}" if png else ""))
    n_bad = sum(r["status"] in ("incorrect", "error") for r in results)
    return 1 if (args.strict and n_bad) else 0


def cmd_report(args):
    from arena.report import write_reports

    md, png = write_reports(args.json, extra=args.merge or ())
    print(md.read_text())
    print(f"# wrote {md}" + (f" and {png}" if png else ""))


def cmd_combine(args):
    import json as _json

    from arena.report import median_of_runs, write_reports

    data = median_of_runs(args.runs)
    with open(args.out, "w") as f:
        _json.dump(data, f, indent=1)
    md, png = write_reports(args.out)
    print(f"# wrote {args.out}, {md}" + (f" and {png}" if png else ""))


def main(argv=None):
    p = argparse.ArgumentParser(prog="arena", description="Benchmark GPU kernel languages on Apple Silicon")
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hw", help="print machine info")
    h.add_argument("--measure", action="store_true", help="also measure bandwidth / matmul ceilings")
    h.set_defaults(fn=cmd_hw)
    sub.add_parser("list", help="list kernels and backends").set_defaults(fn=cmd_list)
    r = sub.add_parser("run", help="run the benchmark")
    r.add_argument("--kernels", help="comma-separated kernel names (default: all)")
    r.add_argument("--backends", help="comma-separated backend names (default: all)")
    r.add_argument("--configs", help="comma-separated config names")
    r.add_argument("--quick", action="store_true", help="tiny configs, correctness only")
    r.add_argument("--large", action="store_true", help="include large configs (lm_head, V=128k)")
    r.add_argument("--with-numpy", action="store_true", help="also time the CPU numpy reference")
    r.add_argument("--no-ceilings", action="store_true")
    r.add_argument("--strict", action="store_true", help="exit 1 if any result is incorrect/error")
    r.add_argument("--out", help="output JSON path")
    r.set_defaults(fn=cmd_run)
    rp = sub.add_parser("report", help="results JSON -> markdown + png")
    rp.add_argument("json", help="main results file (machine info and ceilings come from here)")
    rp.add_argument("--merge", nargs="*", help="more result files to merge into the main one (e.g. from a side venv)")
    rp.set_defaults(fn=cmd_report)
    cb = sub.add_parser("combine", help="per-row median of repeated full runs -> one results file + reports")
    cb.add_argument("runs", nargs="+", help="result JSONs from repeated runs on the same machine")
    cb.add_argument("--out", required=True, help="output JSON path")
    cb.set_defaults(fn=cmd_combine)
    args = p.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())

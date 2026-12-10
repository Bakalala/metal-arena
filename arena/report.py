"""Results JSON -> markdown tables + a % of roofline bar chart."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

from arena.kernels import KERNEL_ORDER, REGISTRY

# Fixed backend -> colour slot (never re-assigned by rank or by which backends ran).
BACKEND_ORDER = ["mlx_ops", "mlx_metal", "torch_mps", "torch_compile", "tinygrad",
                 "triton_msl", "tilelang", "mojo", "numba_metal", "numpy"]
PALETTE = {  # categorical slots from the dataviz reference palette (light mode)
    "mlx_ops": "#257de0", "mlx_metal": "#f47230", "torch_mps": "#00b894", "torch_compile": "#f2a600",
    "tinygrad": "#ee7fac", "triton_msl": "#008a17", "tilelang": "#6a4ce2", "mojo": "#ec4647",
    "numba_metal": "#666666", "numpy": "#999999",
}
STATUS_SHORT = {"incorrect": "✗ wrong", "error": "error", "unsupported": "–", "unavailable": "n/a"}


def load(path):
    with open(path) as f:
        return json.load(f)


def _fmt_time(s):
    us = s * 1e6
    if us >= 1000:
        return f"{us / 1000:.2f} ms"
    return f"{us:.1f} µs"


def _cell(r):
    if r is None:
        return ""
    st = r["status"]
    if st != "ok":
        return STATUS_SHORT.get(st, st)
    if "timing" not in r:
        return "✓ correct"
    m = r.get("metrics", {})
    t = _fmt_time(r["timing"]["median_s"])
    flag = ""
    if m.get("pct_of_roofline", 0) > 100.5:
        flag += " ⚠ceiling suspect"
    if r["timing"].get("scaling_suspect"):
        flag += " ⚠non-linear"
    if r["timing"].get("swap_suspect"):
        flag += " ⚠swap"
    if "pct_of_roofline" in m:
        return f"**{m['pct_of_roofline']:.0f}%** · {t}{flag}"
    return t + flag


def _backends_in(results):
    present = {r["backend"] for r in results}
    order = [b for b in BACKEND_ORDER if b in present] + sorted(present - set(BACKEND_ORDER))
    return order


def _index(results):
    idx = OrderedDict()
    for r in results:
        idx.setdefault((r["kernel"], r["config"]), {})[r["backend"]] = r
    return idx


def markdown(data, include_numpy=False) -> str:
    res = data["results"]
    if not include_numpy:
        res = [r for r in res if r["backend"] != "numpy"]
    backends = _backends_in(res)
    labels = data.get("backends", {})
    idx = _index(res)
    mi = data["machine"]
    c = data.get("ceilings", {})
    lines = []
    lines.append(f"### Results: {mi['chip']} ({mi.get('gpu_cores')}-core GPU, {mi.get('memory_gb')} GB), {mi['os']}")
    lines.append("")
    pk = mi.get("packages", {})
    lines.append("Packages: " + ", ".join(f"{k} {v}" for k, v in pk.items()) + f". Run: {data.get('timestamp', '')}.")
    cf = data.get("combined_from")
    if cf:
        sp = cf.get("spread_pct", {})
        lines.append("")
        lines.append(f"Each time is the **median of {len(cf['runs'])} full runs** (per row, the run with the middle median). "
                     + (f"Spread of the per-run medians (max/min − 1): median {sp['median']:.1f}%, "
                        f"{sp['within_5pct']}/{sp['n']} rows within 5%, max {sp['max']:.0f}%. " if sp else "")
                     + "Run timestamps: " + ", ".join(t or "?" for t in cf.get("timestamps", [])) + ".")
    lines.append("")
    if c:
        pub = mi.get("published_bw_gbps")
        lines.append(f"Measured ceilings: **{c['peak_bw_gbps']:.0f} GB/s** DRAM bandwidth"
                     + (f" (Apple's published figure: {pub:g} GB/s)" if pub else "")
                     + f", **{c['peak_tflops_fp16']:.2f} TFLOP/s** fp16 matmul, **{c['peak_tflops_fp32']:.2f} TFLOP/s** fp32 matmul.")
        lines.append("")
    lines.append("Cell = **% of roofline** · median time per call (higher % is better; 100% = at the measured hardware limit). "
                 "`✗ wrong` = failed correctness (no time shown), `–` = not implemented, `n/a` = backend unavailable, "
                 "`⚠ceiling suspect` = above 100% of the measured ceiling, `⚠non-linear` = extra queued calls cost less "
                 "than half the average call (possible deduplication or caching), "
                 "`⚠swap` = the machine swapped > 64 MiB out while this row was timed (memory pressure; time unreliable).")
    lines.append("")
    for cat in ("inference", "training"):
        lines.append(f"#### {cat.capitalize()} kernels")
        lines.append("")
        hdr = ["kernel", "config", "bound"] + [f"{b}" for b in backends]
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("|" + "---|" * len(hdr))
        for k in KERNEL_ORDER:
            spec = REGISTRY[k]
            if spec.category != cat:
                continue
            for cfg in spec.configs:
                row = idx.get((k, cfg))
                if not row:
                    continue
                bound = next((r["metrics"].get("bound", "") for r in row.values() if r.get("metrics")), "")
                cells = [_cell(row.get(b)) for b in backends]
                lines.append("| " + " | ".join([k, cfg, bound] + cells) + " |")
        lines.append("")
    mem_rows = []
    for k in KERNEL_ORDER:
        if REGISTRY[k].category != "training":
            continue
        for cfg in REGISTRY[k].configs:
            row = idx.get((k, cfg)) or {}
            if any(isinstance(r.get("memory", {}).get("peak_extra_bytes"), int) for r in row.values()):
                mem_rows.append((k, cfg, row))
    if mem_rows:
        lines.append("#### Peak extra device memory per call (training kernels)")
        lines.append("")
        lines.append("Device memory one call needs on top of its inputs, outputs included (MiB; lower is better). "
                     "`–` = not measured for this backend (torch.compile, tinygrad) or not implemented. "
                     "Method: [docs/methodology.md](../docs/methodology.md#peak-memory).")
        lines.append("")
        hdr = ["kernel", "config"] + list(backends)
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("|" + "---|" * len(hdr))
        for k, cfg, row in mem_rows:
            cells = []
            for b in backends:
                m = (row.get(b) or {}).get("memory", {}).get("peak_extra_bytes")
                ok = (row.get(b) or {}).get("status") == "ok"
                cells.append(f"{m / 2**20:,.0f}" if isinstance(m, int) and ok else "–")
            lines.append("| " + " | ".join([k, cfg] + cells) + " |")
        lines.append("")
    notes = []
    for r in res:
        if r.get("note") and r["status"] == "ok":
            notes.append((r["backend"], r["kernel"], r["note"]))
    if notes:
        lines.append("Notes:")
        for b, k, n in sorted(set(notes)):
            lines.append(f"- `{b}` / `{k}`: {n}")
        lines.append("")
    unavailable = {}
    for r in data["results"]:
        if r["status"] == "unavailable":
            unavailable[r["backend"]] = r.get("message", "")
    if unavailable:
        lines.append("Unavailable backends:")
        for b, msg in unavailable.items():
            lines.append(f"- `{b}`: {msg}")
        lines.append("")
    errors = [r for r in res if r["status"] in ("error", "incorrect")]
    if errors:
        lines.append("Failures:")
        for r in errors:
            if r["status"] == "incorrect":
                outs = r["correctness"].get("outputs", {})
                detail = "; ".join(f"{o}: max abs err {v['max_abs_err']:.3g} (atol {v['atol']:g}, rtol {v['rtol']:g})"
                                   for o, v in outs.items() if not v["passed"]) or r["correctness"].get("error", "")
                lines.append(f"- `{r['backend']}` / `{r['kernel']}` / `{r['config']}`: incorrect ({detail})")
            else:
                lines.append(f"- `{r['backend']}` / `{r['kernel']}` / `{r['config']}`: {r.get('message', '')[:300]}")
        lines.append("")
    if labels:
        lines.append("Backends: " + "; ".join(f"`{b}` = {labels[b]}" for b in backends if b in labels) + ".")
        lines.append("")
    return "\n".join(lines)


def chart(data, out_png, configs=None):
    """Grouped horizontal bars: % of roofline per (kernel, config), one bar per backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = [r for r in data["results"] if r["backend"] != "numpy"]
    backends = [b for b in _backends_in(res)
                if any(r["backend"] == b and r["status"] == "ok" for r in res)]
    idx = _index(res)
    groups = []
    for cat in ("inference", "training"):
        for k in KERNEL_ORDER:
            spec = REGISTRY[k]
            if spec.category != cat:
                continue
            for cfg in spec.configs:
                if cfg == "quick" or (k, cfg) not in idx:
                    continue
                if configs and (k, cfg) not in configs:
                    continue
                groups.append((cat, k, cfg))

    nb = len(backends)
    bar_h = 0.8 / max(nb, 1)
    fig_h = 1.0 + 0.24 * nb * len(groups) * 0.55 + 0.3 * len(groups)
    fig, ax = plt.subplots(figsize=(10, max(6, fig_h)), dpi=150)
    text, text2, grid = "#191919", "#666666", "#e6e6e6"
    y = 0.0
    yticks, ylabels = [], []
    prev_cat = None
    for cat, k, cfg in groups:
        if prev_cat is not None and cat != prev_cat:
            ax.axhline(y - 0.25, color="#bbbbbb", lw=1)
            y += 0.5
        prev_cat = cat
        row = idx[(k, cfg)]
        for j, b in enumerate(backends):
            r = row.get(b)
            yy = y + j * bar_h
            if r and r["status"] == "ok" and "pct_of_roofline" in r.get("metrics", {}):
                v = r["metrics"]["pct_of_roofline"]
                ax.barh(yy, v, height=bar_h * 0.85, color=PALETTE.get(b, "#888888"), edgecolor="white", lw=0.5)
            elif r and r["status"] in ("incorrect", "error"):
                ax.text(0.5, yy, "✗", va="center", ha="left", fontsize=6, color=text2)
        yticks.append(y + (nb - 1) * bar_h / 2)
        ylabels.append(f"{k}\n{cfg}" + ("  (train)" if cat == "training" else ""))
        y += 1.0
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7, color=text)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of measured roofline (higher is better)", color=text2, fontsize=8)
    ax.xaxis.grid(True, color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="x", colors=text2, labelsize=7)
    ax.tick_params(axis="y", length=0)
    mi = data["machine"]
    c = data.get("ceilings", {})
    ax.set_title(f"Kernel languages on Apple Silicon: % of hardware roofline\n"
                 f"{mi['chip']} {mi.get('gpu_cores')}-core GPU · measured {c.get('peak_bw_gbps', 0):.0f} GB/s, "
                 f"{c.get('peak_tflops_fp16', 0):.1f} TFLOP/s fp16 · per-call time incl. dispatch",
                 loc="left", fontsize=10, color=text)
    labels = data.get("backends", {})
    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE.get(b, "#888")) for b in backends]
    ax.legend(handles, [f"{b}" + (f" ({labels[b]})" if b in labels else "") for b in backends],
              loc="lower right", fontsize=6.5, frameon=False, labelcolor=text)
    fig.tight_layout()
    fig.savefig(out_png, facecolor="white")
    plt.close(fig)


def merge(paths):
    """Merge several result files from the same machine (e.g. a backend run from
    its own venv). Machine info and ceilings come from the first file; later
    files replace earlier results for the same (kernel, config, backend)."""
    datas = [load(p) for p in paths]
    base = datas[0]
    chips = {d["machine"]["chip"] for d in datas}
    if len(chips) > 1:
        raise ValueError(f"refusing to merge results from different chips: {chips}")
    merged = {}
    for d in datas:
        for r in d["results"]:
            merged[(r["kernel"], r["config"], r["backend"])] = r
        base.setdefault("backends", {}).update(d.get("backends", {}))
        for k, v in d["machine"].get("packages", {}).items():
            base["machine"].setdefault("packages", {}).setdefault(k, v)
    base["results"] = list(merged.values())
    base["merged_from"] = [str(p) for p in paths]
    return base


def median_of_runs(paths):
    """Combine repeated full runs on one machine into one result set.

    Per (kernel, config, backend): if every run is ok, keep the record of the
    run whose median time is the median across runs, and attach all runs'
    medians and their spread; flag swap if any run swapped; keep the worst
    peak memory. If any run is not ok, keep that record (conservative).
    Ceilings: best probe across runs, then refined against the combined results
    (same rule as a single run), and metrics recomputed."""
    import copy
    import statistics

    from arena.harness import roofline
    from arena.hardware import refine_ceilings

    datas = [load(p) for p in paths]
    if len({d["machine"]["chip"] for d in datas}) > 1:
        raise ValueError("refusing to combine runs from different chips")
    groups = OrderedDict()
    for d in datas:
        for r in d["results"]:
            groups.setdefault((r["kernel"], r["config"], r["backend"]), []).append(r)
    results = []
    for key, recs in groups.items():
        bad = [r for r in recs if r["status"] != "ok"]
        if bad or len(recs) < len(datas):
            results.append(copy.deepcopy(bad[0] if bad else recs[0]))
            continue
        if not all("timing" in r for r in recs):
            results.append(copy.deepcopy(recs[0]))
            continue
        meds = [r["timing"]["median_s"] for r in recs]
        pick = copy.deepcopy(sorted(recs, key=lambda r: r["timing"]["median_s"])[len(recs) // 2])
        pick["timing"]["runs_median_s"] = meds
        pick["timing"]["runs_spread_pct"] = (max(meds) / min(meds) - 1) * 100
        pick["timing"]["swap_suspect"] = any(r["timing"].get("swap_suspect") for r in recs)
        mems = [r.get("memory", {}).get("peak_extra_bytes") for r in recs]
        if all(isinstance(m, int) for m in mems):
            pick["memory"]["peak_extra_bytes"] = max(mems)
        results.append(pick)
    base = copy.deepcopy(datas[0])
    c0 = base.get("ceilings") or {}
    if c0:
        probe = {k: max(d["ceilings"].get("probe_" + k, d["ceilings"][k]) for d in datas)
                 for k in ("peak_bw_gbps", "peak_tflops_fp16", "peak_tflops_fp32")}
        c = {k: v for k, v in c0.items() if not k.startswith("probe_") and not k.endswith("_source")}
        c.update(probe)
        # gbps / gflops in each record don't depend on the ceilings, so one
        # refinement over the combined records, then recompute the percentages
        c = refine_ceilings(results, c)
        for r in results:
            if r.get("status") == "ok" and "timing" in r:
                r["metrics"] = roofline(REGISTRY[r["kernel"]], REGISTRY[r["kernel"]].configs[r["config"]],
                                        r["timing"]["median_s"], c)
        base["ceilings"] = c
    base["results"] = results
    base["combined_from"] = {"method": "per-row median of repeated full runs", "runs": [str(p) for p in paths],
                             "timestamps": [d.get("timestamp") for d in datas]}
    spreads = sorted(r["timing"]["runs_spread_pct"] for r in results if "runs_spread_pct" in r.get("timing", {}))
    if spreads:
        base["combined_from"]["spread_pct"] = {"median": statistics.median(spreads), "max": spreads[-1],
                                               "within_5pct": sum(x <= 5 for x in spreads), "n": len(spreads)}
    return base


def write_reports(json_path, extra=()):
    json_path = Path(json_path)
    if extra:
        data = merge([json_path, *extra])
        with open(json_path, "w") as f:
            json.dump(data, f, indent=1)
    else:
        data = load(json_path)
    md = markdown(data)
    md_path = json_path.with_suffix(".md")
    md_path.write_text(md)
    png_path = json_path.with_suffix(".png")
    try:
        heatmap(data, png_path)
        chart(data, json_path.with_name(json_path.stem + "-bars.png"))
    except ImportError:
        png_path = None
    return md_path, png_path


def heatmap(data, out_png):
    """Compact grid: rows = (kernel, config), columns = backends, cell = % of roofline.

    Single-hue sequential scale with the value printed in every cell, so colour
    is never the only carrier of the number. This is the shareable image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    res = [r for r in data["results"] if r["backend"] != "numpy"]
    backends = [b for b in _backends_in(res) if any(r["backend"] == b and r["status"] == "ok" for r in res)]
    idx = _index(res)
    cmap = LinearSegmentedColormap.from_list("blues", ["#eaf2fc", "#9cc3f0", "#257de0", "#0b3d7a"])
    short = {"mlx_ops": "MLX\nops", "mlx_metal": "Ours\n(Metal)", "torch_mps": "PyTorch\neager", "torch_compile": "torch\n.compile",
             "tinygrad": "tinygrad", "triton_msl": "Triton\n(Metal port)", "tilelang": "TileLang", "mojo": "Mojo", "numba_metal": "numba-\nmetal"}
    panels = []
    for cat in ("inference", "training"):
        rows = [(k, c) for k in KERNEL_ORDER if REGISTRY[k].category == cat
                for c in REGISTRY[k].configs if c != "quick" and (k, c) in idx]
        panels.append((cat, rows))
    n_rows = sum(len(r) for _, r in panels)
    fig, axes = plt.subplots(2, 1, figsize=(10, 0.36 * n_rows + 2.6), dpi=160,
                             gridspec_kw={"height_ratios": [len(panels[0][1]), len(panels[1][1])], "hspace": 0.12})
    text, text2 = "#191919", "#666666"
    for ax, (cat, rows) in zip(axes, panels):
        for i, (k, c) in enumerate(rows):
            for j, b in enumerate(backends):
                r = idx[(k, c)].get(b)
                if r and r["status"] == "ok" and "pct_of_roofline" in r.get("metrics", {}):
                    v = min(r["metrics"]["pct_of_roofline"], 100)
                    col = cmap(v / 100)
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=col, edgecolor="white", lw=2))
                    swap = "!" if r.get("timing", {}).get("swap_suspect") else ""
                    ax.text(j + 0.5, i + 0.5, f"{r['metrics']['pct_of_roofline']:.0f}{swap}", ha="center", va="center",
                            fontsize=8, color="white" if v >= 55 else text)
                else:
                    label = {"incorrect": "✗", "error": "err"}.get(r["status"], "") if r else ""
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#f4f4f4", edgecolor="white", lw=2))
                    ax.text(j + 0.5, i + 0.5, label or "·", ha="center", va="center", fontsize=8, color=text2)
        ax.set_xlim(0, len(backends))
        ax.set_ylim(len(rows), 0)
        ax.set_yticks([i + 0.5 for i in range(len(rows))])
        ax.set_yticklabels([f"{k}  {c}" for k, c in rows], fontsize=8, color=text)
        ax.set_xticks([j + 0.5 for j in range(len(backends))])
        ax.set_xticklabels([short.get(b, b) for b in backends], fontsize=7.5, color=text)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        if cat == "training":
            ax.set_xticklabels([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_ylabel(cat.upper(), fontsize=8, color=text2, labelpad=8)
    mi, c = data["machine"], data.get("ceilings", {})
    fig.suptitle("Same kernel, different toolkits: % of the hardware limit on an Apple " + mi["chip"].replace("Apple ", "")
                 + f" ({mi.get('gpu_cores')}-core GPU)", x=0.01, ha="left", fontsize=11, color=text, y=0.995)
    fig.text(0.01, 0.005, f"100 = measured ceiling ({c.get('peak_bw_gbps', 0):.0f} GB/s, {c.get('peak_tflops_fp16', 0):.2f} TFLOP/s fp16, "
             f"{c.get('peak_tflops_fp32', 0):.2f} TFLOP/s fp32). Per-call time incl. dispatch; correctness-checked; "
             "· = not implemented, ! = machine swapped during timing. github: metal-arena", fontsize=6.5, color=text2)
    fig.subplots_adjust(left=0.215, right=0.99, top=0.9, bottom=0.03)
    fig.savefig(out_png, facecolor="white")
    plt.close(fig)

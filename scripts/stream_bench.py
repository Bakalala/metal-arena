"""Speed phase of Milestone B: layer-streamed full fine-tune timings from the external SSD.

Runs arena/stream_ft.py (GPU) for 0.6B -> 1.7B -> 3B -> 7B at several tokens per step,
each cell 3 full runs (a fresh process each: warm-up step(s) + timed steps), and appends
every run's JSON line plus one median-of-3 summary line per cell to
results/train/stream-ft.jsonl.

Refuses to run unless:
  * the drive (default: the Samsung T9) shows a USB "Link Speed" of at least 5 Gb/s in
    `system_profiler SPUSBHostDataType` (at USB 2.0's 480 Mb/s the numbers would only
    measure the cable);
  * the store root is on an external drive (arena.harness.require_external_disk);
  * the drive has room for the largest store (A/B slots: 2x weights + optimizer state).

A swap watchdog polls macOS swap-outs (vm_stat) every 0.5 s and kills a run whose
swap-outs grow by more than --swap-limit-gb (default 0.5 GB); the row is recorded as
killed and the config's larger token counts are skipped. Nothing else should use the GPU
or much memory while this runs.

  .venv/bin/python scripts/stream_bench.py --dry-run          # checks + plan, runs nothing
  .venv/bin/python scripts/stream_bench.py                    # everything (long: see the plan)
  .venv/bin/python scripts/stream_bench.py --configs 0.6b --tokens 2048 --opt muon4
"""
import argparse
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PY = sys.executable


def link_speed(device_name):
    """(Gb/s or None, the matching 'Link Speed' text or a reason) for the first USB device
    whose name contains `device_name` in `system_profiler SPUSBHostDataType`."""
    try:
        out = subprocess.run(["system_profiler", "SPUSBHostDataType"], capture_output=True, text=True,
                             timeout=60).stdout
    except Exception as e:  # noqa: BLE001
        return None, f"system_profiler failed: {e}"
    lines = out.splitlines()
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.endswith(":") and device_name.lower() in s.lower():
            indent = len(ln) - len(ln.lstrip())
            for nxt in lines[i + 1:]:
                if nxt.strip() and len(nxt) - len(nxt.lstrip()) <= indent:
                    break  # left the device's block
                m = re.search(r"Link Speed:\s*([\d.]+)\s*([GM])b/s", nxt)
                if m:
                    v = float(m.group(1)) / (1 if m.group(2) == "G" else 1000)
                    return v, f"{s[:-1]}: {nxt.strip()}"
            return None, f"{s[:-1]}: no 'Link Speed' line"
    return None, f"no USB device named like {device_name!r} in system_profiler SPUSBHostDataType"


def swapped_out():
    from arena.harness import swapped_out_bytes

    return swapped_out_bytes()


def store_bytes(cfg_name, opt):
    """Disk bytes of a store (both A/B slots), by arithmetic from the shapes."""
    import mlx.core as mx

    mx.set_default_device(mx.cpu)  # lazy shapes only; never touch the GPU here
    from arena.stream_ft import shard_arithmetic, stream_configs

    cfg = stream_configs()[cfg_name]
    sh = shard_arithmetic(cfg, opt)
    one = cfg["num_hidden_layers"] * (sh["layer"]["w"] + sh["layer"]["o"]) + \
        sum(v["w"] + v["o"] for g, v in sh.items() if g != "layer")
    return 2 * one


def run_watched(cmd, swap_limit, log):
    """Run cmd; kill its process group if swap-outs grow by more than swap_limit bytes.
    -> (returncode, stdout, stderr, swap growth bytes or None, killed?)."""
    sw0 = swapped_out()
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    state = dict(killed=False, peak=0)
    err_lines = []

    def pump():
        for ln in p.stderr:
            err_lines.append(ln)
            if ln.startswith("[stream]"):
                log("    " + ln.rstrip())

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    while p.poll() is None:
        time.sleep(0.5)
        sw = swapped_out()
        if sw0 is not None and sw is not None:
            state["peak"] = max(state["peak"], sw - sw0)
            if sw - sw0 > swap_limit and not state["killed"]:
                state["killed"] = True
                log(f"    swap-outs grew {(sw - sw0) / 1e9:.2f} GB > limit: killing the run")
                os.killpg(p.pid, signal.SIGKILL)
    out = p.stdout.read()
    t.join(timeout=5)
    return p.returncode, out, "".join(err_lines), (state["peak"] if sw0 is not None else None), state["killed"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--configs", default="0.6b,1.7b,3b,7b")
    ap.add_argument("--tokens", default="2048,4096,8192,16384", help="tokens per step")
    ap.add_argument("--seq", type=int, default=2048,
                    help="sequence length of one micro-batch (batch 1); accum = tokens / seq")
    ap.add_argument("--opt", default="muon4", choices=["adam8", "muon8", "muon4"])
    ap.add_argument("--runs", type=int, default=3, help="full runs per cell (median)")
    ap.add_argument("--warmup", type=int, default=1, help="untimed steps at the start of each run")
    ap.add_argument("--timed", type=int, default=2, help="timed steps per run (the run's median)")
    ap.add_argument("--root", default="/Volumes/T9/metal-arena/stream-bench", help="store directory root")
    ap.add_argument("--device-name", default="T9", help="USB device name to check the link speed of")
    ap.add_argument("--min-gbps", type=float, default=5.0)
    ap.add_argument("--swap-limit-gb", type=float, default=0.5)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "train", "stream-ft.jsonl"))
    ap.add_argument("--fsync", default="full", choices=["full", "fsync", "none"])
    ap.add_argument("--extra", default="", help="extra arguments for arena.stream_ft (quoted)")
    ap.add_argument("--keep-stores", action="store_true", help="keep each config's store after its cells")
    ap.add_argument("--dry-run", action="store_true", help="checks and plan only; runs nothing, writes nothing")
    a = ap.parse_args()

    log = lambda s: print(s, flush=True)  # noqa: E731
    configs = [c.strip() for c in a.configs.split(",") if c.strip()]
    tokens = [int(t) for t in a.tokens.split(",") if t.strip()]
    problems = []

    gbps, why = link_speed(a.device_name)
    log(f"link: {why}")
    if gbps is None or gbps < a.min_gbps:
        problems.append(f"the {a.device_name} link is {why if gbps is None else f'{gbps:g} Gb/s'}; speed runs "
                        f"need >= {a.min_gbps:g} Gb/s. Use a 10/20 Gb/s USB-C cable and port (USB 3.2 Gen 2 / "
                        f"Gen 2x2) and check 'Link Speed' in System Information > USB.")

    anc = a.root
    while not os.path.exists(anc):
        anc = os.path.dirname(anc)
    try:
        from arena.harness import require_external_disk

        require_external_disk(anc)
    except SystemExit as e:
        problems.append(str(e))

    need = {c: store_bytes(c, a.opt) for c in configs}
    free = shutil.disk_usage(anc).free
    log(f"store root {a.root}: {free / 1e9:.0f} GB free; largest store (both slots, arithmetic) "
        f"{max(need.values()) / 1e9:.1f} GB ({max(need, key=need.get)}, {a.opt})")
    if max(need.values()) * 1.05 > free:
        problems.append(f"not enough free space on {anc} for the {max(need, key=need.get)} store")

    plan = []
    for c in configs:
        store = os.path.join(a.root, f"{c}-{a.opt}")
        init = [PY, "-m", "arena.stream_ft", "--config", c, "--store", store, "--init", "--steps", "0",
                "--opt", a.opt, "--fsync", a.fsync]
        cells = []
        for t in tokens:
            seq = min(a.seq, t)
            if t % seq:
                raise SystemExit(f"--tokens {t} is not a multiple of --seq {seq}")
            cmd = [PY, "-m", "arena.stream_ft", "--config", c, "--store", store, "--opt", a.opt,
                   "--seq", str(seq), "--batch", "1", "--accum", str(t // seq),
                   "--steps", str(a.warmup + a.timed), "--fsync", a.fsync] + a.extra.split()
            cells.append((t, seq, cmd))
        plan.append((c, store, init, cells))

    log(f"\nplan ({a.opt}, {a.runs} runs x ({a.warmup} warm-up + {a.timed} timed steps) per cell):")
    for c, store, init, cells in plan:
        log(f"  {c}: init {store} ({need[c] / 1e9:.1f} GB on disk, both slots)")
        log(f"     $ {' '.join(init[1:])}")
        for t, seq, cmd in cells:
            log(f"     {t} tokens: $ {' '.join(cmd[1:])}")
    log(f"  results -> {a.out}")

    if problems:
        log("\nREFUSING to run the speed phase:" if not a.dry_run else "\nthe real run would REFUSE:")
        for pr in problems:
            log(f"  - {pr}")
        sys.exit(0 if a.dry_run else 2)
    if a.dry_run:
        log("\ndry run: all checks passed; nothing was run")
        return

    from arena.stream_ft import _env

    env = dict(_env(), link_gbps=gbps, link=why)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    def emit(row):
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")

    for c, store, init, cells in plan:
        log(f"\n== {c} ==")
        if os.path.exists(store):
            log(f"  removing old store {store}")
            shutil.rmtree(store)
        rc, out, err, sw, killed = run_watched(init, int(a.swap_limit_gb * 1e9), log)
        if rc != 0:
            log(f"  init failed (rc {rc}, swap growth {sw}):\n{err[-2000:]}")
            emit(dict(kind="stream-bench-init", config=c, opt=a.opt, status="failed", rc=rc, killed=killed,
                      swap_growth_bytes=sw, stderr_tail=err[-2000:], env=env))
            continue
        emit(dict(kind="stream-bench-init", config=c, opt=a.opt, status="ok", run=json.loads(out), env=env))
        for t, seq, cmd in cells:
            log(f"  {t} tokens per step (seq {seq} x accum {t // seq}):")
            per_run, runs, stop = [], [], False
            for r in range(a.runs):
                rc, out, err, sw, killed = run_watched(cmd + ["--tag", f"stream-bench {c} {t} run {r + 1}"],
                                                       int(a.swap_limit_gb * 1e9), log)
                if rc != 0 or killed:
                    status = "killed: swap" if killed else f"failed rc {rc}"
                    log(f"    run {r + 1}: {status}\n{err[-1500:]}")
                    emit(dict(kind="stream-bench-run", config=c, opt=a.opt, tokens=t, run=r + 1, status=status,
                              swap_growth_bytes=sw, stderr_tail=err[-2000:], env=env))
                    stop = True
                    break
                d = json.loads(out)
                timed = d["steps"][a.warmup:]
                med = {k: statistics.median(x[k] for x in timed) for k in
                       ("step_s", "read_stall_s", "write_stall_s", "host_copy_s", "compute_s", "read_MBps",
                        "write_MBps", "projected_TB_written_per_day")}
                med["mfu"] = statistics.median(x["mfu"] for x in timed) if timed[0]["mfu"] is not None else None
                per_run.append(med)
                runs.append(d)
                emit(dict(kind="stream-bench-run", config=c, opt=a.opt, tokens=t, run=r + 1, status="ok",
                          swap_growth_bytes=sw, run_median=med, result=d, env=env))
                log(f"    run {r + 1}: median step {med['step_s']:.2f} s, swap growth "
                    f"{(sw or 0) / 1e9:.2f} GB")
            if per_run and not stop:
                cell = {k: (statistics.median(m[k] for m in per_run) if per_run[0][k] is not None else None)
                        for k in per_run[0]}
                last = runs[-1]["steps"][-1]
                emit(dict(kind="stream-bench-cell", config=c, opt=a.opt, tokens=t, seq=seq, accum=t // seq,
                          runs=len(per_run), median_of_runs=cell, per_run=per_run,
                          bytes_read=last["bytes_read"], bytes_written=last["bytes_written"],
                          footprint_peak_bytes=[x["footprint_peak_bytes"] for x in runs],
                          swapped_out_bytes=[x["swapped_out_bytes"] for x in runs], env=env))
                mfu = f"{cell['mfu']:.1%}" if cell["mfu"] is not None else "n/a"
                log(f"    cell: step {cell['step_s']:.2f} s (median of {len(per_run)}), MFU {mfu}, read "
                    f"{cell['read_MBps']:.0f} MB/s, write {cell['write_MBps']:.0f} MB/s, "
                    f"{cell['projected_TB_written_per_day']:.2f} TB/day")
            if stop:
                log(f"  skipping {c}'s larger token counts")
                break
        if not a.keep_stores and os.path.exists(store):
            shutil.rmtree(store)


if __name__ == "__main__":
    main()

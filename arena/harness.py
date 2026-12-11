"""Correctness check + timing + roofline for one (kernel, config, backend)."""

from __future__ import annotations

import gc
import os
import time
import traceback
from typing import Dict, Optional

import numpy as np

from arena.kernels import KernelSpec

WARMUP = 5
REPS = 10
TARGET_REP_S = 0.02  # each timed repetition runs enough calls to take ~20 ms
MAX_INNER = 4000
ROTATE_BYTES = 256 * 2**20  # rotate over input copies until ~this many input bytes
MAX_COPIES = 64


SWAP_SUSPECT_BYTES = 64 * 2**20  # this much swapped out during a timed row -> flag it


def swapped_out_bytes():
    """Cumulative bytes this machine has swapped out (macOS `vm_stat`), or None.
    Read before and after timing a row: if it grew, memory pressure (from this
    row or anything else running) may have slowed the measured calls."""
    import re
    import subprocess

    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = int(re.search(r"page size of (\d+) bytes", out).group(1))
        return int(re.search(r"Swapouts:\s+(\d+)", out).group(1)) * page
    except Exception:
        return None


def phys_footprint():
    """(current, lifetime max) physical footprint of this process in bytes, or None.

    macOS `proc_pid_rusage(RUSAGE_INFO_V4)`: what `footprint` and Activity Monitor's
    "Memory" column count, including Metal buffers. It is larger than MLX's own
    `get_peak_memory` (cached buffers, compiled kernels, the runtime): what the
    machine actually has to hold."""
    import ctypes
    import os
    import sys

    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        buf = (ctypes.c_uint64 * 64)()  # rusage_info_v4: uuid (2 x u64) then u64 fields
        if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) != 0:
            return None
        return int(buf[2 + 7]), int(buf[2 + 28])  # ri_phys_footprint, ri_lifetime_max_phys_footprint
    except Exception:
        return None


def require_external_disk(path: str) -> None:
    """Refuse to put training I/O (weights, optimizer state) on the internal SSD.

    The internal SSD is soldered in and not replaceable, so heavy write traffic goes
    to an external drive only. Checks the volume holding `path` with `diskutil`."""
    import subprocess
    import sys

    if sys.platform != "darwin":
        return
    path = os.path.realpath(path)
    df = subprocess.run(["df", path], capture_output=True, text=True).stdout.splitlines()
    dev = df[-1].split()[0] if len(df) > 1 else path
    out = subprocess.run(["diskutil", "info", dev], capture_output=True, text=True).stdout
    loc = next((ln.split(":", 1)[1].strip() for ln in out.splitlines() if "Device Location" in ln), "")
    internal = next((ln.split(":", 1)[1].strip() for ln in out.splitlines() if ln.strip().startswith("Internal:")), "")
    if loc != "External" and internal != "No":
        raise SystemExit(f"refusing to write training state to {path}: not on an external drive "
                         f"(diskutil: Device Location={loc or '?'}, Internal={internal or '?'})")


def release_caches():
    """Return framework buffer caches to the OS between benchmarks. Without
    this, MLX's and PyTorch's caching allocators keep every freed buffer, and on
    a 16 GB machine later rows slow down from memory pressure (we saw 2-4x)."""
    import sys

    if "mlx.core" in sys.modules:
        try:
            sys.modules["mlx.core"].clear_cache()
        except Exception:
            pass
    if "torch" in sys.modules:
        try:
            sys.modules["torch"].mps.empty_cache()
        except Exception:
            pass


def check(spec: KernelSpec, got: Dict[str, np.ndarray], ref: Dict[str, np.ndarray]) -> dict:
    """Compare backend outputs to the fp32 reference with per-output tolerance."""
    per = {}
    ok = True
    for name in spec.outputs:
        r = np.asarray(ref[name], dtype=np.float32)
        if name not in got:
            return {"passed": False, "error": f"missing output {name!r}"}
        g = np.asarray(got[name]).astype(np.float32).reshape(r.shape) if np.size(got[name]) == r.size \
            else None
        if g is None:
            return {"passed": False, "error": f"output {name!r} has shape {np.shape(got[name])}, want {r.shape}"}
        rtol, atol = spec.tolerance(name, r)
        finite = bool(np.all(np.isfinite(g)))
        err = float(np.max(np.abs(g - r))) if r.size else 0.0
        passed = finite and bool(np.allclose(g, r, rtol=rtol, atol=atol))
        per[name] = {"max_abs_err": err, "rtol": rtol, "atol": atol, "passed": passed}
        ok &= passed
    return {"passed": ok, "outputs": per, "max_abs_err": max(v["max_abs_err"] for v in per.values())}


def _queue(runs):
    """Return queue(n): issue n calls round-robin over `runs` without syncing.

    MLX runs expose .fn (builds lazy outputs) and .submit (one async_eval over a
    list of outputs), so n calls share one graph evaluation. Everything else is
    called n times back to back."""
    if all(hasattr(r, "fn") and hasattr(r, "submit") for r in runs):
        def queue(n):
            outs = [runs[i % len(runs)].fn() for i in range(n)]
            runs[0].submit(outs)
            return outs
    else:
        def queue(n):
            out = None
            for i in range(n):
                out = runs[i % len(runs)]()
            return out
    return queue


def _timed(queue, sync, n):
    t0 = time.perf_counter()
    out = queue(n)
    sync()
    dt = time.perf_counter() - t0
    del out
    return dt


def time_run(runs, sync, warmup=WARMUP, reps=REPS) -> dict:
    """Median per-call wall time.

    Each repetition queues `inner` calls back to back (MLX: into one graph
    evaluation), round-robin over `runs` (independent copies of the inputs, so
    small working sets can't sit in the system-level cache), and synchronizes
    once. Per-call dispatch overhead is therefore included. Also records:
      latency_s   one isolated call, launch + wait
      marginal_s  extra time per extra queued call, from inner vs inner/4 calls;
                  should be close to median_s (if repeated calls were being
                  deduplicated or cached it would be near 0)
    """
    if callable(runs):
        runs = [runs]
    queue = _queue(runs)
    # Warm up one synchronized round at a time. Queuing all warmup calls into
    # one MLX graph would keep every call's temporaries alive at once (5 x 3 GB
    # for the naive linear_cross_entropy), push a 16 GB machine into swap, and
    # slow down the timed calls that follow.
    for _ in range(warmup):
        queue(len(runs))
        sync()
    # Size the inner loop in two steps: from one synchronized call, then from a
    # queued batch (so the fixed sync cost doesn't make us under-size it).
    single = _timed(queue, sync, 1)
    n0 = int(max(1, min(MAX_INNER, TARGET_REP_S / 4 / max(single, 1e-7))))
    per = _timed(queue, sync, n0) / n0
    inner = int(max(1, min(MAX_INNER, TARGET_REP_S / max(per, 1e-7))))
    times = sorted(_timed(queue, sync, inner) / inner for _ in range(reps))
    med = times[len(times) // 2]
    marginal = None
    if inner >= 8:
        small = inner // 4
        t_small = sorted(_timed(queue, sync, small) for _ in range(3))[1]
        marginal = (med * inner - t_small) / (inner - small)
    lat = sorted(_timed(_queue(runs[:1]), sync, 1) for _ in range(min(20, max(3, inner))))
    return {
        "median_s": med,
        "min_s": times[0],
        "max_s": times[-1],
        "latency_s": lat[len(lat) // 2],
        "marginal_s": marginal,
        "scaling_suspect": bool(marginal is not None and marginal < 0.5 * med),
        "inner": inner,
        "reps": reps,
        "input_copies": len(runs),
    }


def roofline(spec: KernelSpec, cfg: dict, seconds: float, ceilings: Optional[dict]) -> dict:
    flops = float(spec.flops(cfg))
    nbytes = float(spec.bytes(cfg))
    m = {
        "flops": flops,
        "bytes": nbytes,
        "gbps": nbytes / seconds / 1e9,
        "gflops": flops / seconds / 1e9,
    }
    if ceilings and "peak_bw_gbps" in ceilings:
        peak_flops = ceilings.get(f"peak_tflops_{spec.compute_dtype}", ceilings.get("peak_tflops_fp32")) * 1e12
        t_bw = nbytes / (ceilings["peak_bw_gbps"] * 1e9)
        t_fl = flops / peak_flops
        ideal = max(t_bw, t_fl)
        m.update({
            "ideal_s": ideal,
            "bound": "memory" if t_bw >= t_fl else "compute",
            "pct_of_roofline": 100.0 * ideal / seconds,
        })
    return m


def bench_one(spec: KernelSpec, cfg_name: str, backend, ceilings=None, timing=True,
              seed: int = 0, warmup=WARMUP, reps=REPS) -> dict:
    """Run one (kernel, config, backend). Never raises; returns a status dict."""
    res = {"kernel": spec.name, "config": cfg_name, "backend": backend.name,
           "category": spec.category, "compute_dtype": spec.compute_dtype}
    ok, reason = backend.available()
    if not ok:
        return {**res, "status": "unavailable", "message": reason}
    if not backend.supports(spec.name):
        return {**res, "status": "unsupported"}
    note = getattr(backend, "notes", {}).get(spec.name)
    if note:
        res["note"] = note
    cfg = spec.configs[cfg_name]
    run = None
    try:
        inputs = spec.inputs(cfg_name, seed)
        ref = spec.reference(inputs, cfg)
        run = backend.prepare(spec, cfg, inputs)
        out = run()
        backend.sync()
        got = backend.to_numpy(out)
        del out
        chk = check(spec, got, ref)
        # The reference and the backend's outputs (host copies) can be GBs for
        # the large configs; drop them before measuring memory and timing.
        got = ref = None
        gc.collect()
        res["correctness"] = chk
        if not chk["passed"]:
            return {**res, "status": "incorrect"}
        try:
            release_caches()
            pm = backend.peak_memory(run)
            if pm is not None:
                res["memory"] = {"peak_extra_bytes": int(pm[0]), "method": pm[1]}
        except Exception as e:  # memory probing must never fail a result
            res["memory"] = {"error": f"{type(e).__name__}: {e}"}
        if timing:
            in_bytes = sum(v.nbytes for v in inputs.values())
            copies = 1 if in_bytes >= ROTATE_BYTES else min(MAX_COPIES, -(-ROTATE_BYTES // max(in_bytes, 1)))
            runs = [run] + [backend.prepare(spec, cfg, inputs) for _ in range(copies - 1)]
            backend.sync()
            sw0 = swapped_out_bytes()
            t = time_run(runs, backend.sync, warmup=warmup, reps=reps)
            sw1 = swapped_out_bytes()
            if sw0 is not None and sw1 is not None:
                t["swapped_out_bytes"] = sw1 - sw0
                t["swap_suspect"] = (sw1 - sw0) > SWAP_SUSPECT_BYTES
            runs = None
            res["timing"] = t
            res["metrics"] = roofline(spec, cfg, t["median_s"], ceilings)
        return {**res, "status": "ok"}
    except Exception as e:
        tb = traceback.format_exc(limit=3)
        msg = f"{type(e).__name__}: {e}".strip()
        return {**res, "status": "error", "message": msg[:2000], "traceback": tb[-2000:]}
    finally:
        run = None
        gc.collect()
        try:
            backend.sync()
        except Exception:
            pass
        release_caches()

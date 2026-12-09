"""Correctness check + timing + roofline for one (kernel, config, backend)."""

from __future__ import annotations

import gc
import time
import traceback
from typing import Dict, Optional

import numpy as np

from arena.kernels import KernelSpec

WARMUP = 5
REPS = 10
TARGET_REP_S = 0.02  # each timed repetition runs enough calls to take ~20 ms
MAX_INNER = 2000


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
        rtol, atol = spec.tolerance(name)
        finite = bool(np.all(np.isfinite(g)))
        err = float(np.max(np.abs(g - r))) if r.size else 0.0
        passed = finite and bool(np.allclose(g, r, rtol=rtol, atol=atol))
        per[name] = {"max_abs_err": err, "rtol": rtol, "atol": atol, "passed": passed}
        ok &= passed
    return {"passed": ok, "outputs": per, "max_abs_err": max(v["max_abs_err"] for v in per.values())}


def time_run(run, sync, warmup=WARMUP, reps=REPS) -> dict:
    """Median per-call wall time. Each repetition queues `inner` calls back to
    back (for MLX: into one graph evaluation via run.many) and synchronizes
    once, so per-call dispatch overhead is included. Also records the latency
    of a single isolated call (launch + sync)."""
    for _ in range(warmup):
        run()
    sync()
    t0 = time.perf_counter()
    run()
    sync()
    single = time.perf_counter() - t0
    inner = int(max(1, min(MAX_INNER, TARGET_REP_S / max(single, 1e-7))))
    many = getattr(run, "many", None)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        if many is not None:
            out = many(inner)
        else:
            for _ in range(inner):
                out = run()
        sync()
        times.append((time.perf_counter() - t0) / inner)
        del out
    times.sort()
    # Linear-scaling sanity check: per-call time with inner/4 queued calls
    # should not be much larger than with inner calls. A large ratio would mean
    # repeated identical calls are being deduplicated or cached.
    scaling = None
    if inner >= 8:
        small = inner // 4
        st = []
        for _ in range(3):
            t0 = time.perf_counter()
            if many is not None:
                out = many(small)
            else:
                for _ in range(small):
                    out = run()
            sync()
            st.append((time.perf_counter() - t0) / small)
            del out
        scaling = sorted(st)[1] / times[len(times) // 2]
    # Latency of one isolated call: launch + wait, nothing else queued.
    lat = []
    for _ in range(min(20, max(3, inner))):
        t0 = time.perf_counter()
        out = run()
        sync()
        lat.append(time.perf_counter() - t0)
        del out
    lat.sort()
    return {
        "median_s": times[len(times) // 2],
        "min_s": times[0],
        "max_s": times[-1],
        "latency_s": lat[len(lat) // 2],
        "scaling_ratio": scaling,  # per-call(inner/4) / per-call(inner); ~1 expected
        "scaling_suspect": bool(scaling is not None and scaling > 2.0),
        "inner": inner,
        "reps": reps,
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
           "category": spec.category}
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
        res["correctness"] = chk
        if not chk["passed"]:
            return {**res, "status": "incorrect"}
        if timing:
            t = time_run(run, backend.sync, warmup=warmup, reps=reps)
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

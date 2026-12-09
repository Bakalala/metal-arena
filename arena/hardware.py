"""Machine detection and measured hardware ceilings (the roofline).

Everything here degrades gracefully on Linux / machines without MLX, so the
numpy-only test suite can run in CI.
"""

from __future__ import annotations

import importlib
import platform
import re
import subprocess
import time
from typing import Optional

# Apple's published unified-memory bandwidth (GB/s), for reference only.
# The roofline uses *measured* ceilings; these are shown next to them.
# Binned "Max" chips have two figures; we list the higher-bin number and note it.
PUBLISHED_BW_GBPS = {
    "Apple M1": 68.25,
    "Apple M1 Pro": 200.0,
    "Apple M1 Max": 400.0,
    "Apple M1 Ultra": 800.0,
    "Apple M2": 100.0,
    "Apple M2 Pro": 200.0,
    "Apple M2 Max": 400.0,
    "Apple M2 Ultra": 800.0,
    "Apple M3": 100.0,
    "Apple M3 Pro": 150.0,
    "Apple M3 Max": 400.0,  # 300 GB/s on the 30-core-GPU bin
    "Apple M3 Ultra": 819.0,
    "Apple M4": 120.0,
    "Apple M4 Pro": 273.0,
    "Apple M4 Max": 546.0,  # 410 GB/s on the 32-core-GPU bin
    "Apple M5": 153.0,
}


def _run(cmd: list[str]) -> Optional[str]:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return None


def chip_name() -> str:
    if platform.system() == "Darwin":
        s = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if s:
            return s
    return platform.processor() or platform.machine() or "unknown"


def gpu_cores() -> Optional[int]:
    if platform.system() != "Darwin":
        return None
    out = _run(["system_profiler", "SPDisplaysDataType"]) or ""
    m = re.search(r"Total Number of Cores:\s*(\d+)", out)
    return int(m.group(1)) if m else None


def memory_bytes() -> Optional[int]:
    if platform.system() == "Darwin":
        s = _run(["sysctl", "-n", "hw.memsize"])
        return int(s) if s and s.isdigit() else None
    try:
        with open("/proc/meminfo") as f:
            kb = int(f.readline().split()[1])
            return kb * 1024
    except Exception:
        return None


def os_version() -> str:
    if platform.system() == "Darwin":
        return f"macOS {platform.mac_ver()[0]}"
    return f"{platform.system()} {platform.release()}"


def package_versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ["numpy", "mlx", "torch", "matplotlib", "tinygrad", "triton", "tilelang", "max", "mojo"]:
        try:
            mod = importlib.import_module(name)
            out[name] = getattr(mod, "__version__", "installed")
        except Exception:
            pass
    if "mlx" in out:
        try:
            import mlx.core as mx
            out["mlx"] = mx.__version__
        except Exception:
            pass
    return out


def machine_info() -> dict:
    chip = chip_name()
    return {
        "chip": chip,
        "gpu_cores": gpu_cores(),
        "memory_gb": round((memory_bytes() or 0) / 2**30, 1),
        "os": os_version(),
        "arch": platform.machine(),
        "published_bw_gbps": PUBLISHED_BW_GBPS.get(chip),
        "packages": package_versions(),
    }


def chip_slug(chip: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", chip.lower()).strip("-") or "unknown"


# --------------------------------------------------------------------------
# Measured ceilings
# --------------------------------------------------------------------------

def _time_mlx(fn, reps: int = 10) -> float:
    import mlx.core as mx

    for _ in range(3):
        mx.eval(fn())
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn())
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


_COPY_SRC = """
    uint i = thread_position_in_grid.x;
    out[i] = inp[i];
"""


def measure_ceilings() -> dict:
    """Measure peak DRAM bandwidth (large copy) and matmul throughput in MLX.

    Returns {} if MLX/Metal is unavailable.
    """
    try:
        import mlx.core as mx

        if mx.default_device() != mx.gpu:
            return {}
    except Exception:
        return {}

    res = {}
    # Bandwidth: copy 512 MiB with a float4 Metal kernel, and with an MLX
    # elementwise op; keep the best (both read N bytes and write N bytes).
    n4 = (512 * 2**20) // 16
    x = mx.random.uniform(shape=(n4, 4)).astype(mx.float32)
    mx.eval(x)
    nbytes = 2 * x.nbytes
    copy = mx.fast.metal_kernel(
        name="arena_copy", input_names=["inp"], output_names=["out"],
        source=_COPY_SRC.replace("out[i] = inp[i];", "((device float4*)out)[i] = ((const device float4*)inp)[i];"),
    )

    def k_copy():
        return copy(inputs=[x], grid=(n4, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

    t_kernel = _time_mlx(k_copy)
    t_op = _time_mlx(lambda: x + 1.0)
    t_read = _time_mlx(lambda: x.sum())
    # Hand-written read kernel: grid-stride float4 loads, unrolled, partial sums
    # written out so the loads can't be eliminated. Best of a few launch shapes.
    best_read = 0.0
    for tpb, unroll, ntg in [(256, 1, 5120), (256, 8, 320), (1024, 4, 1280)]:
        nt = tpb * ntg
        src = f"""
        uint gid = thread_position_in_grid.x;
        const device float4* a = (const device float4*)inp;
        float4 acc = 0;
        for (uint i = gid; i < {n4}; i += {nt * unroll}) {{
            #pragma unroll
            for (uint u = 0; u < {unroll}; u++) {{ uint j = i + u * {nt}; if (j < {n4}) acc += a[j]; }}
        }}
        out[gid] = acc.x + acc.y + acc.z + acc.w;"""
        rk = mx.fast.metal_kernel(name=f"arena_read_{tpb}_{unroll}_{ntg}", input_names=["inp"],
                                  output_names=["out"], source=src)
        tr = _time_mlx(lambda: rk(inputs=[x], grid=(nt, 1, 1), threadgroup=(tpb, 1, 1),
                                  output_shapes=[(nt,)], output_dtypes=[mx.float32])[0])
        best_read = max(best_read, x.nbytes / tr / 1e9)
    res["bw_read_kernel_gbps"] = best_read
    res["bw_copy_kernel_gbps"] = nbytes / t_kernel / 1e9
    res["bw_mlx_elementwise_gbps"] = nbytes / t_op / 1e9
    res["bw_read_only_gbps"] = x.nbytes / t_read / 1e9
    res["peak_bw_gbps"] = max(res["bw_copy_kernel_gbps"], res["bw_mlx_elementwise_gbps"],
                              res["bw_read_only_gbps"], res["bw_read_kernel_gbps"])
    del x

    # Compute: large square matmuls.
    n = 4096
    for dt, key in [(mx.float16, "peak_tflops_fp16"), (mx.float32, "peak_tflops_fp32")]:
        a = mx.random.normal((n, n)).astype(dt)
        b = mx.random.normal((n, n)).astype(dt)
        mx.eval(a, b)
        t = _time_mlx(lambda: a @ b)
        res[key] = 2 * n**3 / t / 1e12
    res["method"] = (
        "bandwidth = best of: float4 Metal copy kernel, MLX x+1 (both 2*512MiB moved), MLX sum and an unrolled float4 Metal read kernel (512MiB read, 3 launch shapes); "
        "compute = 2*4096^3 / time of an MLX 4096^3 matmul; median of 10"
    )
    return res

"""numba-metal (eviking/numba-metal): Numba-style per-thread Python kernels compiled to MSL.

Kernels are plain `@metal.jit` Python functions: one threadgroup of TPB
threads per row, a strided per-thread loop, and a hand-written threadgroup
tree reduction with `metal.shared_array` + `metal.barrier()`. 2D inputs are
passed flattened (numba-metal indexes arrays as 1D) with sizes as scalar args.

Install: numba-metal is not on PyPI; it is installed from a clone of
https://github.com/eviking/numba-metal (`pip install <clone>`), which pulls
numba 0.67 / llvmlite 0.49 / pyobjc-framework-Metal.

Notes: numba-metal device arrays are its own shared-storage MTLBuffers (not
MLX/torch tensors); each launch is its own command buffer unless batched;
`metal.synchronize()` waits for all tracked command buffers.
"""

from __future__ import annotations

import math

import numpy as np

from arena.backends.base import Backend
from arena.kernels import EPS

TPB = 256        # threads per threadgroup for row kernels
GEMV_ROWS = 8    # gemv: rows per threadgroup, 32 lanes each (8 * 32 = TPB)


def _skip_offline_compiler_check():
    """numba-metal's capability gate runs `xcrun -sdk macosx metal --version`
    (the offline Metal toolchain, absent here: "xcrun: error: unable to find
    utility "metal""), but its kernel compile path is the runtime
    `MTLDevice.newLibraryWithSource_options_error_` (compiler/pipeline.py), which
    needs no offline toolchain. Replace only that version probe."""
    import subprocess

    from numba_metal.runtime import device as _dev

    ok = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"],
                        capture_output=True).returncode == 0
    if not ok:
        _dev.check_metal_compiler = lambda: "skipped: runtime newLibraryWithSource is used"


def _fix_buffer_overrelease():
    """numba-metal's `runtime.array._alloc_buffer` calls `buf.release()` right
    after `newBufferWithLength_options_`, assuming PyObjC leaves the buffer at
    retainCount 2. With pyobjc-framework-Metal 13.1 on this machine the count is
    already 1, so that release frees the buffer and the first
    `copy_to_device` dies with SIGTRAP (EXC_BREAKPOINT in objc object_getClass,
    from `self._buffer.contents()`). Only release when the count really is 2."""
    from numba_metal.runtime import array as _arr

    if getattr(_arr, "_arena_patched", False):
        return

    def _alloc_buffer(nbytes):
        device = _arr.get_context().device
        buf = device.newBufferWithLength_options_(max(int(nbytes), 1), _arr._STORAGE_MODE_SHARED)
        if buf is None:
            raise _arr.MetalRuntimeError(f"Failed to allocate a {nbytes}-byte MTLBuffer.")
        if buf.retainCount() > 1:
            buf.release()
        return buf

    _arr._alloc_buffer = _alloc_buffer
    _arr._arena_patched = True


def _available():
    try:
        from numba_metal import metal  # noqa: F401
    except Exception as e:
        return False, f"numba_metal not importable: {type(e).__name__}: {e}"
    try:
        _skip_offline_compiler_check()
        _fix_buffer_overrelease()
    except Exception as e:
        return False, f"numba_metal toolchain check: {type(e).__name__}: {e}"
    return True, ""


_K = None


def _kernels():
    global _K
    if _K is not None:
        return _K
    from numba_metal import metal

    @metal.jit
    def softmax_k(x, out, C):
        row = metal.threadgroup_position(1)
        tid = metal.thread_in_threadgroup(1)
        red = metal.shared_array(256, np.float32)
        base = row * C
        m = -math.inf
        for i in range(tid, C, 256):
            m = max(m, x[base + i])
        red[tid] = m
        metal.barrier()
        s = 128
        while s > 0:
            if tid < s:
                red[tid] = max(red[tid], red[tid + s])
            metal.barrier()
            s = s // 2
        m = red[0]
        metal.barrier()
        acc = 0.0
        for i in range(tid, C, 256):
            acc = acc + math.exp(x[base + i] - m)
        red[tid] = acc
        metal.barrier()
        s = 128
        while s > 0:
            if tid < s:
                red[tid] = red[tid] + red[tid + s]
            metal.barrier()
            s = s // 2
        inv = 1.0 / red[0]
        for i in range(tid, C, 256):
            out[base + i] = math.exp(x[base + i] - m) * inv

    @metal.jit
    def rmsnorm_k(x, w, out, D, eps):
        row = metal.threadgroup_position(1)
        tid = metal.thread_in_threadgroup(1)
        red = metal.shared_array(256, np.float32)
        base = row * D
        acc = 0.0
        for i in range(tid, D, 256):
            v = x[base + i] * 1.0
            acc = acc + v * v
        red[tid] = acc
        metal.barrier()
        s = 128
        while s > 0:
            if tid < s:
                red[tid] = red[tid] + red[tid + s]
            metal.barrier()
            s = s // 2
        r = 1.0 / math.sqrt(red[0] / D + eps)
        for i in range(tid, D, 256):
            out[base + i] = (x[base + i] * 1.0) * r * (w[i] * 1.0)

    @metal.jit
    def gemv_k(W, x, out, N, K):
        g = metal.threadgroup_position(1)
        tid = metal.thread_in_threadgroup(1)
        red = metal.shared_array(256, np.float32)
        lane = tid % 32
        ry = tid // 32
        row = g * 8 + ry
        acc = 0.0
        if row < N:
            base = row * K
            for k in range(lane, K, 32):
                acc = acc + (W[base + k] * 1.0) * (x[k] * 1.0)
        red[tid] = acc
        metal.barrier()
        s = 16
        while s > 0:
            if lane < s:
                red[tid] = red[tid] + red[tid + s]
            metal.barrier()
            s = s // 2
        if lane == 0 and row < N:
            out[row] = red[tid]

    _K = {"softmax": softmax_k, "rmsnorm": rmsnorm_k, "gemv": gemv_k}
    return _K


class NumbaMetalBackend(Backend):
    name = "numba_metal"
    label = "numba-metal (Numba-style @metal.jit kernels)"
    kind = "third_party"
    kernels = ("softmax", "rmsnorm", "gemv")
    notes = {
        "softmax": "one 256-thread threadgroup per row, shared-memory tree reduction",
        "rmsnorm": "one 256-thread threadgroup per row, shared-memory tree reduction",
        "gemv": "8 rows x 32 lanes per threadgroup, scalar fp16 loads",
    }

    def available(self):
        return _available()

    def sync(self):
        from numba_metal import metal

        metal.synchronize()

    def to_numpy(self, outputs):
        return {k: np.asarray(v.copy_to_host()).astype(np.float32).reshape(shape)
                for k, (v, shape) in outputs.items()}

    def prepare(self, spec, cfg, inputs):
        from numba_metal import metal

        K = _kernels()
        d = {n: metal.to_device(np.ascontiguousarray(v).reshape(-1)) for n, v in inputs.items()}
        if spec.name == "softmax":
            R, C = cfg["R"], cfg["C"]
            out = metal.device_array_like(np.empty(R * C, np.float32))
            kern, launch, args, shape = K["softmax"], (R, TPB), (d["x"], out, np.int32(C)), (R, C)
        elif spec.name == "rmsnorm":
            T, D = cfg["T"], cfg["D"]
            out = metal.device_array_like(np.empty(T * D, np.float16))
            kern, launch, args, shape = (K["rmsnorm"], (T, TPB),
                                         (d["x"], d["w"], out, np.int32(D), np.float32(EPS)), (T, D))
        elif spec.name == "gemv":
            N, Kd = cfg["N"], cfg["K"]
            out = metal.device_array_like(np.empty(N, np.float16))
            kern, launch, args, shape = (K["gemv"], ((N + GEMV_ROWS - 1) // GEMV_ROWS, TPB),
                                         (d["W"], d["x"], out, np.int32(N), np.int32(Kd)), (N,))
        else:
            raise NotImplementedError(spec.name)
        k = kern[launch]
        metal.synchronize()

        def run():
            k(*args)
            return {"out": (out, shape)}

        return run


BACKEND = NumbaMetalBackend()

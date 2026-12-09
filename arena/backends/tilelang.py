"""TileLang (tile-ai/tilelang) kernels on the Metal backend, launched on torch MPS tensors.

TileLang's Metal target lowers a `T.prim_func` to MSL and launches it through
`torch.mps.compile_shader` (tilelang/jit/adapter/torch/metal.py), so inputs and
outputs are torch MPS tensors and timing is comparable with torch_mps.

Two limitations of tilelang 0.1.16 on Metal shaped these kernels:
  * `T.reduce_max` / `T.reduce_sum` fail to lower: "tl.reduce requires a
    target-specific implementation, but no reduce implementation is registered
    for {"kind":"metal",...}". Reductions are therefore written by hand as a
    threadgroup-memory tree with `T.sync_threads()`.
  * The Metal codegen emits the kernel's buffer arguments in *alphabetical*
    order while the torch adapter passes them positionally, so parameters are
    named with alphabetical prefixes (a_..., b_..., c_...) to keep the two in step.

Kernel style is a straightforward "one threadgroup per row" with scalar loads;
not tuned.
"""

from __future__ import annotations

import math

import numpy as np

from arena.backends.base import Backend
from arena.kernels import EPS

TPB = 256        # threads per threadgroup for row-wise kernels
GEMV_ROWS = 8    # gemv: rows per threadgroup (32 lanes each)


def _available():
    try:
        import torch
    except Exception as e:
        return False, f"torch not importable: {e}"
    if not torch.backends.mps.is_available():
        return False, "torch MPS backend not available"
    try:
        import tilelang  # noqa: F401
    except Exception as e:
        return False, f"tilelang not importable: {type(e).__name__}: {e} (pip install tilelang)"
    return True, ""


_CACHE = {}


def _build(kernel, cfg):
    key = (kernel, tuple(sorted(cfg.items())))
    if key in _CACHE:
        return _CACHE[key]
    import logging

    import tilelang
    import tilelang.language as T

    logging.getLogger("tilelang").setLevel(logging.WARNING)  # silence per-compile INFO lines
    f32, f16 = T.float32, T.float16

    if kernel == "softmax":
        R, C = cfg["R"], cfg["C"]
        NIT = (C + TPB - 1) // TPB
        LOG = int(math.log2(TPB))

        @T.prim_func
        def softmax(a_x: T.Tensor((R, C), f32), b_out: T.Tensor((R, C), f32)):
            with T.Kernel(R, threads=TPB) as bx:
                tx = T.get_thread_binding()
                red = T.alloc_shared((TPB,), f32)
                acc = T.alloc_local((1,), f32)
                m = T.alloc_local((1,), f32)
                inv = T.alloc_local((1,), f32)
                acc[0] = -T.infinity(f32)
                for j in T.serial(NIT):
                    i = j * TPB + tx
                    if i < C:
                        acc[0] = T.max(acc[0], a_x[bx, i])
                red[tx] = acc[0]
                T.sync_threads()
                for s in T.unroll(LOG):
                    st = TPB >> (s + 1)
                    if tx < st:
                        red[tx] = T.max(red[tx], red[tx + st])
                    T.sync_threads()
                m[0] = red[0]
                T.sync_threads()
                acc[0] = 0.0
                for j in T.serial(NIT):
                    i = j * TPB + tx
                    if i < C:
                        acc[0] += T.exp(a_x[bx, i] - m[0])
                red[tx] = acc[0]
                T.sync_threads()
                for s in T.unroll(LOG):
                    st = TPB >> (s + 1)
                    if tx < st:
                        red[tx] = red[tx] + red[tx + st]
                    T.sync_threads()
                inv[0] = 1.0 / red[0]
                for j in T.serial(NIT):
                    i = j * TPB + tx
                    if i < C:
                        b_out[bx, i] = T.exp(a_x[bx, i] - m[0]) * inv[0]

        fn = softmax

    elif kernel == "rmsnorm":
        TT, D = cfg["T"], cfg["D"]
        NIT = (D + TPB - 1) // TPB
        LOG = int(math.log2(TPB))
        eps = float(EPS)

        @T.prim_func
        def rmsnorm(a_x: T.Tensor((TT, D), f16), b_w: T.Tensor((D,), f16), c_out: T.Tensor((TT, D), f16)):
            with T.Kernel(TT, threads=TPB) as bx:
                tx = T.get_thread_binding()
                red = T.alloc_shared((TPB,), f32)
                acc = T.alloc_local((1,), f32)
                r = T.alloc_local((1,), f32)
                acc[0] = 0.0
                for j in T.serial(NIT):
                    i = j * TPB + tx
                    if i < D:
                        v = T.Cast(f32, a_x[bx, i])
                        acc[0] += v * v
                red[tx] = acc[0]
                T.sync_threads()
                for s in T.unroll(LOG):
                    st = TPB >> (s + 1)
                    if tx < st:
                        red[tx] = red[tx] + red[tx + st]
                    T.sync_threads()
                r[0] = T.rsqrt(red[0] / D + eps)
                for j in T.serial(NIT):
                    i = j * TPB + tx
                    if i < D:
                        c_out[bx, i] = T.Cast(f16, T.Cast(f32, a_x[bx, i]) * r[0] * T.Cast(f32, b_w[i]))

        fn = rmsnorm

    elif kernel == "gemv":
        N, K = cfg["N"], cfg["K"]
        RB = GEMV_ROWS
        NIT = (K + 31) // 32

        @T.prim_func
        def gemv(a_W: T.Tensor((N, K), f16), b_x: T.Tensor((K,), f16), c_out: T.Tensor((N,), f16)):
            with T.Kernel(T.ceildiv(N, RB), threads=(32, RB)) as bx:
                lane = T.get_thread_binding(0)
                ry = T.get_thread_binding(1)
                red = T.alloc_shared((RB, 32), f32)
                acc = T.alloc_local((1,), f32)
                row = bx * RB + ry
                acc[0] = 0.0
                if row < N:
                    for j in T.serial(NIT):
                        k = j * 32 + lane
                        if k < K:
                            acc[0] += T.Cast(f32, a_W[row, k]) * T.Cast(f32, b_x[k])
                red[ry, lane] = acc[0]
                T.sync_threads()
                for s in T.unroll(5):
                    st = 32 >> (s + 1)
                    if lane < st:
                        red[ry, lane] = red[ry, lane] + red[ry, lane + st]
                    T.sync_threads()
                if lane == 0 and row < N:
                    c_out[row] = T.Cast(f16, red[ry, 0])

        fn = gemv
    else:
        raise NotImplementedError(kernel)

    k = tilelang.compile(fn, target="metal")
    _CACHE[key] = k
    return k


class TileLangBackend(Backend):
    name = "tilelang"
    label = "TileLang (Metal target, torch MPS tensors)"
    kind = "third_party"
    kernels = ("softmax", "rmsnorm", "gemv")
    notes = {
        "softmax": "hand-written threadgroup tree reduction (tl.reduce has no Metal impl)",
        "rmsnorm": "hand-written threadgroup tree reduction (tl.reduce has no Metal impl)",
        "gemv": "8 rows x 32 lanes per threadgroup, scalar fp16 loads",
    }

    def available(self):
        return _available()

    def sync(self):
        import torch

        torch.mps.synchronize()

    def to_numpy(self, outputs):
        import torch

        return {k: v.detach().to(torch.float32).cpu().numpy() for k, v in outputs.items()}

    def prepare(self, spec, cfg, inputs):
        import torch

        k = _build(spec.name, cfg)
        t = {n: torch.from_numpy(np.ascontiguousarray(v)).to("mps") for n, v in inputs.items()}
        if spec.name == "softmax":
            out = torch.empty_like(t["x"])
            args = (t["x"], out)
        elif spec.name == "rmsnorm":
            out = torch.empty_like(t["x"])
            args = (t["x"], t["w"], out)
        elif spec.name == "gemv":
            out = torch.empty(cfg["N"], dtype=torch.float16, device="mps")
            args = (t["W"], t["x"], out)
        else:
            raise NotImplementedError(spec.name)
        torch.mps.synchronize()

        def run():
            k(*args)
            return {"out": out}

        return run


BACKEND = TileLangBackend()

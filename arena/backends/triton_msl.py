"""Triton on Metal, via the mocusez/triton-metal port.

Port: https://github.com/mocusez/triton-metal (release 20261122, wheel
triton-3.9.0+gitfaeadbc2-cp312-abi3-macosx_15_0_arm64.whl). It replaces the
`triton` package: @triton.jit kernels lower TTGIR -> Metal Shading Language, and
launching goes through `torch.mps.compile_shader` on PyTorch's MPS stream, so
kernels take ordinary torch MPS tensors (zero-copy) and `torch.mps.synchronize()`
waits for them. Needs torch with MPS + `torch.mps.compile_shader` (>= 2.7) and
macOS 15+.

Install (wheel has no dependencies; does not touch numpy/mlx/torch):
    gh release download 20261122 -R mocusez/triton-metal -p '*.whl'
    uv pip install --python .venv/bin/python triton-3.9.0+gitfaeadbc2-*.whl

Kernels are plain Triton source (the same code would run on the CUDA/ROCm
backends). Outputs are allocated once in `prepare`, so `run()` is just the
kernel launch (Triton's Python launcher overhead included).
"""

from __future__ import annotations

from arena.backends.torch_mps import TorchBase, torch_mps_available
from arena.kernels import EPS

PORT = "mocusez/triton-metal"
WHEEL = "triton-3.9.0+gitfaeadbc2 (mocusez/triton-metal release 20261122)"

_K = None  # lazily built dict of jitted kernels


def _kernels():
    global _K
    if _K is not None:
        return _K
    import triton
    import triton.language as tl

    @triton.jit
    def softmax_k(x_ptr, out_ptr, C, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < C
        x = tl.load(x_ptr + row * C + offs, mask=mask, other=-float("inf"))
        x = x - tl.max(x, axis=0)
        e = tl.exp(x)
        tl.store(out_ptr + row * C + offs, e / tl.sum(e, axis=0), mask=mask)

    @triton.jit
    def rmsnorm_k(x_ptr, w_ptr, out_ptr, D, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        r = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * D + offs, (x * r * w).to(tl.float16), mask=mask)

    @triton.jit
    def gemv_k(W_ptr, x_ptr, out_ptr, N, K, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        rn = pid * BN + tl.arange(0, BN)
        nmask = rn < N
        acc = tl.zeros((BN,), dtype=tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            kmask = rk < K
            w = tl.load(W_ptr + rn[:, None] * K + rk[None, :],
                        mask=nmask[:, None] & kmask[None, :], other=0.0)
            xv = tl.load(x_ptr + rk, mask=kmask, other=0.0)
            acc += tl.sum(w.to(tl.float32) * xv.to(tl.float32)[None, :], axis=1)
        tl.store(out_ptr + rn, acc.to(tl.float16), mask=nmask)

    _K = {"softmax": softmax_k, "rmsnorm": rmsnorm_k, "gemv": gemv_k,
          "next_pow2": triton.next_power_of_2, "cdiv": triton.cdiv}
    return _K


class TritonMSL(TorchBase):
    name = "triton_msl"
    label = f"Triton (Metal port: {PORT})"
    kind = "third_party"
    kernels = ("softmax", "rmsnorm", "gemv")
    notes = {
        "softmax": "one program per row, whole row in one block",
        "rmsnorm": "one program per row, whole row in one block",
        "gemv": "BN=16 rows x BK=128 tile per program, fp32 accumulate",
    }

    def available(self):
        ok, reason = torch_mps_available()
        if not ok:
            return ok, reason
        try:
            import torch
            import triton
        except Exception as e:
            return False, f"triton not importable ({type(e).__name__}: {e}); install {WHEEL}"
        if not hasattr(torch.mps, "compile_shader"):
            return False, f"{PORT} needs torch.mps.compile_shader (torch >= 2.7); have {torch.__version__}"
        try:
            backends = triton.backends.backends
            if "metal" not in backends:
                return False, f"installed triton {triton.__version__} has no 'metal' backend " \
                              f"(found {sorted(backends)}); install {WHEEL}"
        except Exception:
            pass  # registry layout differs; the launch itself will tell
        try:
            _kernels()
        except Exception as e:
            return False, f"defining Triton kernels failed: {type(e).__name__}: {e}"
        return True, ""

    def prepare(self, spec, cfg, inputs):
        import torch

        K = _kernels()
        t = self.to_dev(inputs)
        k = spec.name
        if k == "softmax":
            R, C = cfg["R"], cfg["C"]
            x = t["x"]
            out = torch.empty_like(x)
            fn, B = K["softmax"], K["next_pow2"](C)

            def run():
                fn[(R,)](x, out, C, BLOCK=B)
                return {"out": out}
        elif k == "rmsnorm":
            T, D = cfg["T"], cfg["D"]
            x, w = t["x"], t["w"]
            out = torch.empty_like(x)
            fn, B = K["rmsnorm"], K["next_pow2"](D)

            def run():
                fn[(T,)](x, w, out, D, EPS, BLOCK=B)
                return {"out": out}
        elif k == "gemv":
            N, Kd = cfg["N"], cfg["K"]
            W, x = t["W"], t["x"]
            out = torch.empty(N, dtype=torch.float16, device="mps")
            fn, BN, BK = K["gemv"], 16, 128
            grid = (K["cdiv"](N, BN),)

            def run():
                fn[grid](W, x, out, N, Kd, BN=BN, BK=BK)
                return {"out": out}
        else:
            raise NotImplementedError(k)
        torch.mps.synchronize()
        return run


BACKEND = TritonMSL()

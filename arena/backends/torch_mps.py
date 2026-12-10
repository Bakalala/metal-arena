"""PyTorch eager on MPS."""

from __future__ import annotations

import math

import numpy as np

from arena.backends.base import Backend
from arena.kernels import ADAM, EPS, Q4_GROUP


def torch_mps_available():
    try:
        import torch
    except Exception as e:
        return False, f"torch not importable: {e}"
    if not torch.backends.mps.is_available():
        return False, "torch MPS backend not available"
    return True, ""


class TorchBase(Backend):
    def available(self):
        return torch_mps_available()

    def sync(self):
        import torch

        torch.mps.synchronize()

    def peak_memory(self, run):
        """Peak live MPS allocation during one call, sampled after every
        dispatched aten op (when that op's inputs and output are both alive).
        torch.mps has no peak counter; driver_allocated_memory sits on a
        pre-reserved heap and doesn't move."""
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode

        class _Peak(TorchDispatchMode):
            peak = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                self.peak = max(self.peak, torch.mps.current_allocated_memory())
                return out

        torch.mps.synchronize()
        torch.mps.empty_cache()
        base = torch.mps.current_allocated_memory()
        mode = _Peak()
        with mode:
            out = run()
        torch.mps.synchronize()
        peak = max(mode.peak, torch.mps.current_allocated_memory()) - base
        del out
        return peak, "torch: peak of current_allocated_memory sampled after each aten op (outputs included)"

    def to_numpy(self, outputs):
        import torch

        return {k: v.detach().to(torch.float32).cpu().numpy() if v.is_floating_point() else v.cpu().numpy()
                for k, v in outputs.items()}

    @staticmethod
    def to_dev(inputs):
        import torch

        out = {}
        for k, v in inputs.items():
            if v.dtype == np.uint32:  # torch has limited uint32 support; reinterpret as int32
                v = v.view(np.int32)
            out[k] = torch.from_numpy(np.ascontiguousarray(v)).to("mps")
        torch.mps.synchronize()
        return out

    # ---- per-kernel functions (shared with torch_compile) -----------------
    @staticmethod
    def build_fns(cfg, t, spec_name):
        """Return (fn, args) such that fn(*args) -> dict of outputs."""
        import torch
        import torch.nn.functional as F

        k = spec_name
        if k == "rmsnorm":
            D = cfg["D"]
            return (lambda x, w: {"out": F.rms_norm(x, (D,), w, EPS)}), (t["x"], t["w"])
        if k == "softmax":
            return (lambda x: {"out": torch.softmax(x, dim=-1)}), (t["x"],)
        if k == "silu_mul":
            return (lambda g, u: {"out": F.silu(g) * u}), (t["g"], t["u"])
        if k == "gemv":
            return (lambda W, x: {"out": W @ x}), (t["W"], t["x"])
        if k == "gemm":
            return (lambda x, W: {"out": F.linear(x, W)}), (t["x"], t["W"])
        if k == "q4_gemv":
            shifts = torch.arange(0, 32, 4, device="mps", dtype=torch.int32)

            def q4(wq, scales, biases, x):
                N = wq.shape[0]
                q = (wq[:, :, None] >> shifts) & 0xF  # arithmetic shift is fine: we mask to 4 bits
                q = q.reshape(N, -1, Q4_GROUP).to(x.dtype)
                w = (q * scales[:, :, None] + biases[:, :, None]).reshape(N, -1)
                return {"out": w @ x}
            return q4, (t["wq"], t["scales"], t["biases"], t["x"])
        if k == "attention_decode":
            scale = 1.0 / math.sqrt(cfg["Dh"])

            def attn(q, kk, vv):
                o = F.scaled_dot_product_attention(q[None, :, None, :], kk[None], vv[None],
                                                   scale=scale, enable_gqa=True)
                return {"out": o[0, :, 0, :]}
            return attn, (t["q"], t["k"], t["v"])
        if k == "softmax_bwd":
            # The exact kernel autograd calls for softmax backward.
            return (lambda y, dy: {"dx": torch._softmax_backward_data(dy, y, -1, torch.float32)}), (t["y"], t["dy"])
        if k == "rmsnorm_bwd":
            D = cfg["D"]

            def bwd(x, w, dy):
                _, vjp = torch.func.vjp(lambda x, w: F.rms_norm(x, (D,), w, EPS), x, w)
                dx, dw = vjp(dy)
                return {"dx": dx, "dw": dw}
            return bwd, (t["x"], t["w"], t["dy"])
        if k == "cross_entropy":
            def ce(logits, targets):
                loss, vjp = torch.func.vjp(lambda l: F.cross_entropy(l, targets), logits)
                (g,) = vjp(torch.ones_like(loss))
                return {"loss": loss, "dlogits": g}
            return ce, (t["logits"], t["targets"].long())
        if k == "adamw_step":
            h = ADAM
            bc1 = 1 - h["beta1"] ** h["step"]
            bc2 = 1 - h["beta2"] ** h["step"]

            def step(p, g, m, v):
                p = p - h["lr"] * h["wd"] * p
                m = h["beta1"] * m + (1 - h["beta1"]) * g
                v = h["beta2"] * v + (1 - h["beta2"]) * g * g
                p = p - h["lr"] * (m / bc1) / (torch.sqrt(v / bc2) + h["eps"])
                return {"p": p, "m": m, "v": v}
            return step, (t["p"], t["g"], t["m"], t["v"])
        if k == "linear_cross_entropy":
            def lce(h, W, targets):
                loss, vjp = torch.func.vjp(lambda a, b: F.cross_entropy(F.linear(a, b), targets), h, W)
                dh, dW = vjp(torch.ones_like(loss))
                return {"loss": loss, "dh": dh, "dW": dW}
            return lce, (t["h"], t["W"], t["targets"].long())
        if k == "linear_bwd":
            return (lambda x, W, dy: {"dx": dy @ W, "dW": dy.t() @ x}), (t["x"], t["W"], t["dy"])
        raise NotImplementedError(k)


ALL = ("rmsnorm", "softmax", "silu_mul", "gemv", "gemm", "q4_gemv", "attention_decode",
       "softmax_bwd", "rmsnorm_bwd", "cross_entropy", "adamw_step", "linear_bwd",
       "linear_cross_entropy")


class TorchMPS(TorchBase):
    name = "torch_mps"
    label = "PyTorch eager (MPS)"
    kind = "framework"
    kernels = ALL
    notes = {
        "q4_gemv": "naive: dequantize then matmul (no fused kernel for this format)",
        "rmsnorm_bwd": "autograd backward of F.rms_norm on a saved graph (backward only)",
        "cross_entropy": "torch.func.vjp of F.cross_entropy (fwd+bwd)",
        "linear_cross_entropy": "naive: torch.func.vjp of F.cross_entropy(F.linear(h, W)), full [T, V] logits",
        "adamw_step": "torch._fused_adamw_ (what AdamW(fused=True) calls)",
    }

    def prepare(self, spec, cfg, inputs):
        import torch

        t = self.to_dev(inputs)
        if spec.name == "adamw_step" and hasattr(torch, "_fused_adamw_"):
            return self._fused_adamw(t)
        if spec.name == "rmsnorm_bwd":
            return self._rmsnorm_bwd_saved_graph(cfg, t)
        fn, args = self.build_fns(cfg, t, spec.name)
        return lambda: fn(*args)

    @staticmethod
    def _rmsnorm_bwd_saved_graph(cfg, t):
        """Backward only, as in a training step: the forward runs once here,
        autograd keeps what it saved, and each call runs just the backward."""
        import torch
        import torch.nn.functional as F

        xr = t["x"].detach().requires_grad_()
        wr = t["w"].detach().requires_grad_()
        y = F.rms_norm(xr, (cfg["D"],), wr, EPS)
        dy = t["dy"]

        def run():
            dx, dw = torch.autograd.grad(y, (xr, wr), dy, retain_graph=True)
            return {"dx": dx, "dw": dw}

        return run

    @staticmethod
    def _fused_adamw(t):
        """PyTorch's own fused AdamW kernel. Updates p, m, v in place."""
        import torch

        h = ADAM
        p, g, m, v = t["p"], t["g"], t["m"], t["v"]
        step = torch.tensor(float(h["step"]), device="mps")

        def run():
            torch._fused_adamw_([p], [g], [m], [v], [], [step], lr=h["lr"], beta1=h["beta1"],
                                beta2=h["beta2"], weight_decay=h["wd"], eps=h["eps"],
                                amsgrad=False, maximize=False)
            return {"p": p, "m": m, "v": v}

        return run


BACKEND = TorchMPS()

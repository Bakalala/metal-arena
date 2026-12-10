"""tinygrad on its METAL device. Kernels are written as tinygrad tensor
expressions and wrapped in TinyJit (tinygrad's way to replay a captured
kernel schedule without re-scheduling every call)."""

from __future__ import annotations

import math

import numpy as np

from arena.backends.base import Backend
from arena.kernels import ADAM, EPS, Q4_GROUP


class TinygradBackend(Backend):
    name = "tinygrad"
    label = "tinygrad (METAL, TinyJit)"
    kind = "third_party"
    kernels = ("rmsnorm", "softmax", "silu_mul", "gemv", "gemm", "q4_gemv", "attention_decode",
               "softmax_bwd", "rmsnorm_bwd", "cross_entropy", "adamw_step", "linear_bwd",
               "linear_cross_entropy")
    notes = {
        "q4_gemv": "naive: dequantize then matmul (tinygrad fuses what it can)",
        "rmsnorm_bwd": "tinygrad Tensor.gradient (lazy; forward output itself not realized)",
        "cross_entropy": "tinygrad autograd (fwd+bwd)",
    }

    def available(self):
        try:
            from tinygrad import Device
        except Exception as e:
            return False, f"tinygrad not importable: {e}"
        if Device.DEFAULT != "METAL":
            return False, f"tinygrad default device is {Device.DEFAULT}, not METAL"
        return True, ""

    def sync(self):
        from tinygrad import Device

        Device["METAL"].synchronize()

    def to_numpy(self, outputs):
        return {k: v.numpy().astype(np.float32) for k, v in outputs.items()}

    def prepare(self, spec, cfg, inputs):
        from tinygrad import Tensor, TinyJit, dtypes

        t = {k: Tensor(np.ascontiguousarray(v)).realize() for k, v in inputs.items()}
        self.sync()
        k = spec.name

        if k == "rmsnorm":
            def f(x, w):
                xf = x.float()
                return {"out": (xf * (xf.square().mean(-1, keepdim=True) + EPS).rsqrt() * w.float()).cast(dtypes.half)}
            args = (t["x"], t["w"])
        elif k == "softmax":
            f, args = (lambda x: {"out": x.softmax(-1)}), (t["x"],)
        elif k == "silu_mul":
            f, args = (lambda g, u: {"out": (g.float().silu() * u.float()).cast(dtypes.half)}), (t["g"], t["u"])
        elif k == "gemv":
            f, args = (lambda W, x: {"out": W @ x}), (t["W"], t["x"])
        elif k == "gemm":
            f, args = (lambda x, W: {"out": x @ W.T}), (t["x"], t["W"])
        elif k == "q4_gemv":
            shifts = Tensor(np.arange(0, 32, 4, dtype=np.uint32)).realize()

            def f(wq, scales, biases, x):
                N = wq.shape[0]
                q = ((wq.unsqueeze(-1) >> shifts) & 0xF).reshape(N, -1, Q4_GROUP).cast(dtypes.half)
                w = (q * scales.unsqueeze(-1) + biases.unsqueeze(-1)).reshape(N, -1)
                return {"out": w @ x}
            args = (t["wq"], t["scales"], t["biases"], t["x"])
        elif k == "attention_decode":
            g = cfg["Hq"] // cfg["Hkv"]
            scale = 1.0 / math.sqrt(cfg["Dh"])

            def f(q, kk, vv):
                Hkv, S, D = kk.shape
                qg = q.reshape(Hkv, g, D).float()
                s = (qg @ kk.float().transpose(1, 2)) * scale  # [Hkv, g, S]
                o = s.softmax(-1) @ vv.float()  # [Hkv, g, D]
                return {"out": o.reshape(Hkv * g, D).cast(dtypes.half)}
            args = (t["q"], t["k"], t["v"])
        elif k == "softmax_bwd":
            f, args = (lambda y, dy: {"dx": y * (dy - (dy * y).sum(-1, keepdim=True))}), (t["y"], t["dy"])
        elif k == "rmsnorm_bwd":
            def f(x, w, dy):
                y = x * (x.square().mean(-1, keepdim=True) + EPS).rsqrt() * w
                dx, dw = y.gradient(x, w, gradient=dy)
                return {"dx": dx, "dw": dw}
            args = (t["x"], t["w"], t["dy"])
        elif k == "cross_entropy":
            def f(logits, targets):
                loss = logits.sparse_categorical_crossentropy(targets)
                (g,) = loss.gradient(logits)
                return {"loss": loss, "dlogits": g}
            args = (t["logits"], t["targets"])
        elif k == "adamw_step":
            h = ADAM
            bc1 = 1 - h["beta1"] ** h["step"]
            bc2 = 1 - h["beta2"] ** h["step"]

            def f(p, g, m, v):
                p = p - h["lr"] * h["wd"] * p
                m = h["beta1"] * m + (1 - h["beta1"]) * g
                v = h["beta2"] * v + (1 - h["beta2"]) * g * g
                p = p - h["lr"] * (m / bc1) / ((v / bc2).sqrt() + h["eps"])
                return {"p": p, "m": m, "v": v}
            args = (t["p"], t["g"], t["m"], t["v"])
        elif k == "linear_cross_entropy":
            def f(h, W, targets):
                loss = (h @ W.T).sparse_categorical_crossentropy(targets)
                dh, dW = loss.gradient(h, W)
                return {"loss": loss, "dh": dh, "dW": dW}
            args = (t["h"], t["W"], t["targets"])
        elif k == "linear_bwd":
            f, args = (lambda x, W, dy: {"dx": dy @ W, "dW": dy.T @ x}), (t["x"], t["W"], t["dy"])
        else:
            raise NotImplementedError(k)

        def body(*a):
            out = f(*a)
            return {kk: v.realize() for kk, v in out.items()}

        jit = TinyJit(body)

        def run():
            out = jit(*args)
            # TinyJit reuses its output buffers; copy-free view is fine because
            # the harness reads results right after the first call.
            return out

        return run


BACKEND = TinygradBackend()

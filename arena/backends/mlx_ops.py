"""MLX built-in ops: the framework baseline.

Uses the most idiomatic fast path MLX offers for each kernel (mx.fast.* where
it exists, mx.compile for elementwise chains, autodiff for backward passes).
"""

from __future__ import annotations

import math

from arena.backends.base import Backend
from arena.backends.mlx_common import MLXMixin, mlx_available, to_mx
from arena.kernels import ADAM, EPS, Q4_GROUP, adamw_scalars


class MLXOps(MLXMixin, Backend):
    name = "mlx_ops"
    label = "MLX built-in ops"
    kind = "framework"
    kernels = ("rmsnorm", "softmax", "silu_mul", "gemv", "gemm", "q4_gemv", "attention_decode",
               "softmax_bwd", "rmsnorm_bwd", "cross_entropy", "adamw_step", "linear_bwd",
               "linear_cross_entropy")
    notes = {
        "linear_cross_entropy": "naive: mx.value_and_grad of CE(h @ W.T), full [T, V] logits",
        "rmsnorm_bwd": "mx.vjp of mx.fast.rms_norm (forward output unused, so lazily never computed)",
        "cross_entropy": "mx.value_and_grad (fwd+bwd)",
    }

    def available(self):
        return mlx_available()

    def prepare(self, spec, cfg, inputs):
        import mlx.core as mx
        import mlx.nn as nn

        a = to_mx(inputs)
        k = spec.name

        if k == "rmsnorm":
            fn = lambda: {"out": mx.fast.rms_norm(a["x"], a["w"], EPS)}
        elif k == "softmax":
            fn = lambda: {"out": mx.softmax(a["x"], axis=-1)}
        elif k == "silu_mul":
            f = mx.compile(lambda g, u: nn.silu(g) * u)
            fn = lambda: {"out": f(a["g"], a["u"])}
        elif k == "gemv":
            fn = lambda: {"out": a["W"] @ a["x"]}
        elif k == "gemm":
            fn = lambda: {"out": a["x"] @ a["W"].T}
        elif k == "q4_gemv":
            x = a["x"][None, :]
            fn = lambda: {"out": mx.quantized_matmul(x, a["wq"], a["scales"], a["biases"],
                                                     transpose=True, group_size=Q4_GROUP, bits=4)[0]}
        elif k == "attention_decode":
            q = a["q"][None, :, None, :]  # [1, Hq, 1, D]
            kk, vv = a["k"][None], a["v"][None]  # [1, Hkv, S, D]
            scale = 1.0 / math.sqrt(cfg["Dh"])
            fn = lambda: {"out": mx.fast.scaled_dot_product_attention(q, kk, vv, scale=scale)[0, :, 0, :]}
        elif k == "softmax_bwd":
            f = mx.compile(lambda y, dy: y * (dy - mx.sum(dy * y, axis=-1, keepdims=True)))
            fn = lambda: {"dx": f(a["y"], a["dy"])}
        elif k == "rmsnorm_bwd":
            def f(x, w, dy):
                _, (dx, dw) = mx.vjp(lambda x, w: mx.fast.rms_norm(x, w, EPS), [x, w], [dy])
                return dx, dw
            fn = lambda: dict(zip(("dx", "dw"), f(a["x"], a["w"], a["dy"])))
        elif k == "cross_entropy":
            def loss_fn(logits, t):
                return mx.mean(nn.losses.cross_entropy(logits, t))
            vg = mx.compile(mx.value_and_grad(loss_fn))
            def fn():
                loss, g = vg(a["logits"], a["targets"])
                return {"loss": loss, "dlogits": g}
        elif k == "adamw_step":
            h = ADAM
            bc1, bc2 = adamw_scalars()[5:7]

            @mx.compile
            def step(p, g, m, v):
                p = p - h["lr"] * h["wd"] * p
                m = h["beta1"] * m + (1 - h["beta1"]) * g
                v = h["beta2"] * v + (1 - h["beta2"]) * g * g
                p = p - h["lr"] * (m / float(bc1)) / (mx.sqrt(v / float(bc2)) + h["eps"])
                return p, m, v
            fn = lambda: dict(zip(("p", "m", "v"), step(a["p"], a["g"], a["m"], a["v"])))
        elif k == "linear_cross_entropy":
            t = a["targets"]

            def lce(h, W):
                return mx.mean(nn.losses.cross_entropy(h @ W.T, t))
            vg = mx.compile(mx.value_and_grad(lce, argnums=(0, 1)))

            def fn():
                loss, (dh, dW) = vg(a["h"], a["W"])
                return {"loss": loss, "dh": dh, "dW": dW}
        elif k == "linear_bwd":
            fn = lambda: {"dx": a["dy"] @ a["W"], "dW": a["dy"].T @ a["x"]}
        else:
            raise NotImplementedError(k)
        return self.wrap(fn)


BACKEND = MLXOps()

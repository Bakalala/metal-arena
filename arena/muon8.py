"""Muon with 8-bit momentum, for the layer-wise full fine-tune (arena/big_ft.py).

Muon (Keller Jordan, 2024): keep one momentum buffer per weight matrix, and step along
the orthogonalized momentum (Newton-Schulz iteration: the nearest semi-orthogonal
matrix, i.e. all singular values pushed to ~1). It has no second moment, which is the
state that is risky to quantize in 8-bit Adam (arXiv 2407.11722). 8-bit Muon
(arXiv 2509.23106) stores the momentum with plain linear blockwise 8-bit codes.

Here:
- 2-D parameters: Muon. Momentum is an EMA, m = mu*m + (1-mu)*g, and the Nesterov
  direction is (1-mu)*g + mu*m (the same formulas and order as mlx.optimizers.Muon).
  The momentum is stored as `state_format`:
    "int8_linear" (default, as in 8-bit Muon): blocks of `block`, fp32 absmax scale,
        signed codes s*k/127 (big_ft._Codec with log_range=None);
    "int8_log": the log-spaced signed code that big_ft.Adam8bit uses for its m;
    "fp32" / "bf16": unquantized.
  The update uses the fresh fp32 momentum; quantization error enters from the next
  step on (as in big_ft.Adam8bit).
  fused: None (default) = for the int8 formats, decode + momentum + Nesterov blend +
  re-encode run as one Metal kernel per matrix (arena/muon8_metal.py; bitwise equal to
  the Python path in tests/test_muon8_metal.py) when the default device is a Metal GPU,
  else the Python path below (the reference); True / False force it.
- Other parameters (norm weights, biases): AdamW with fp32 state (they are tiny).
- The embedding and an untied lm_head should NOT be given to Muon (Muon's authors and
  mlx's docs say so): give those parameter groups big_ft.Adam8bit.

Step size:
  scale="match_adam" (default): lr * 0.2 * sqrt(max(rows, cols)) (Moonlight, arXiv
      2502.16982). This makes the update's RMS about 0.2, like AdamW's, so the same
      learning rate can be used for both.
  scale="mlx": lr * sqrt(max(1, rows / cols)), exactly as mlx.optimizers.Muon.
Weight decay is decoupled (p *= 1 - lr*wd, as AdamW and Moonlight); mlx.optimizers.Muon
instead adds wd*p to the gradient. They agree when weight_decay=0.

Cost: the orthogonalization is ~5 * (4*m^2*n + 2*m^3) FLOPs per m x n matrix (m <= n)
per step, independent of the number of tokens. By that arithmetic, ~1.1e13 FLOPs per
step at 0.6B and ~6.7e13 at 1.7B (Qwen3 shapes).
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.optimizers as optim

from arena.big_ft import _Codec

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz5(X, steps=5, eps=1e-7):
    """Same iteration, coefficients and op order as mlx.optimizers.Muon."""
    a, b, c = NS_COEFFS
    t = X.shape[-2] > X.shape[-1]
    if t:
        X = X.T
    X = X / (mx.linalg.norm(X, keepdims=True) + eps)
    for _ in range(steps):
        A = X @ X.T
        B = mx.addmm(b * A, A, A, beta=1.0, alpha=c)
        X = mx.addmm(a * X, B, X, beta=1.0, alpha=1.0)
    return X.T if t else X


def ns_flops(shape, steps=5):
    """Arithmetic FLOP count of newton_schulz5 on a 2-D matrix of this shape."""
    m, n = sorted(shape[-2:]) if len(shape) == 2 else sorted((shape[0], math.prod(shape[1:])))
    return steps * (4 * m * m * n + 2 * m ** 3)


class Muon8bit(optim.Optimizer):
    def __init__(self, learning_rate, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0,
                 scale="match_adam", state_format="int8_linear", block=64, log_range=1e4,
                 adam_betas=(0.9, 0.999), adam_eps=1e-8, compile=True, fused=None):
        super().__init__()
        if state_format not in ("int8_linear", "int8_log", "fp32", "bf16"):
            raise ValueError(f"state_format {state_format!r}")
        if scale not in ("match_adam", "mlx"):
            raise ValueError(f"scale {scale!r}")
        self._maybe_schedule("learning_rate", learning_rate)
        self.momentum, self.nesterov, self.ns_steps = momentum, nesterov, ns_steps
        self.weight_decay, self.scale, self.state_format = weight_decay, scale, state_format
        self.adam_betas, self.adam_eps = tuple(adam_betas), adam_eps
        self.codec = None
        if state_format.startswith("int8"):
            self.codec = _Codec(True, block, None if state_format == "int8_linear" else log_range)
        self.fused = fused
        self._muon = mx.compile(self._muon_fn) if compile else self._muon_fn
        self._ns_step = mx.compile(self._ns_step_fn) if compile else self._ns_step_fn

    # -- state ---------------------------------------------------------------
    @staticmethod
    def is_matrix(p):
        return p.ndim >= 2

    def init_single(self, parameter, state):
        if not self.is_matrix(parameter):
            state["m"] = mx.zeros(parameter.shape, mx.float32)
            state["v"] = mx.zeros(parameter.shape, mx.float32)
        elif self.codec is not None:
            n = parameter.size
            nb = self.codec.nblocks(n)
            state["mq"] = mx.zeros((nb, self.codec.block), self.codec.qdtype)
            state["ms"] = mx.zeros((nb,), mx.float32)
        else:
            state["m"] = mx.zeros(parameter.shape, mx.float32 if self.state_format == "fp32" else mx.bfloat16)

    def state_bytes(self):
        from mlx.utils import tree_flatten
        return sum(v.nbytes for _, v in tree_flatten(self.state) if isinstance(v, mx.array))

    # -- math ----------------------------------------------------------------
    def _step_scale(self, shape2d):
        r, c = shape2d
        if self.scale == "mlx":
            return max(1.0, r / c) ** 0.5
        return 0.2 * math.sqrt(max(r, c))

    def _muon_fn(self, p, g, m_prev, lr):
        """p, g: parameter-shaped; m_prev: fp32 parameter-shaped. -> (new p, new fp32 m)."""
        mu = self.momentum
        gf = g.astype(mx.float32)
        m = mu * m_prev
        m = m + (1 - mu) * gf
        u = gf * (1 - mu) + m * mu if self.nesterov else m
        return self._ns_step_fn(p, u.astype(g.dtype), lr), m

    def _ns_step_fn(self, p, u, lr):
        """p: parameter; u: Newton-Schulz input, parameter-shaped, in the gradient's dtype.
        -> new p."""
        shape = p.shape
        u2 = u.reshape(shape[0], -1)
        O = newton_schulz5(u2, self.ns_steps)
        step = lr.astype(u.dtype) * self._step_scale(u2.shape)
        if self.weight_decay:
            p = p * (1 - lr.astype(p.dtype) * self.weight_decay)
        return p - step * O.reshape(shape)

    def _use_fused(self):
        if self.codec is None:
            return False
        if self.fused is not None:
            return self.fused
        try:
            return (mx.default_device().type == mx.DeviceType.gpu and mx.metal.is_available()
                    and self.codec.block % 32 == 0 and self.codec.block <= 256)
        except Exception:  # noqa: BLE001
            return False

    def _adamw(self, p, g, st, lr):
        b1, b2 = self.adam_betas
        t = self.step.astype(mx.float32)
        lr32 = lr.astype(mx.float32)
        c1 = lr32 / (1 - mx.power(b1, t))
        c2 = mx.rsqrt(1 - mx.power(b2, t))
        gf = g.astype(mx.float32)
        pf = p.astype(mx.float32)
        if self.weight_decay:
            pf = pf * (1 - lr32 * self.weight_decay)
        m = b1 * st["m"] + (1 - b1) * gf
        v = b2 * st["v"] + (1 - b2) * mx.square(gf)
        st["m"], st["v"] = m, v
        return (pf - (c1 * m) / (mx.sqrt(v) * c2 + self.adam_eps)).astype(p.dtype)

    def apply_single(self, gradient, parameter, state):
        lr = self.learning_rate
        if not self.is_matrix(parameter):
            return self._adamw(parameter, gradient, state, lr)
        if self._use_fused():
            from arena.muon8_metal import muon8_momentum

            u, state["mq"], state["ms"] = muon8_momentum(
                gradient, state["mq"], state["ms"], self.codec, mu=self.momentum, nesterov=self.nesterov)
            return self._ns_step(parameter, u, lr)
        if self.codec is not None:
            m_prev = self.codec.decode(state["mq"], state["ms"], parameter.shape)
        else:
            m_prev = state["m"].astype(mx.float32)
        new_p, m = self._muon(parameter, gradient, m_prev, lr)
        if self.codec is not None:
            state["mq"], state["ms"] = self.codec.encode(m)
        else:
            state["m"] = m.astype(state["m"].dtype)
        return new_p

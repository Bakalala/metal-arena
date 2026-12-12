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
    "int4_linear": 4-bit codes, two per byte, blocks of `block` (default 128), fp32
        absmax scale, signed codes s*k/7, k in -7..7 (_Codec(bits=4)); 0.53 B/param;
    "int4_log": the same layout with a log-spaced signed code: |k| = 1..7 ->
        s * D^-((7-k)/6), k = 0 -> 0, with D = `log_range` (default 10 for int4: of
        D = 10, 30, 100, 1000 it tracked fp32 momentum best on synthetic gradients, and
        still no better than int4_linear, so int4_linear is the one to use);
    "fp32" / "bf16": unquantized.
  4-bit packing (pack4 / unpack4): a sign-magnitude nibble per element (bit 3 = sign,
  bits 0-2 = |k|), element 2i of a block in the low nibble of byte i, element 2i+1 in
  the high nibble; an all-zero byte is two zeros, so zero-initialized state is m = 0.
  Block size for int4: 128 (as for the first moment in 4-bit Adam, Li et al. 2023,
  arXiv 2309.01507). At 4 bits the fp32 scale is a bigger share: 4/64 = 0.0625 B/param
  at block 64 (+12.5% over the 0.5 B/param of codes) vs 0.031 at 128 (+6.25%); at 3B
  that is 87 MB. On Gaussian synthetic momentum, one encode's relative error was 10.7%
  at block 64 and 11.7% at 128.
  Error at 4 bits is not small: re-encoding the EMA every step accumulates the rounding
  noise (about sqrt(1 / (1 - mu^2)) ~ 3.2x one encode at mu = 0.95). On the synthetic
  gradients above, the stored momentum ended ~38% (relative norm) off the fp32 one
  (cosine 0.935), vs ~1.8% for int8_linear; stochastic rounding was worse (56%). Whether
  that matters for training is what the loss curve measures.
  The update uses the fresh fp32 momentum; quantization error enters from the next
  step on (as in big_ft.Adam8bit).
  fused: None (default) = for the int8 and int4 formats, decode + momentum + Nesterov
  blend + re-encode run as one Metal kernel per matrix (arena/muon8_metal.py; bitwise
  equal to the Python path in tests/test_muon8_metal.py) when the default device is a
  Metal GPU, else the Python path below (the reference); True / False force it.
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
from mlx.utils import tree_flatten, tree_unflatten

from arena.big_ft import _Codec

NS_COEFFS = (3.4445, -4.7750, 2.0315)
FORMATS = ("int8_linear", "int8_log", "int4_linear", "int4_log", "fp32", "bf16")
DEFAULT_BLOCK = {8: 64, 4: 128}
DEFAULT_LOG_RANGE = {8: 1e4, 4: 1e1}


def pack4(codes):
    """int8 codes [nb, block] in -7..7 -> uint8 [nb, block // 2]: sign-magnitude nibbles,
    element 2i in the low nibble of byte i, element 2i+1 in the high nibble."""
    c = codes.astype(mx.int32)
    nib = mx.where(c < 0, (-c) | 8, c).astype(mx.uint8)
    nib = nib.reshape(codes.shape[0], -1, 2)
    return nib[..., 0] | (nib[..., 1] << 4)


def unpack4(packed):
    """uint8 [nb, block // 2] -> int8 codes [nb, block] in -7..7 (inverse of pack4)."""
    nib = mx.stack([packed & 15, packed >> 4], axis=-1).reshape(packed.shape[0], -1)
    mag = (nib & 7).astype(mx.int8)
    return mx.where((nib & 8) > 0, -mag, mag)


def _release(tree):
    """Drop the array references held by a nested dict / list tree (in place)."""
    items = tree.items() if isinstance(tree, dict) else enumerate(tree) if isinstance(tree, list) else ()
    for k, v in list(items):
        if isinstance(v, (dict, list)):
            _release(v)
        else:
            tree[k] = None


def _ns_pre_fn(X, eps=1e-7):
    """newton_schulz5 before its loop: transpose to the wide orientation, normalize."""
    if X.shape[-2] > X.shape[-1]:
        X = X.T
    return X / (mx.linalg.norm(X, keepdims=True) + eps)


def _ns_iter_fn(X):
    """One newton_schulz5 iteration (same ops and order)."""
    a, b, c = NS_COEFFS
    A = X @ X.T
    B = mx.addmm(b * A, A, A, beta=1.0, alpha=c)
    return mx.addmm(a * X, B, X, beta=1.0, alpha=1.0)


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
                 scale="match_adam", state_format="int8_linear", block=None, log_range=None,
                 adam_betas=(0.9, 0.999), adam_eps=1e-8, compile=True, fused=None, inplace=True,
                 pipeline=1):
        super().__init__()
        if state_format not in FORMATS:
            raise ValueError(f"state_format {state_format!r}")
        if scale not in ("match_adam", "mlx"):
            raise ValueError(f"scale {scale!r}")
        self._maybe_schedule("learning_rate", learning_rate)
        self.momentum, self.nesterov, self.ns_steps = momentum, nesterov, ns_steps
        self.weight_decay, self.scale, self.state_format = weight_decay, scale, state_format
        self.adam_betas, self.adam_eps = tuple(adam_betas), adam_eps
        self.codec = None
        self.bits = {"int8": 8, "int4": 4}.get(state_format[:4])
        if self.bits:
            # block / log_range default per width: 64 / 1e4 for int8 (as before), 128 / 1e2 for int4
            block = DEFAULT_BLOCK[self.bits] if block is None else block
            if self.bits == 4 and block % 2:
                raise ValueError(f"int4 needs an even block (got {block})")
            R = None
            if state_format.endswith("_log"):
                R = DEFAULT_LOG_RANGE[self.bits] if log_range is None else log_range
            self.codec = _Codec(True, block, R, bits=self.bits)
        self.fused = fused
        self.inplace = inplace  # LayerwiseTrainer uses update_inplace only if this is set
        self.pipeline = int(pipeline)  # update_inplace: pieces in flight beyond the current one
        self.trace_hook = None  # update_inplace calls it with each parameter's key after its update
        self._muon = mx.compile(self._muon_fn) if compile else self._muon_fn
        self._ns_step = mx.compile(self._ns_step_fn) if compile else self._ns_step_fn
        # the same arithmetic in pieces, evaluated one at a time by update_inplace
        c = mx.compile if compile else (lambda f: f)
        self._mom, self._ns_pre, self._ns_iter, self._ns_post = (
            c(self._mom_fn), c(_ns_pre_fn), c(_ns_iter_fn), c(self._ns_post_fn))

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
            if self.bits == 4:
                state["mq"] = mx.zeros((nb, self.codec.block // 2), mx.uint8)
            else:
                state["mq"] = mx.zeros((nb, self.codec.block), self.codec.qdtype)
            state["ms"] = mx.zeros((nb,), mx.float32)
        else:
            state["m"] = mx.zeros(parameter.shape, mx.float32 if self.state_format == "fp32" else mx.bfloat16)

    def decode_momentum(self, state, shape):
        """The stored momentum as fp32 in `shape` (quantized formats: decoded)."""
        if self.codec is None:
            return state["m"].astype(mx.float32)
        q = unpack4(state["mq"]) if self.bits == 4 else state["mq"]
        return self.codec.decode(q, state["ms"], shape)

    def encode_momentum(self, m):
        """fp32 momentum -> (codes, scales) as stored (int4: packed)."""
        q, s = self.codec.encode(m)
        return (pack4(q) if self.bits == 4 else q), s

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

    def _mom_fn(self, g, m_prev):
        """_muon_fn's momentum part alone: -> (Newton-Schulz input in g's dtype, new fp32 m)."""
        mu = self.momentum
        gf = g.astype(mx.float32)
        m = mu * m_prev
        m = m + (1 - mu) * gf
        u = gf * (1 - mu) + m * mu if self.nesterov else m
        return u.astype(g.dtype), m

    def _ns_post_fn(self, p, X, lr):
        """_ns_step_fn after the iteration: X = newton_schulz5's result before its final
        transpose (shape of the wide orientation). -> new p."""
        shape = p.shape
        r, c = shape[0], math.prod(shape[1:])
        O = X.T if r > c else X
        step = lr.astype(X.dtype) * self._step_scale((r, c))
        if self.weight_decay:
            p = p * (1 - lr.astype(p.dtype) * self.weight_decay)
        return p - step * O.reshape(shape)

    def _ns_step_split(self, p, u, lr, flow=mx.eval):
        """_ns_step evaluated piece by piece (normalize, each Newton-Schulz iteration, the
        weight update), each piece handed to flow() (default: mx.eval): the same ops, so
        the same result (tests), but only one or two iterations' temporaries exist at a
        time. In one evaluation MLX keeps every intermediate of the graph until its
        command buffers complete: measured on the 3B MLP matrix (11008 x 2048 bf16,
        45 MB), 667 MB above the inputs for _ns_step vs 160 MB this way. Returns the new
        p (handed to flow, not necessarily evaluated yet)."""
        X = self._ns_pre(u.reshape(p.shape[0], -1))
        flow(X)
        for _ in range(self.ns_steps):
            X = self._ns_iter(X)
            flow(X)
        out = self._ns_post(p, X, lr)
        flow(out)
        return out

    def _matrix_update_split(self, gref, p, state, flow=mx.eval):
        """apply_single for a matrix, evaluated in pieces through flow(): the momentum step
        (fused kernel or the Python path) and the new state first, then the gradient is
        dropped (gref: a one-element list holding the only other reference), then
        _ns_step_split."""
        lr = self.learning_rate
        g = gref.pop()
        if self._use_fused():
            from arena.muon8_metal import muon4_momentum, muon8_momentum

            fn = muon4_momentum if self.bits == 4 else muon8_momentum
            u, state["mq"], state["ms"] = fn(
                g, state["mq"], state["ms"], self.codec, mu=self.momentum, nesterov=self.nesterov)
        else:
            u, m = self._mom(g, self.decode_momentum(state, p.shape))
            if self.codec is not None:
                state["mq"], state["ms"] = self.encode_momentum(m)
            else:
                state["m"] = m.astype(state["m"].dtype)
            del m
        flow(u, *[v for v in state.values() if isinstance(v, mx.array)])
        del g
        return self._ns_step_split(p, u, lr, flow)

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
            ok = (self.codec.block % 64 == 0 and self.codec.block <= 512) if self.bits == 4 else \
                (self.codec.block % 32 == 0 and self.codec.block <= 256)
            return mx.default_device().type == mx.DeviceType.gpu and mx.metal.is_available() and ok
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

    def _state_at(self, key):
        st = self.state
        for part in key.split("."):
            st = st[int(part)] if isinstance(st, (list, tuple)) else st[part]
        return st

    def update_inplace(self, module, gradients):
        """Same result as update(module, gradients) (same per-parameter arithmetic, same
        state, step counted once), but one parameter at a time: each is taken out of
        `module`, updated and evaluated (with its state) before the next, so the old
        weight's buffer is freed as soon as its new value exists and only one matrix's
        momentum / Newton-Schulz temporaries are alive at a time. update() builds the
        whole group's graph and evaluates it at once (measured at 1.7B / 1k: +0.76 GiB
        above the layer's gradients during a layer's update; this: see big-ft.jsonl).
        `gradients` must name every parameter of `module`; entries of a plain dict /
        list tree are released (set to None) as they are used, so a caller that drops
        its own references lets each gradient be freed right after its update."""
        flat_g = tree_flatten(gradients)
        if not self._initialized:
            self.init(gradients)
        for param, scheduler in self._schedulers.items():
            self.state[param] = scheduler(self.step)
        self.state["step"] = self.step + 1
        params = dict(tree_flatten(module.parameters()))
        if set(params) != {k for k, _ in flat_g}:
            raise ValueError("update_inplace: gradients must cover exactly the module's parameters")
        module.update(tree_unflatten([(k, mx.zeros((0,), params[k].dtype)) for k, _ in flat_g]))
        _release(gradients)
        mx.eval(self.state["step"], self.learning_rate)
        # pieces are submitted with mx.async_eval and waited for `pipeline` pieces later:
        # the GPU stays busy while Python builds the next piece, and at most pipeline + 1
        # pieces' temporaries are in flight (0: wait for each piece)
        pend = []

        def flow(*arrs):
            mx.async_eval(*arrs)
            pend.append(arrs)
            while len(pend) > self.pipeline:
                mx.eval(*pend.pop(0))

        def drain():
            while pend:
                mx.eval(*pend.pop(0))

        new = []
        for i in range(len(flat_g)):
            k, g = flat_g[i]
            flat_g[i] = None
            p = params.pop(k)
            st = self._state_at(k)
            if self.is_matrix(p):
                gref = [g]
                del g
                p = self._matrix_update_split(gref, p, st, flow)
            else:
                p = self.apply_single(g, p, st)
                del g
                flow(p, *[v for v in st.values() if isinstance(v, mx.array)])
            new.append((k, p))
            del p
            if self.trace_hook is not None:
                drain()
                self.trace_hook(k)
        drain()
        module.update(tree_unflatten(new))

    def apply_single(self, gradient, parameter, state):
        lr = self.learning_rate
        if not self.is_matrix(parameter):
            return self._adamw(parameter, gradient, state, lr)
        if self._use_fused():
            from arena.muon8_metal import muon4_momentum, muon8_momentum

            fn = muon4_momentum if self.bits == 4 else muon8_momentum
            u, state["mq"], state["ms"] = fn(
                gradient, state["mq"], state["ms"], self.codec, mu=self.momentum, nesterov=self.nesterov)
            return self._ns_step(parameter, u, lr)
        m_prev = self.decode_momentum(state, parameter.shape)
        new_p, m = self._muon(parameter, gradient, m_prev, lr)
        if self.codec is not None:
            state["mq"], state["ms"] = self.encode_momentum(m)
        else:
            state["m"] = m.astype(state["m"].dtype)
        return new_p

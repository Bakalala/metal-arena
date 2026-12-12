"""Full-parameter fine-tuning of models that don't fit naively: layer-wise backward
with a fused per-layer optimizer update, plus an Adam whose m and v are 8-bit.

Pieces (all MLX, built on mlx-lm's Qwen3 modules so arena's attention patch applies):

* LayerwiseTrainer: forward one decoder layer at a time, keeping only each layer's
  input; backward = vjp of (final norm + head + loss), then for layers L-1..0
  recompute the layer from its saved input under mx.vjp, update that layer's
  parameters right away (LOMO-style) and drop its gradients. At most one layer's
  gradients exist at a time, plus (tied embeddings) the head gradient, which is
  held until the embedding-lookup gradient is known so the shared weight gets one
  update with the sum. The result is exactly the gradient of the whole model.
* Adam8bit: an mlx.optimizers.Optimizer whose m and sqrt(v) are stored as 8-bit
  codes in blocks of 64 with one fp32 scale (the block absmax) per block, decoded
  to fp32 for the update and re-encoded after it. The 8-bit map is logarithmic
  (uniform relative precision); see `_Codec` for why.
* AdamTyped: the same Adam/AdamW arithmetic with m and v stored plainly in a chosen
  dtype (bfloat16 by default), to isolate the effect of the 8-bit states.
* On the GPU, Adam8bit's 8-bit tensors go through one fused Metal kernel per tensor
  (arena/adam8_metal.py), bitwise equal to the Python path; updates of big tensors
  write into the weight's own buffer (update_inplace).
* Memory options of LayerwiseTrainer (see its docstring): split_embed and head_grad_rows
  (on: the tied head gradient is never held, nor built in full with cce_dev's dw_rows),
  layer_vjp="split", mlp_chunk, save_every (off). Muon groups update one matrix at a
  time (muon8.Muon8bit.update_inplace). mem_trace records MLX memory per phase (CLI:
  --mem-trace, printed live with wall-clock stamps; --trace-layers for every layer).

  python -m arena.big_ft --config 1.7b --opt adam8 --seq 1024 --steps 5 --loss cce --attn ours

The run loop and its JSON line mirror arena/train_step.py (tokens/s, MLX peak,
phys_footprint, swap). `memory_arithmetic()` prints what each piece needs by
arithmetic from the shapes; it is not a measurement.
"""
import argparse
import json
import math
import os
import statistics
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

# Qwen/Qwen3-1.7B config.json, from memory (not downloaded here): the fields below
# are the ones mlx-lm's qwen3.ModelArgs reads. Parameter count from these shapes:
# 1,720,574,976 (1.41 B non-embedding), consistent with the model card's 1.7 B / 1.4 B.
QWEN3_1_7B = dict(
    model_type="qwen3", hidden_size=2048, num_hidden_layers=28, intermediate_size=6144,
    num_attention_heads=16, num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6,
    vocab_size=151936, max_position_embeddings=40960, rope_theta=1000000.0,
    tie_word_embeddings=True,
)
# "3B (Qwen3 architecture, Qwen2.5-3B dimensions)": Qwen3 has no 3B model, so this is
# the Qwen3 block (q/k RMSNorm, no qkv bias) with Qwen/Qwen2.5-3B's config.json sizes
# (from memory, not downloaded here). Random init only; there are no pretrained weights
# with these exact shapes. Parameter count from these shapes: 3,085,855,744 (2.77 B
# non-embedding: 36 layers x 77,074,688; embedding 311,164,928, tied). Qwen2.5-3B itself
# is 3.09 B (its qkv biases instead of q/k norms differ by ~0.2 M).
QWEN3_ARCH_3B = dict(
    model_type="qwen3", hidden_size=2048, num_hidden_layers=36, intermediate_size=11008,
    num_attention_heads=16, num_key_value_heads=2, head_dim=128, rms_norm_eps=1e-6,
    vocab_size=151936, max_position_embeddings=32768, rope_theta=1000000.0,
    tie_word_embeddings=True,
)
TINY = dict(  # tests / CPU smoke runs
    model_type="qwen3", hidden_size=64, num_hidden_layers=3, intermediate_size=128,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
    vocab_size=512, max_position_embeddings=512, rope_theta=1000000.0,
    tie_word_embeddings=True,
)


def configs():
    from arena.train_step import QWEN3_0_6B  # train_step imports nothing Metal at module level

    return {"tiny": TINY, "0.6b": QWEN3_0_6B, "1.7b": QWEN3_1_7B, "3b": QWEN3_ARCH_3B}


_LIVE = {"on": False, "t0": None}


def live_trace(phase, active=None, peak=None):
    """If enabled (run_one --mem-trace): print one line to stderr right away, flushed, so a
    run killed mid-step still says how far it got: wall clock (time.time(), to line up with
    an external swap log), seconds since launch, phase, MLX active and peak (since the
    previous peak reset) memory, and this process's physical footprint (current)."""
    if not _LIVE["on"]:
        return
    import sys

    from arena.harness import phys_footprint

    fp = phys_footprint()
    act = mx.get_active_memory() if active is None else active
    pk = mx.get_peak_memory() if peak is None else peak
    now = time.time()
    t0 = _LIVE["t0"] or now
    print(f"[mem] {now:.2f} +{now - t0:7.2f}s {phase:<24} active {act / 2**30:6.3f} GiB  peak {pk / 2**30:6.3f} GiB"
          f"  footprint {(fp[0] / 2**30 if fp else float('nan')):6.3f} GiB", file=sys.stderr, flush=True)


def build_model(config, dtype=mx.bfloat16, seed=0):
    """mlx-lm Qwen3 with `config`'s shapes, random init, cast to `dtype`.
    Evaluated one submodule at a time so the fp32 init never exists all at once."""
    from mlx_lm.models.qwen3 import Model, ModelArgs

    mx.random.seed(seed)
    model = Model(ModelArgs(**config))
    model.set_dtype(dtype)
    for i, layer in enumerate(model.model.layers):
        mx.eval(layer.parameters())
        if i == 0:
            live_trace("build: layer 0")
    live_trace("build: layers")
    mx.eval(model.parameters())
    live_trace("build: all (embedding)")
    return model


# ---------------------------------------------------------------------------
# Losses: f(h [N, D], W [V, D], targets [N]) -> mean loss (scalar)
# ---------------------------------------------------------------------------

def ce_loss(h, W, targets):
    """Plain MLX head + cross-entropy, as mlx-lm's default_loss computes it (CE on
    model-dtype logits, mean in fp32). Builds the full [N, V] logits."""
    logits = h @ W.T
    return nn.losses.cross_entropy(logits, targets).astype(mx.float32).mean()


def metal_cce_loss(module="arena.cce", **knobs):
    """Our cut-cross-entropy Metal kernel (same signature as ce_loss). GPU only;
    imported lazily so this file runs on CPU."""
    import importlib

    return importlib.import_module(module).make_cce(head_grad=True, **knobs)


# ---------------------------------------------------------------------------
# Blockwise 8-bit codec
# ---------------------------------------------------------------------------

class _Codec:
    """Blockwise 8-bit code: x is flattened, padded to a multiple of `block`, and each
    block stores one fp32 scale s = max|x| and one byte per element.

    log_range=D (default): magnitudes are coded on a log grid between s/D and s:
      signed (int8):   code 0 = 0; |code| = k in 1..127 -> s * D^-((127-k)/126)
      unsigned (uint8): code k in 0..255 -> s * D^-((255-k)/255); values below s/D
                        are clamped UP to s/D (there is no zero code).
    log_range=None: linear grid (signed: s*k/127, unsigned: s*k/255, zero exists).

    Encoding picks one of the two neighbouring grid points: the nearer one in linear
    terms (stochastic=False), or the upper one with probability proportional to the
    distance from the lower one (stochastic=True, unbiased: E[decode] = x).

    Error bounds (nearest): with r = D^(1/126) (signed) or D^(1/255) (unsigned),
    |decode(x) - x| <= |x| * (r - 1) / 2 for |x| >= s/D. Below s/D: signed rounds to
    0 or s/D (abs error <= s/(2D)); unsigned returns s/D (abs error <= s/D).
    """

    def __init__(self, signed, block=64, log_range=1e4, bits=8):
        self.signed, self.block, self.bits = signed, block, bits
        # bits=8: K = 127 / 255 as documented above. bits=4 (Muon8bit's int4 formats):
        # K = 7 / 15, codes still returned one per int8/uint8 element (arena/muon8.py
        # packs two per byte); the formulas above hold with 127 -> K, 126 -> K - 1.
        self.K = (2 ** (bits - 1) - 1) if signed else (2 ** bits - 1)
        self.R = None if log_range is None else math.log(log_range)
        self.qdtype = mx.int8 if signed else mx.uint8

    def nblocks(self, n):
        return -(-n // self.block)

    def _level(self, k):  # fraction of the block scale for (non-negative float) code k
        K, R = self.K, self.R
        if R is None:
            return k / K
        if self.signed:
            return mx.where(k > 0, mx.exp(-R * (K - k) / (K - 1)), 0.0)
        return mx.exp(-R * (K - k) / K)

    def _position(self, a):  # continuous code position of fraction a in [0, 1]
        K, R = self.K, self.R
        if R is None:
            return a * K
        la = mx.log(mx.maximum(a, 1e-30))
        return K + ((K - 1) if self.signed else K) * la / R

    def blocks(self, x):
        """x (any shape) -> fp32 [nblocks, block], zero-padded."""
        n = x.size
        f = x.reshape(-1).astype(mx.float32)
        pad = self.nblocks(n) * self.block - n
        if pad:
            f = mx.concatenate([f, mx.zeros((pad,), mx.float32)])
        return f.reshape(-1, self.block)

    def encode_blocks(self, b, key=None):
        """fp32 [nb, block] -> (codes [nb, block] int8/uint8, scales [nb] fp32)."""
        K = self.K
        mag = mx.abs(b)
        s = mx.max(mag, axis=1, keepdims=True)
        a = mag / mx.where(s > 0, s, 1.0)
        kf = mx.clip(mx.floor(self._position(a)), 0, K - 1)
        lo, hi = self._level(kf), self._level(kf + 1)
        p = (a - lo) / (hi - lo)
        r = 0.5 if key is None else mx.random.uniform(shape=b.shape, key=key)
        k = kf + (r < p).astype(mx.float32)
        if self.signed:
            k = mx.where(b < 0, -k, k)
        return k.astype(self.qdtype), s.reshape(-1)

    def decode_blocks(self, q, s):
        """(codes, scales) -> fp32 [nb, block]."""
        k = q.astype(mx.float32)
        if self.signed:
            return mx.where(k < 0, -1.0, 1.0) * self._level(mx.abs(k)) * s[:, None]
        return self._level(k) * s[:, None]

    def encode(self, x, key=None):
        return self.encode_blocks(self.blocks(x), key)

    def decode(self, q, s, shape):
        n = math.prod(shape)
        return self.decode_blocks(q, s).reshape(-1)[:n].reshape(shape)


# ---------------------------------------------------------------------------
# Adam with compact states
# ---------------------------------------------------------------------------

def _adam_math(p, g, m, v, lr, c1, c2, b1, b2, eps, wd, bias_correction):
    """fp32 Adam/AdamW, same formula and order as mlx.optimizers.Adam/AdamW."""
    if wd:
        p = p * (1 - lr * wd)
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * mx.square(g)
    if bias_correction:
        p = p - (c1 * m) / (mx.sqrt(v) * c2 + eps)
    else:
        p = p - lr * m / (mx.sqrt(v) + eps)
    return p, m, v


class _ChunkedAdam(optim.Optimizer):
    """Shared driver: Adam math in fp32, states in a subclass-defined format.

    Tensors with more than `chunk_elems` elements (at 1.7B: only the 311M-element
    embedding) are updated in flat chunks with an mx.eval after each, so the fp32
    temporaries exist for one chunk at a time. Each new chunk is written into one
    preallocated flat buffer (MLX does a slice update in place when nothing else holds
    the array), so the new tensor costs one copy, not chunks + their concatenation.
    update_inplace() goes further and writes into the parameter's own buffer. That eval
    makes such an update impossible to trace inside an outer mx.compile; pass
    chunk_elems=None there. The per-chunk arithmetic is an mx.compile'd pure function
    (compile=True), or a subclass's _update_chunk (Adam8bit: a fused Metal kernel)."""

    def __init__(self, learning_rate, betas=(0.9, 0.999), eps=1e-8, bias_correction=True,
                 weight_decay=0.0, chunk_elems=1 << 24, compile=True):
        super().__init__()
        self._maybe_schedule("learning_rate", learning_rate)
        self.betas, self.eps, self.bias_correction = tuple(betas), eps, bias_correction
        self.weight_decay = weight_decay
        self.chunk_elems = chunk_elems
        self._core = mx.compile(self._core_fn) if compile else self._core_fn

    def _chunk_len(self, n):
        return n if not self.chunk_elems or n <= self.chunk_elems else self.chunk_elems

    def _spans(self, n):
        L = self._chunk_len(n)
        return [(i, min(n, i + L)) for i in range(0, n, L)]

    def _scalars(self):
        lr = self.learning_rate.astype(mx.float32)
        b1, b2 = self.betas
        step = self.step.astype(mx.float32)
        c1 = lr / (1 - mx.power(b1, step))
        c2 = mx.rsqrt(1 - mx.power(b2, step))
        return [lr, c1, c2]

    def _update_chunk(self, p, g, st, scalars, key):
        """Flat chunk p [n], g [n], its state dict -> (new p [n], new state dict)."""
        return self._core(p, g, st, scalars, key)

    def _chunks_into(self, dst, src, gf, state, scalars, spans):
        """Update chunk by chunk, writing each new chunk into dst[a:b] (dst may be src)."""
        for i, (a, b) in enumerate(spans):
            new_p, new_s = self._update_chunk(src[a:b], gf[a:b], self._chunk_state(state, i), scalars,
                                              self._key(state))
            self._set_chunk_state(state, i, new_s)
            mx.eval(new_p, new_s)
            # MLX writes dst[a:b] in place only if nothing else holds dst's buffer; the
            # finished command buffer's completion handler may still hold it right after
            # eval returns (then the write copies the whole tensor: measured 0.6 GB and
            # ~10 ms per chunk on the 1.7B embedding). synchronize() waits for it.
            mx.synchronize()
            dst[a:b] = new_p
            mx.eval(dst)
            del new_p

    def apply_single(self, gradient, parameter, state):
        scalars = self._scalars()
        n = parameter.size
        spans = self._spans(n)
        if len(spans) == 1:
            new_p, new_s = self._update_chunk(parameter.reshape(-1), gradient.reshape(-1),
                                              self._chunk_state(state, 0), scalars, self._key(state))
            self._set_chunk_state(state, 0, new_s)
            return new_p.reshape(parameter.shape)
        out = mx.zeros((n,), parameter.dtype)
        mx.eval(out)
        self._chunks_into(out, parameter.reshape(-1), gradient.reshape(-1), state, scalars, spans)
        return out.reshape(parameter.shape)

    def _state_at(self, key):
        st = self.state
        for part in key.split("."):
            st = st[int(part)] if isinstance(st, (list, tuple)) else st[part]
        return st

    def update_inplace(self, module, gradients):
        """Same result as update(module, gradients) (same arithmetic, same state, step
        counted once), but each parameter is first taken out of `module`, so the update
        can overwrite its buffer chunk by chunk: for a multi-chunk tensor no second copy
        of the weight ever exists. MLX writes in place only when nothing else holds the
        array; if the caller still holds a reference it silently copies (same values, no
        memory saved). The gradient tree must name every parameter of `module`."""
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
        scalars = self._scalars()
        mx.eval(scalars)
        new = []
        for k, g in flat_g:
            p = params.pop(k)
            shape, state = p.shape, self._state_at(k)
            pf = p.reshape(-1)
            mx.eval(pf)
            del p
            spans = self._spans(pf.size)
            if len(spans) == 1:
                pf, new_s = self._update_chunk(pf, g.reshape(-1), self._chunk_state(state, 0), scalars,
                                               self._key(state))
                self._set_chunk_state(state, 0, new_s)
            else:
                self._chunks_into(pf, pf, g.reshape(-1), state, scalars, spans)
            new.append((k, pf.reshape(shape)))
            del pf
        module.update(tree_unflatten(new))

    def _key(self, state):
        return None

    def _chunk_state(self, state, i):
        return {k: v[i] for k, v in state.items() if isinstance(v, list)}

    def _set_chunk_state(self, state, i, new):
        for k, v in new.items():
            state[k][i] = v

    # --- split row update of a [V, D] weight (LayerwiseTrainer's tied embedding) ---
    # The tied embedding's gradient is (head gradient dW) + (lookup gradient, nonzero
    # only in the rows of the step's tokens). begin_rows_update applies the step to every
    # row except `rows` using dW, as soon as dW is known; finish_rows_update applies it
    # to `rows` with their full gradient at the end. Every element gets exactly the update
    # update() would give it (same scalars, same state; states are per element or per
    # row-aligned block), so dW need not be held through the layer loop.

    def _row_unit(self, shape):
        return 1  # states are per element

    def rows_ok(self, shape):
        """Can begin/finish_rows_update split a weight of this shape exactly?"""
        if len(shape) != 2:
            return False
        V, D = shape
        return self._chunk_len(V * D) % D == 0 and D % self._row_unit(shape) == 0

    def begin_rows_update(self, module, g, rows):
        """Pass 1 for module.weight [V, D] with gradient g [V, D]: every row not in `rows`
        (sorted unique numpy ints) is updated; rows in `rows` keep weight and state. The
        step counter advances here (once, as in update). Overwrites the weight's buffer in
        place (see update_inplace); g is only read.
        g may instead be a callable g(r0, R, W_rows) -> the gradient's rows r0 .. r0 + R
        ([R, D], same dtype as a full g would have), called once per chunk, in order, with
        W_rows = those rows of the weight BEFORE this update (chunks below r0 are already
        updated). Then the full gradient never has to exist (LayerwiseTrainer: the tied
        head gradient, computed chunk by chunk by the loss's dw_rows)."""
        if not self._initialized:
            self.init({"weight": module.weight})
        for param, scheduler in self._schedulers.items():
            self.state[param] = scheduler(self.step)
        self.state["step"] = self.step + 1
        scalars = self._scalars()
        mx.eval(scalars)
        p = module.weight
        V, D = p.shape
        module.update({"weight": mx.zeros((0,), p.dtype)})
        state = self.state["weight"]
        pf = p.reshape(-1)
        mx.eval(pf)
        del p
        gf = None if callable(g) else g.reshape(-1)
        for i, (a, b) in enumerate(self._spans(V * D)):
            r0, R = a // D, (b - a) // D
            sel = rows[(rows >= r0) & (rows < r0 + R)] - r0
            st = self._chunk_state(state, i)
            gc = gf[a:b] if gf is not None else g(r0, R, pf[a:b].reshape(R, D)).reshape(-1)
            new_p, new_s = self._update_chunk(pf[a:b], gc, st, scalars, self._key(state))
            del gc
            if sel.size:  # put the held-back rows' old weight and state back
                lr = mx.array(sel)
                old_p = pf[a:b].reshape(R, D)[lr]
                new_p = new_p.reshape(R, D)
                new_p[lr] = old_p
                new_p = new_p.reshape(-1)
                for k in list(new_s):
                    x, shp = new_s[k], new_s[k].shape
                    x = x.reshape(R, -1)
                    x[lr] = st[k].reshape(R, -1)[lr]
                    new_s[k] = x.reshape(shp)
            mx.eval(new_p, new_s)
            del st
            self._set_chunk_state(state, i, new_s)
            mx.synchronize()  # see _chunks_into
            pf[a:b] = new_p
            mx.eval(pf)
            del new_p
        module.update({"weight": pf.reshape(V, D)})
        self._rows_pending = (rows, scalars)

    def finish_rows_update(self, module, g_rows):
        """Pass 2: update the rows held back by begin_rows_update with their gradient
        g_rows [len(rows), D] (same step and scalars as pass 1)."""
        rows, scalars = self._rows_pending
        self._rows_pending = None
        p = module.weight
        V, D = p.shape
        module.update({"weight": mx.zeros((0,), p.dtype)})
        state = self.state["weight"]
        for i, (a, b) in enumerate(self._spans(V * D)):
            r0, R = a // D, (b - a) // D
            idx = ((rows >= r0) & (rows < r0 + R)).nonzero()[0]
            if not idx.size:
                continue
            lr = mx.array(rows[idx] - r0)
            st = {k: v.reshape(R, -1)[lr].reshape((-1,) + v.shape[1:])
                  for k, v in self._chunk_state(state, i).items()}
            new_p, new_s = self._update_chunk(p[lr + r0].reshape(-1), g_rows[mx.array(idx)].reshape(-1),
                                              st, scalars, self._key(state))
            mx.eval(new_p, new_s)
            for k, v in new_s.items():
                x = state[k][i]
                shp = x.shape
                state[k][i] = None
                x = x.reshape(R, -1)
                x[lr] = v.reshape(idx.size, -1)
                state[k][i] = x.reshape(shp)
            mx.eval([state[k][i] for k in new_s])
            mx.synchronize()
            p[lr + r0] = new_p.reshape(-1, D)
            mx.eval(p)
            del new_p, new_s
        module.update({"weight": p})

    def state_nbytes(self):
        """Bytes held in m/v states (excluding step/learning_rate scalars)."""
        return sum(v.nbytes for k, v in tree_flatten(self.state)
                   if k not in ("step", "learning_rate") and not k.endswith(".key"))


class AdamTyped(_ChunkedAdam):
    """Adam/AdamW with m and v stored in `state_dtype` (bfloat16 default, float32 for
    exactness tests); math in fp32. With bias_correction and state_dtype=float32 this is
    mlx.optimizers.Adam(bias_correction=True) (AdamW if weight_decay > 0)."""

    def __init__(self, learning_rate, state_dtype=mx.bfloat16, **kw):
        self.state_dtype = state_dtype
        super().__init__(learning_rate, **kw)

    def init_single(self, parameter, state):
        spans = self._spans(parameter.size)
        state["m"] = [mx.zeros((b - a,), self.state_dtype) for a, b in spans]
        state["v"] = [mx.zeros((b - a,), self.state_dtype) for a, b in spans]

    def _core_fn(self, p, g, st, scalars, key):
        lr, c1, c2 = scalars
        b1, b2 = self.betas
        pn, m, v = _adam_math(p.astype(mx.float32), g.astype(mx.float32),
                              st["m"].astype(mx.float32), st["v"].astype(mx.float32),
                              lr, c1, c2, b1, b2, self.eps, self.weight_decay, self.bias_correction)
        return pn.astype(p.dtype), {"m": m.astype(self.state_dtype), "v": v.astype(self.state_dtype)}


class Adam8bit(_ChunkedAdam):
    """Adam/AdamW with m and sqrt(v) stored as blockwise 8-bit codes (see _Codec):
    m: signed log code (int8, 127 magnitudes + exact zero), one fp32 absmax per block.
    sqrt(v): unsigned log code (uint8, 256 magnitudes, smallest = absmax/v_range), one
    fp32 absmax per block. Per state: 1 byte/element + 4 bytes/block (block 64: 1.0625
    B/param). Each update decodes to fp32, does fp32 Adam (the step uses the fresh fp32
    m, v; quantization error enters from the next step on), then re-encodes.
    Tensors with fewer than `min_8bit_size` elements (norm weights) keep fp32 states.

    Usable on its own like any mlx optimizer (`opt.update(model, grads)`) or per layer
    by LayerwiseTrainer (one instance per parameter group).

    fused: None (default) = use the fused Metal kernel (arena.adam8_metal: one pass per
    tensor/chunk, no fp32 temporaries; bitwise equal to the Python path in
    tests/test_adam8_metal.py) for the 8-bit tensors when the default device is a Metal
    GPU, else the Python path; True / False force it."""

    def __init__(self, learning_rate, block=64, m_range=1e4, v_range=1e4, stochastic=False,
                 min_8bit_size=4096, seed=0, fused=None, **kw):
        self.m_codec = _Codec(True, block, m_range)
        self.v_codec = _Codec(False, block, v_range)
        self.block, self.stochastic, self.min_8bit_size = block, stochastic, min_8bit_size
        self._seed = seed
        self.fused = fused
        super().__init__(learning_rate, **kw)
        if self.chunk_elems:
            self.chunk_elems = max(block, self.chunk_elems // block * block)  # chunk on block edges

    def init_single(self, parameter, state):
        spans = self._spans(parameter.size)
        if parameter.size < self.min_8bit_size:
            state["m"] = [mx.zeros((b - a,), mx.float32) for a, b in spans]
            state["v"] = [mx.zeros((b - a,), mx.float32) for a, b in spans]
            return
        nbs = [self.m_codec.nblocks(b - a) for a, b in spans]
        state["mq"] = [mx.zeros((nb, self.block), mx.int8) for nb in nbs]
        state["ms"] = [mx.zeros((nb,), mx.float32) for nb in nbs]
        state["vq"] = [mx.zeros((nb, self.block), mx.uint8) for nb in nbs]
        state["vs"] = [mx.zeros((nb,), mx.float32) for nb in nbs]
        if self.stochastic:
            state["key"] = mx.random.key(self._seed)

    def _row_unit(self, shape):
        return 1 if math.prod(shape) < self.min_8bit_size else self.block

    def rows_ok(self, shape):
        return not self.stochastic and super().rows_ok(shape)  # pass 2 would draw other keys

    def _use_fused(self):
        if self.fused is not None:
            return self.fused
        try:
            return mx.default_device().type == mx.DeviceType.gpu and mx.metal.is_available()
        except Exception:  # noqa: BLE001
            return False

    def _update_chunk(self, p, g, st, scalars, key):
        if "mq" not in st or not self._use_fused():
            return self._core(p, g, st, scalars, key)
        from arena.adam8_metal import adam8_update

        b1, b2 = self.betas
        pn, mq, ms, vq, vs = adam8_update(
            p, g, st["mq"], st["ms"], st["vq"], st["vs"], scalars, self.m_codec, self.v_codec,
            b1=b1, b2=b2, eps=self.eps, weight_decay=self.weight_decay,
            bias_correction=self.bias_correction, key=key)
        return pn, {"mq": mq, "ms": ms, "vq": vq, "vs": vs}

    def _key(self, state):
        if "key" not in state:
            return None
        state["key"], k = mx.random.split(state["key"])
        return k

    def _core_fn(self, p, g, st, scalars, key):
        lr, c1, c2 = scalars
        b1, b2 = self.betas
        args = (lr, c1, c2, b1, b2, self.eps, self.weight_decay, self.bias_correction)
        if "m" in st:  # small tensor: fp32 states
            pn, m, v = _adam_math(p.astype(mx.float32), g.astype(mx.float32), st["m"], st["v"], *args)
            return pn.astype(p.dtype), {"m": m, "v": v}
        mc, vc = self.m_codec, self.v_codec
        n = p.size
        gb = mc.blocks(g)
        pb = mc.blocks(p)
        m = mc.decode_blocks(st["mq"], st["ms"])
        sv = vc.decode_blocks(st["vq"], st["vs"])
        pn, m, v = _adam_math(pb, gb, m, sv * sv, *args)
        km = kv = None
        if key is not None:
            km, kv = mx.random.split(key)
        mq, ms = mc.encode_blocks(m, km)
        vq, vs = vc.encode_blocks(mx.sqrt(v), kv)
        return pn.reshape(-1)[:n].astype(p.dtype), {"mq": mq, "ms": ms, "vq": vq, "vs": vs}


# ---------------------------------------------------------------------------
# Layer-wise backward with fused per-layer update
# ---------------------------------------------------------------------------

def _swiglu(g, u):
    from mlx_lm.models.activations import swiglu

    return swiglu(g, u)


def _mlp_rows_fn(n, dy, Wg, Wu, Wd):
    """Per-token part of the Qwen3 MLP backward for rows n (norm output), dy: the same
    ops autodiff of down(swiglu(n Wg^T, n Wu^T)) runs. Returns (a, dg, du, dn)."""
    g, u = n @ Wg.T, n @ Wu.T
    a = _swiglu(g, u)
    _, (dg, du) = mx.vjp(_swiglu, [g, u], [dy @ Wd])
    return a, dg, du, dg @ Wg + du @ Wu


def _mlp_wgrad_fn(a, n, dg, du, dy, Wg, Wu, Wd):
    """The MLP weight gradients from full-length buffers, via the Linear's own vjp."""
    _, (dWg,) = mx.vjp(lambda W: n @ W.T, [Wg], [dg])
    _, (dWu,) = mx.vjp(lambda W: n @ W.T, [Wu], [du])
    _, (dWd,) = mx.vjp(lambda W: a @ W.T, [Wd], [dy])
    return dWg, dWu, dWd


@mx.custom_function
def _inject(n, dn):
    """Forward: zeros like n. Backward: hands dn to n (a precomputed cotangent)."""
    return mx.zeros_like(n)


@_inject.vjp
def _inject_vjp(primals, cotangent, output):
    return primals[1], mx.zeros_like(primals[1])


def _mlp_norm_bwd_fn(h, w, dy, dn, eps):
    """(dh, dw) of h -> h + mlp(rms_norm(h, w)) given dn = the cotangent at rms_norm's
    output: the residual and the RMSNorm vjp accumulated by autodiff as in the one-shot
    vjp (dy + vjp_norm(dn) computed by hand differs in last bits; this doesn't, see tests)."""
    _, (dh, dw) = mx.vjp(lambda h, w: h + _inject(mx.fast.rms_norm(h, w, eps), dn), [h, w], [dy])
    return dh, dw


def _call_factory(make_optimizer, name):
    """make_optimizer() or make_optimizer(name), whichever it takes."""
    import inspect
    try:
        nparams = len([q for q in inspect.signature(make_optimizer).parameters.values()
                       if q.default is q.empty and q.kind in (q.POSITIONAL_ONLY, q.POSITIONAL_OR_KEYWORD)])
    except (TypeError, ValueError):
        nparams = 0
    return make_optimizer(name) if nparams >= 1 else make_optimizer()


def muon_factory(lr, state_format="int8_linear", adam=None, compile=True, fused=None, inplace=True, pipeline=1):
    """(group name) -> optimizer: Muon8bit (arena/muon8.py) for the decoder layers and the
    final norm; `adam()` (default Adam8bit) for the embedding and an untied lm_head.
    fused: Muon8bit's fused 8-bit momentum kernel (None = auto: on the GPU).
    inplace: LayerwiseTrainer updates each Muon group one matrix at a time
    (Muon8bit.update_inplace; same result, less memory); False = Optimizer.update.
    pipeline: Muon8bit.pipeline (update_inplace: pieces in flight; 0 = least memory)."""
    from arena.muon8 import Muon8bit
    adam = adam or (lambda: Adam8bit(lr, compile=compile))

    def make(name):
        if name in ("model.embed_tokens", "lm_head"):
            return adam()
        return Muon8bit(lr, state_format=state_format, compile=compile, fused=fused, inplace=inplace,
                        pipeline=pipeline)
    return make


class LayerwiseTrainer:
    """Full-parameter training step for an mlx-lm Qwen3-style Model (model.model has
    embed_tokens, layers, norm; lm_head if untied) without ever holding all gradients.

    make_optimizer: () -> optimizer, or (group name) -> optimizer; one instance per parameter
        group ("model.embed_tokens", "model.layers.<i>", "model.norm", "lm_head"), each
        updated as soon as its gradient is complete. All instances step together, so step
        counts / schedules agree. The one-argument form lets groups differ (muon_factory:
        Muon for the layers, 8-bit Adam for the embedding and head).
    loss_fn: f(h [N, D], W [V, D], targets [N]) -> mean loss. Default ce_loss (plain MLX);
        metal_cce_loss() for our kernel on the GPU.
    clip_norm: None (default) or a per-group max L2 norm. NOT global-norm clipping: each
        group (one layer, the embedding, the final norm) is rescaled on its own norm, so
        the relative scale between layers changes when some groups clip and others don't.
        Global clipping needs every gradient before any update, which this design avoids.
        The exact global norm (before clipping) is still reported by step().
    compile: mx.compile the per-layer forward and recompute+vjp (one function, traced
        once per (B, T, dtype) and reused by every layer).
    compile_head: also compile the head vjp (off by default: loss_fns that sync inside,
        e.g. arena.fused, cannot be compiled).
    save_dtype: dtype of the saved layer inputs (default: as computed, i.e. the model
        dtype, which makes the recompute exact).
    layer_vjp: "whole" (default): each layer's backward is one recompute+vjp. "split": the
        attention half and the MLP half are differentiated one after the other (the
        attention forward runs twice): same derivative, less memory at long T.
    mlp_chunk: (layer_vjp="split" only) do the MLP half's per-token backward this many
        tokens at a time (see _mlp_backward_chunked); weight gradients still reduce over
        all tokens in one matmul each. Results equal the unchunked vjp when the chunk's
        row count takes the same matmul path (tests: 4 and 8 on the CPU, 2048 on the GPU
        at 1.7B shapes); odd row counts (1, 5) changed last bits on the CPU.
    save_every: keep every k-th layer input from the forward (default 1: all); the others
        are recomputed segment by segment in the backward with the same compiled forward
        ((k-1)/k extra layer forwards per step, 1/k of the saved-input memory).
    split_embed: (tied embeddings, no clip_norm, our optimizers) right after the head
        backward, update every embedding row that no input token looks up, using the head
        gradient; hold only the token rows of it and update those at the end with their
        full gradient (_ChunkedAdam.begin/finish_rows_update). Same update for every
        element; dW (V x D) is no longer held through the layer loop. step() only.
    head_grad_rows: (with split_embed, and a loss_fn that has dw_rows, e.g. cce_dev) never
        build the full head gradient: the head vjp gives loss, dh and the final norm's
        gradient with W held constant, and dW is computed chunk by chunk (the embedding
        optimizer's chunks) inside begin_rows_update, right before each chunk's update.
        Same dW values (rows bitwise, tests), same updates; the [V, D] dW (0.58 GiB at
        1.7B and 3B) is never allocated.

    Memory notes (measured, 1.7B, see results/train/big-ft.jsonl): our optimizers write
    the embedding update into the weight's own buffer (update_inplace), and big gradient
    norms are summed in chunks, so the embedding update needs no extra table copies.

    Model parameters must all be trainable (full fine-tune)."""

    def __init__(self, model, make_optimizer=None, loss_fn=ce_loss, clip_norm=None, compile=True,
                 compile_head=False, save_dtype=None, split_embed=True, layer_vjp="whole", save_every=1,
                 mlp_chunk=None, head_grad_rows=True):
        self.model, self.inner = model, model.model
        self.tied = bool(model.args.tie_word_embeddings)
        self.loss_fn, self.clip_norm, self.save_dtype = loss_fn, clip_norm, save_dtype
        self.split_embed, self.head_grad_rows = split_embed, head_grad_rows
        if layer_vjp not in ("whole", "split"):
            raise ValueError(f"layer_vjp must be 'whole' or 'split' (got {layer_vjp!r})")
        if save_every < 1:
            raise ValueError("save_every must be >= 1")
        self.layer_vjp, self.save_every = layer_vjp, int(save_every)
        if mlp_chunk is not None and layer_vjp != "split":
            raise ValueError("mlp_chunk needs layer_vjp='split'")
        self.mlp_chunk = mlp_chunk
        n_all = len(tree_flatten(model.parameters()))
        if len(tree_flatten(model.trainable_parameters())) != n_all:
            raise ValueError("LayerwiseTrainer needs every parameter trainable (full fine-tune)")
        self.groups = {"model.embed_tokens": self.inner.embed_tokens}
        for i, layer in enumerate(self.inner.layers):
            self.groups[f"model.layers.{i}"] = layer
        self.groups["model.norm"] = self.inner.norm
        if not self.tied:
            self.groups["lm_head"] = model.lm_head
        self.opts = {k: _call_factory(make_optimizer, k) for k in self.groups} if make_optimizer else None
        self._tmpl = self.inner.layers[0]
        self._keys = [k for k, _ in tree_flatten(self._tmpl.parameters())]
        self._norm_keys = [k for k, _ in tree_flatten(self.inner.norm.parameters())]
        fwd, vjp, head = self._layer_fwd, self._layer_vjp, self._head_vjp
        self._fwd = mx.compile(fwd) if compile else fwd
        self._vjp = mx.compile(vjp) if compile else vjp
        # layer_vjp="split": the attention half (input_layernorm, self_attn) and the MLP
        # half (post_attention_layernorm, mlp) of a Qwen3 block, differentiated one at a time
        self._ia = [i for i, k in enumerate(self._keys) if k.startswith(("self_attn.", "input_layernorm."))]
        self._im = [i for i in range(len(self._keys)) if i not in self._ia]
        self._keys_a = [self._keys[i] for i in self._ia]
        self._keys_m = [self._keys[i] for i in self._im]
        avjp = lambda p, x, dy: self._half_vjp(self._attn_half, p, x, dy)  # noqa: E731
        mvjp = lambda p, x, dy: self._half_vjp(self._mlp_half, p, x, dy)  # noqa: E731
        self._afwd = mx.compile(self._attn_half) if compile else self._attn_half
        self._avjp = mx.compile(avjp) if compile else avjp
        self._mvjp = mx.compile(mvjp) if compile else mvjp
        if mlp_chunk is not None:
            want = {"mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
                    "post_attention_layernorm.weight"}
            if set(self._keys_m) != want:
                raise ValueError(f"mlp_chunk expects a Qwen3 MLP half with {sorted(want)}")
            c = mx.compile if compile else (lambda f: f)
            self._mlp_rows, self._mlp_wgrad, self._mlp_norm_bwd = (
                c(_mlp_rows_fn), c(_mlp_wgrad_fn), c(_mlp_norm_bwd_fn))
        self._head = mx.compile(head) if compile_head else head
        self.sq_chunk = 1 << 24  # see _sumsq
        self.mem_trace = None  # set to a list to record per-phase MLX memory (see _mark)
        self.trace_layers = False  # with mem_trace: also mark every layer (forward, backward, update)

    def _mark(self, phase):
        """If mem_trace is a list: append (phase, active bytes now, peak bytes since the
        previous mark, perf_counter seconds) and reset the peak. Measured with
        mx.get_active_memory / mx.get_peak_memory right after the phase's mx.eval (and an
        mx.synchronize, which the untraced step does not do)."""
        if self.mem_trace is not None:
            mx.synchronize()  # let deferred frees (command-buffer completion handlers) land
            act, pk = mx.get_active_memory(), mx.get_peak_memory()
            self.mem_trace.append((phase, act, pk, time.perf_counter()))
            live_trace(phase, act, pk)
            mx.reset_peak_memory()

    # --- pure functions of their array inputs (template module updated + restored) ---
    def _with_params(self, module, keys, arrs, fn):
        orig = module.parameters()
        module.update(tree_unflatten(list(zip(keys, arrs))))
        try:
            return fn()
        finally:
            module.update(orig)

    def _call_layer(self, params, x):
        from mlx_lm.models.base import create_attention_mask

        mask = create_attention_mask(x, None)
        return self._with_params(self._tmpl, self._keys, params, lambda: self._tmpl(x, mask))

    def _layer_fwd(self, params, x):
        return self._call_layer(params, x)

    def _layer_vjp(self, params, x, dy):
        n = len(params)
        _, vjps = mx.vjp(lambda *a: self._call_layer(list(a[:n]), a[n]), list(params) + [x], [dy])
        return vjps[n], vjps[:n]

    def _attn_half(self, pa, x):
        """h = x + self_attn(input_layernorm(x)): the first half of TransformerBlock.__call__."""
        from mlx_lm.models.base import create_attention_mask

        t, mask = self._tmpl, create_attention_mask(x, None)
        return self._with_params(t, self._keys_a, pa, lambda: x + t.self_attn(t.input_layernorm(x), mask))

    def _mlp_half(self, pm, h):
        """out = h + mlp(post_attention_layernorm(h)): the second half."""
        t = self._tmpl
        return self._with_params(t, self._keys_m, pm, lambda: h + t.mlp(t.post_attention_layernorm(h)))

    @staticmethod
    def _half_vjp(fn, params, x, dy):
        n = len(params)
        _, vjps = mx.vjp(lambda *a: fn(list(a[:n]), a[n]), list(params) + [x], [dy])
        return vjps[n], vjps[:n]

    def _layer_backward(self, params, x, dy):
        """(dx, grads in self._keys order) of one layer at input x, cotangent dy; evaluated.
        whole: one recompute+vjp. split: recompute the attention half's output h, then the
        MLP half's vjp at h (its temporaries freed), then the attention half's vjp: the
        same derivative, the attention forward done twice, peak = the larger half."""
        if self.layer_vjp == "whole":
            dx, grads = self._vjp(params, x, dy)
            mx.eval(dx, grads)
            return dx, list(grads)
        pa, pm = [params[i] for i in self._ia], [params[i] for i in self._im]
        h = self._afwd(pa, x)
        mx.eval(h)
        if self.mlp_chunk is None:
            dh, gm = self._mvjp(pm, h, dy)
        else:
            dh, gm = self._mlp_backward_chunked(pm, h, dy)
        mx.eval(dh, gm)
        del h
        dx, ga = self._avjp(pa, x, dh)
        mx.eval(dx, ga)
        grads = [None] * len(params)
        for i, g in zip(self._ia, ga):
            grads[i] = g
        for i, g in zip(self._im, gm):
            grads[i] = g
        return dx, grads

    def _mlp_backward_chunked(self, pm, h, dy):
        """The MLP half's vjp (same values as self._mvjp, see tests) with the per-token
        work done mlp_chunk tokens at a time: g, u, swiglu, its vjp and dn = dL/d(norm
        output) per chunk, written into full-length buffers (in place); the weight
        gradients (reductions over tokens) and the RMSNorm vjp then run once on the full
        buffers, exactly as autodiff runs them, so no sum is reordered. Holds 3 [T, F]
        buffers instead of the ~9 [T, F] temporaries of the one-shot vjp."""
        p = dict(zip(self._keys_m, pm))
        Wg, Wu, Wd = p["mlp.gate_proj.weight"], p["mlp.up_proj.weight"], p["mlp.down_proj.weight"]
        w2, eps = p["post_attention_layernorm.weight"], self._tmpl.post_attention_layernorm.eps
        n = mx.fast.rms_norm(h, w2, eps)
        mx.eval(n)
        T, F = h.shape[-2], Wg.shape[0]
        lead = h.shape[:-2]
        bufs = [mx.zeros(lead + (T, F), h.dtype) for _ in range(3)] + [mx.zeros(h.shape, h.dtype)]
        mx.eval(bufs)
        C = int(self.mlp_chunk)
        for s0 in range(0, T, C):
            outs = self._mlp_rows(n[..., s0:s0 + C, :], dy[..., s0:s0 + C, :], Wg, Wu, Wd)
            mx.eval(outs)
            mx.synchronize()  # so the buffers' slice updates happen in place (see _ChunkedAdam)
            for b, o in zip(bufs, outs):
                b[..., s0:s0 + C, :] = o
            mx.eval(bufs)
            del outs
        a, dg, du, dn = bufs
        del bufs
        dWg, dWu, dWd = self._mlp_wgrad(a, n, dg, du, dy, Wg, Wu, Wd)
        mx.eval(dWg, dWu, dWd)
        del a, dg, du, n
        dh, dw2 = self._mlp_norm_bwd(h, w2, dy, dn, eps)
        g = {"mlp.gate_proj.weight": dWg, "mlp.up_proj.weight": dWu, "mlp.down_proj.weight": dWd,
             "post_attention_layernorm.weight": dw2}
        return dh, [g[k] for k in self._keys_m]

    def _head_vjp(self, h, norm_params, W, targets):
        norm, k = self.inner.norm, len(norm_params)

        def f(h, *rest):
            def run():
                hn = norm(h)
                return self.loss_fn(hn.reshape(-1, hn.shape[-1]), rest[k], targets.reshape(-1))

            return self._with_params(norm, self._norm_keys, list(rest[:k]), run).astype(mx.float32)

        (loss,), vjps = mx.vjp(f, [h] + list(norm_params) + [W], [mx.array(1.0, mx.float32)])
        return loss, vjps[0], vjps[1:1 + k], vjps[1 + k]

    def _head_vjp_rows(self, h, norm_params, W, targets):
        """_head_vjp with W held constant (no dW): -> (loss, dh, dnorm, hn [N, D], lse [N]),
        for dW by rows later (loss_fn.dw_rows(hn, W[r0:r1], targets, lse, r0)). Same loss,
        dh and dnorm as _head_vjp (the loss's vjp computes dh the same way either way)."""
        norm, k = self.inner.norm, len(norm_params)
        cf = self.loss_fn.custom_function
        t = targets.reshape(-1)

        def f(h, *rest):
            def run():
                hn = norm(h)
                outs = cf(hn.reshape(-1, hn.shape[-1]), W, t)
                return [outs[0].astype(mx.float32), outs[1]]

            return self._with_params(norm, self._norm_keys, list(rest), run)

        N = t.size
        (loss, lse), vjps = mx.vjp(f, [h] + list(norm_params),
                                   [mx.array(1.0, mx.float32), mx.zeros((N,), mx.float32)])
        hn = self._with_params(norm, self._norm_keys, list(norm_params), lambda: norm(h))
        return loss, vjps[0], vjps[1:1 + k], hn.reshape(N, -1), lse

    def _head_rows_ok(self, split_opt):
        """Can the head gradient be computed by rows for this step (head_grad_rows)?"""
        if not (self.head_grad_rows and split_opt is not None and hasattr(self.loss_fn, "dw_rows")
                and hasattr(self.loss_fn, "custom_function")):
            return False
        V, D = self.inner.embed_tokens.weight.shape
        return all((a // D) % 64 == 0 for a, _ in split_opt._spans(V * D))

    def _sumsq(self, g):
        """sum(g^2) in fp32. A tensor over sq_chunk elements (the embedding) is summed in
        evaluated chunks: one fp32 copy of the 311M-element 1.7B embedding gradient is
        1.16 GiB (measured: it was the largest temporary of the embedding update). The
        chunked sum is the same sum in a different order (fp32 rounding may differ in the
        last bits), so it is used only for the reported norm: with clip_norm set, the
        clip scale comes from the unchunked expression as before, so updates are
        identical either way."""
        n = g.size
        if self.clip_norm is not None or not self.sq_chunk or n <= self.sq_chunk:
            return mx.square(g.astype(mx.float32)).sum()
        gf, acc = g.reshape(-1), mx.array(0.0, mx.float32)
        for a in range(0, n, self.sq_chunk):
            acc = acc + mx.square(gf[a:a + self.sq_chunk].astype(mx.float32)).sum()
            mx.eval(acc)
        return acc

    def _per_param(self, name):
        """Does group `name`'s optimizer update one parameter at a time (Muon8bit.update_inplace)?"""
        opt = (self.opts or {}).get(name)
        return getattr(opt, "inplace", False) and hasattr(opt, "update_inplace") and \
            not isinstance(opt, _ChunkedAdam)

    @staticmethod
    def _flat(module):
        return [v for _, v in tree_flatten(module.parameters())]

    # --- the step ---
    def _split_embed_opt(self):
        """The embedding's optimizer if the tied embedding can take the split row update
        (begin/finish_rows_update), else None."""
        if not (self.split_embed and self.tied and self.clip_norm is None and self.opts):
            return None
        opt = self.opts["model.embed_tokens"]
        ok = hasattr(opt, "begin_rows_update") and opt.rows_ok(self.inner.embed_tokens.weight.shape)
        return opt if ok else None

    def _sumsq_rows_except(self, W, rows):
        """sum(W^2) in fp32 over the rows of W [V, D] not in `rows` (numpy ints), in
        evaluated row chunks (no full fp32 copy)."""
        V, D = W.shape
        keep = np.ones((V, 1), np.float32)
        keep[rows] = 0
        keep = mx.array(keep)
        R = max(1, (self.sq_chunk or V * D) // D)
        acc = mx.array(0.0, mx.float32)
        for r in range(0, V, R):
            acc = acc + (mx.square(W[r:r + R].astype(mx.float32)) * keep[r:r + R]).sum()
            mx.eval(acc)
        return acc

    def _run(self, inputs, targets, apply, split_opt=None):
        """Forward + layer-wise backward; apply(name, module, grads_tree) -> arrays to eval.
        split_opt: the tied embedding's optimizer for the split row update (step() only).
        Returns (loss, global grad-norm^2, both fp32 scalars)."""
        inner, D = self.inner, self.inner.args.hidden_size
        self._mark("start")
        h = inner.embed_tokens(inputs)
        mx.eval(h)
        saved, k = [], self.save_every
        for i, layer in enumerate(inner.layers):  # save every k-th layer input
            saved.append(None if i % k else h if self.save_dtype is None else h.astype(self.save_dtype))
            h = self._fwd(self._flat(layer), h)
            mx.eval(h)
            if self.trace_layers:
                self._mark(f"fwd L{i}")
        self._mark("forward")

        head_W = inner.embed_tokens.weight if self.tied else self.model.lm_head.weight
        rows_mode = self._head_rows_ok(split_opt)
        if rows_mode:
            loss, dh, dnorm, hn, lse = self._head_vjp_rows(h, self._flat(inner.norm), head_W, targets)
            dW = None
        else:
            loss, dh, dnorm, dW = self._head(h, self._flat(inner.norm), head_W, targets)
        del h
        sq = mx.array(0.0, mx.float32)

        def finish(name, keys_or_tree, grads=None):
            nonlocal sq
            tree = keys_or_tree if grads is None else tree_unflatten(list(zip(keys_or_tree, grads)))
            if grads is not None:
                grads.clear()  # `tree` holds them now: an in-place update can free each after use
            leaves = [g for _, g in tree_flatten(tree)]
            gsq = sum((self._sumsq(g) for g in leaves), mx.array(0.0))
            del leaves
            sq = sq + gsq
            if self.clip_norm is not None:
                scale = mx.minimum(1.0, self.clip_norm / (mx.sqrt(gsq) + 1e-6))
                tree = tree_unflatten([(k, (g * scale).astype(g.dtype)) for k, g in tree_flatten(tree)])
            elif self._per_param(name):
                mx.eval(sq)  # so the norm's graph no longer holds the gradients
                tracing = self.trace_layers and self.mem_trace is not None
                if tracing:
                    self._mark(f"sq {name}")
                # (the hook drains the update pipeline per matrix: set only while tracing)
                self.opts[name].trace_hook = (lambda k: self._mark(f"upd {name} {k}")) if tracing else None
            return apply(name, self.groups[name], tree)

        # one eval for the whole head backward (so its intermediates are freed together);
        # tied: dW is then held until the embedding-lookup gradient is known
        mx.eval(loss, dh, dnorm, dW, finish("model.norm", self._norm_keys, dnorm), sq,
                *((hn, lse) if rows_mode else ()))
        del head_W, dnorm  # nothing here may keep the old weights alive (update_inplace)
        self._mark("head")
        if rows_mode:
            # dW chunk by chunk inside the embedding update (never the full [V, D])
            ids_np = np.array(inputs.reshape(-1)).astype(np.int64)
            rows = np.unique(ids_np)
            V, D = inner.embed_tokens.weight.shape
            keep = np.ones((V, 1), np.float32)
            keep[rows] = 0
            keep = mx.array(keep)
            Rs = max(1, (self.sq_chunk or V * D) // D)
            t_flat = targets.reshape(-1)
            acc, picked = mx.array(0.0, mx.float32), []

            def g_rows(r0, R, W_rows):
                nonlocal acc
                g = self.loss_fn.dw_rows(hn, W_rows, t_flat, lse, r0)
                mx.eval(g)
                # sum of squares over the rows the lookup can't touch, in the same row
                # chunks and order as _sumsq_rows_except when the optimizer's chunk is a
                # multiple of them (1.7B, 3B: both 8192 rows); else the reported norm may
                # differ in its last bits (the updates don't depend on it)
                for r in range(r0, r0 + R, Rs):
                    e = min(r + Rs, r0 + R)
                    acc = acc + (mx.square(g[r - r0:e - r0].astype(mx.float32)) * keep[r:e]).sum()
                sel = rows[(rows >= r0) & (rows < r0 + R)] - r0
                if sel.size:
                    picked.append(g[mx.array(sel)])
                mx.eval(acc, picked)
                return g

            split_opt.begin_rows_update(inner.embed_tokens, g_rows, rows)
            sq = sq + acc
            dW_rows = picked[0] if len(picked) == 1 else mx.concatenate(picked, axis=0)
            mx.eval(dW_rows, sq)
            del picked, hn, lse, keep
            self._mark("embed_rows")
        elif not self.tied:
            mx.eval(finish("lm_head", {"weight": dW}), sq)
            dW = None
        elif split_opt is not None:
            # update every embedding row the lookup gradient cannot touch now, keep dW only
            # for the step's token rows (dW would otherwise be held through the layer loop)
            ids_np = np.array(inputs.reshape(-1)).astype(np.int64)
            rows = np.unique(ids_np)
            sq = sq + self._sumsq_rows_except(dW, rows)
            dW_rows = dW[mx.array(rows)]
            mx.eval(dW_rows, sq)
            split_opt.begin_rows_update(inner.embed_tokens, dW, rows)
            del dW
            dW = None
            self._mark("embed_rows")

        rec = {}  # save_every > 1: the current segment's recomputed layer inputs
        for i in reversed(range(len(inner.layers))):
            name = f"model.layers.{i}"
            if saved[i] is None and i not in rec:
                # recompute this segment's inputs from its saved first input with the
                # same compiled forward (layers below i are not updated yet)
                j = i - i % k
                x = saved[j]
                for l in range(j, i):
                    x = self._fwd(self._flat(inner.layers[l]), x)
                    mx.eval(x)
                    rec[l + 1] = x
                del x
            x = rec.pop(i) if saved[i] is None else saved[i]
            saved[i] = None
            # the backward is evaluated first, then the update: the recompute's
            # temporaries are freed before the update's are made
            dx, grads = self._layer_backward(self._flat(inner.layers[i]), x, dh)
            del x
            if self.trace_layers:
                self._mark(f"bwd L{i}")
            out = finish(name, self._keys, grads)
            del grads
            mx.eval(dx, out, sq)
            dh = dx
            if self.trace_layers:
                self._mark(f"upd L{i}")
        self._mark("layers")

        ids = inputs.reshape(-1)
        dh = dh.reshape(-1, D)
        if split_opt is not None:
            inv = mx.array(np.searchsorted(rows, ids_np))
            g_rows = dW_rows.at[inv].add(dh.astype(dW_rows.dtype))
            del dW_rows, dh
            sq = sq + self._sumsq(g_rows)
            mx.eval(g_rows, sq)
            split_opt.finish_rows_update(inner.embed_tokens, g_rows)
            mx.eval(inner.embed_tokens.parameters(), split_opt.state, sq)
            self._mark("embed")
            return loss, sq
        E = inner.embed_tokens.weight
        shape, dtype = E.shape, E.dtype
        del E
        # tied: the scatter-add writes into dW's buffer (nothing else holds dW)
        base = dW if self.tied else mx.zeros(shape, dtype)
        gE = base.at[ids].add(dh.astype(base.dtype))
        del dW, base, dh
        mx.eval(finish("model.embed_tokens", {"weight": gE}), sq)
        self._mark("embed")
        return loss, sq

    def step(self, inputs, targets):
        """One training step on token ids inputs [B, T] / targets [B, T]. Returns
        dict(loss, grad_norm) as Python floats (grad_norm: exact global L2 norm of the
        gradient, before any per-group clipping)."""
        if self.opts is None:
            raise ValueError("no optimizer: pass make_optimizer")

        def apply(name, module, grads):
            opt = self.opts[name]
            if hasattr(opt, "update_inplace") and getattr(opt, "inplace", True):  # ours: frees / overwrites the old weights
                opt.update_inplace(module, grads)
            else:
                opt.update(module, grads)
            return [module.parameters(), opt.state]

        loss, sq = self._run(inputs, targets, apply, self._split_embed_opt())
        return dict(loss=loss.item(), grad_norm=math.sqrt(sq.item()))

    def value_and_grad(self, inputs, targets):
        """Same forward/backward, no update; returns (loss, grads) with grads in
        model.parameters() layout (after per-group clipping if clip_norm is set).
        Holds every gradient: for tests, not for big models."""
        out = []

        def apply(name, module, grads):
            out.extend((f"{name}.{k}", g) for k, g in tree_flatten(grads))
            return [g for _, g in tree_flatten(grads)]

        loss, _ = self._run(inputs, targets, apply)
        return loss, tree_unflatten(out)

    def state_nbytes(self):
        return sum(o.state_nbytes() if hasattr(o, "state_nbytes") else
                   sum(v.nbytes for k, v in tree_flatten(o.state) if k not in ("step", "learning_rate"))
                   for o in (self.opts or {}).values())


# ---------------------------------------------------------------------------
# Memory by arithmetic (NOT measured)
# ---------------------------------------------------------------------------

def param_counts(cfg):
    D, F, L, V = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"], cfg["vocab_size"]
    hd, H, KV = cfg["head_dim"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    attn = D * H * hd * 2 + D * KV * hd * 2
    big = [D * H * hd, D * KV * hd, D * KV * hd, H * hd * D, D * F, D * F, F * D]
    small = [D, D, hd, hd]  # two RMSNorms + q_norm, k_norm
    layer = sum(big) + sum(small)
    assert sum(big) == attn + 3 * D * F
    embed = V * D
    total = embed + L * layer + D + (0 if cfg["tie_word_embeddings"] else V * D)
    return dict(total=total, embed=embed, layer=layer, layer_big=big, layer_small=small, L=L, D=D, V=V, F=F)


def muon_state_arithmetic(cfg, bits=8, block=None, adam_block=64):
    """Optimizer-state bytes of muon_factory by arithmetic from the shapes (not measured):
    Muon8bit momentum for the layer matrices (bits=8: 1 B/param + fp32 scale per 64-block;
    bits=4: 0.5 B/param + fp32 scale per 128-block), fp32 AdamW m and v (8 B/param) for the
    norm vectors, Adam8bit for the embedding (and an untied lm_head)."""
    from arena.muon8 import DEFAULT_BLOCK
    block = block or DEFAULT_BLOCK[bits]
    c = param_counts(cfg)
    L, D, V = c["L"], c["D"], c["V"]
    mats = c["layer_big"] * L
    nbm = [-(-n // block) for n in mats]
    matrix = sum(nb * block * bits // 8 + 4 * nb for nb in nbm)
    vectors = 8 * (sum(c["layer_small"]) * L + D)
    heads = [c["embed"]] + ([] if cfg["tie_word_embeddings"] else [V * D])
    embed = sum(2 * (-(-n // adam_block) * adam_block + 4 * -(-n // adam_block)) for n in heads)
    return dict(matrix=matrix, vectors=vectors, embed=embed, total=matrix + vectors + embed)


def memory_arithmetic(cfg, B=1, T=1024, param_bytes=2, block=64, min_8bit_size=4096):
    """Bytes per piece from the shapes alone. These are arithmetic, not measurements:
    they ignore MLX's allocator cache, compiled-kernel memory, fragmentation, attention
    and MLP temporaries inside one layer's recompute, and the runtime itself."""
    c = param_counts(cfg)
    N, L, D, V = c["total"], c["L"], c["D"], c["V"]
    tensors = [c["embed"]] + c["layer_big"] * L + c["layer_small"] * L + [D] + \
        ([] if cfg["tie_word_embeddings"] else [V * D])
    q = [n for n in tensors if n >= min_8bit_size]
    s = [n for n in tensors if n < min_8bit_size]
    nb = sum(-(-n // block) for n in q)
    adam8 = 2 * (sum(-(-n // block) * block for n in q) + 4 * nb) + 8 * sum(s)
    return dict(
        params=N,
        weights=N * param_bytes,
        adam_states_fp32=8 * N,
        adam_states_bf16=4 * N,
        adam_states_8bit=adam8,
        muon_states_8bit=muon_state_arithmetic(cfg, 8)["total"],
        muon_states_4bit=muon_state_arithmetic(cfg, 4)["total"],
        grads_all_at_once=N * param_bytes,  # what nn.value_and_grad + optimizer.update holds
        grads_one_layer=c["layer"] * param_bytes,
        tied_head_grad_held=(V * D * param_bytes) if cfg["tie_word_embeddings"] else 0,
        saved_layer_inputs=L * B * T * D * param_bytes,
        logits_one_copy=B * T * V * param_bytes,  # plain CE builds >= this (and its grad); CCE: none
        # the embedding update (chunk 2^24): the Python path's fp32 chunk-sized temporaries
        # are this big each (the fused kernel has none); the new weight is written in place
        # (update_inplace); tied + split_embed: dW is held only for the step's token rows
        fp32_chunk_temp_each=(1 << 24) * 4,
        embed_copy=V * D * param_bytes,
    )


# ---------------------------------------------------------------------------
# CLI: measure a real step (mirrors arena/train_step.py's JSON line)
# ---------------------------------------------------------------------------

def _trace_rows(rec):
    return [dict(phase=ph, active_bytes=act, phase_peak_bytes=pk, seconds=t - rec[i - 1][3] if i else 0.0)
            for i, (ph, act, pk, t) in enumerate(rec)]


def run_one(a):
    if a.mem_trace:
        _LIVE["on"], _LIVE["t0"] = True, time.time()
        live_trace("launch")
    if a.cpu:
        mx.set_default_device(mx.cpu)
    else:
        from mlx_lm.utils import maybe_set_recommended_wired_limit

        maybe_set_recommended_wired_limit()
    if a.cache_limit_mb is not None:
        mx.set_cache_limit(int(a.cache_limit_mb * 2**20))
    if a.attn == "ours":
        from arena.train_step import use_our_attention

        use_our_attention(a.attn_config, a.attn_module)
    cfg = configs()[a.config]
    model = build_model(cfg, getattr(mx, a.dtype))
    live_trace("model built")
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    loss_fn = {"ce": ce_loss, "cce": lambda: metal_cce_loss("arena.cce"),
               "cce_dev": lambda: metal_cce_loss("arena.cce_dev")}[a.loss]
    loss_fn = loss_fn if a.loss == "ce" else loss_fn()
    make_opt = {
        "adam8": lambda: Adam8bit(a.lr, stochastic=a.stochastic, compile=a.compile,
                                  fused={"auto": None, "on": True, "off": False}[a.fused]),
        "adam_bf16": lambda: AdamTyped(a.lr, state_dtype=mx.bfloat16, compile=a.compile),
        "adam_fp32": lambda: AdamTyped(a.lr, state_dtype=mx.float32, compile=a.compile),
        "muon8": muon_factory(a.lr, "int8_linear", compile=a.compile, inplace=a.muon_inplace == "on",
                              pipeline=a.muon_pipeline, fused={"auto": None, "on": True, "off": False}[a.muon_fused]),
        "muon4": muon_factory(a.lr, "int4_linear", compile=a.compile, inplace=a.muon_inplace == "on",
                              pipeline=a.muon_pipeline, fused={"auto": None, "on": True, "off": False}[a.muon_fused]),
        "muon_fp32": muon_factory(a.lr, "fp32", compile=a.compile, inplace=a.muon_inplace == "on",
                                  pipeline=a.muon_pipeline),
    }[a.opt]
    trainer = LayerwiseTrainer(model, make_opt, loss_fn=loss_fn, clip_norm=a.clip_norm, compile=a.compile,
                               split_embed=a.split_embed, layer_vjp=a.layer_vjp, save_every=a.save_every,
                               mlp_chunk=a.mlp_chunk, head_grad_rows=a.head_grad_rows)
    B, T = a.batch, a.seq
    batch = mx.random.randint(0, cfg["vocab_size"], (B, T + 1))
    mx.eval(batch)
    inputs, targets = batch[:, :-1], batch[:, 1:]

    from arena.harness import phys_footprint, swapped_out_bytes

    live_trace("trainer + batch ready")
    trainer.trace_layers = a.trace_layers
    warm_trace = None
    t0 = time.perf_counter()
    for w in range(a.warmup):
        if a.mem_trace and w == 0:  # the first step (compiles, optimizer-state init) is traced too
            trainer.mem_trace = []
        first = trainer.step(inputs, targets)
        if trainer.mem_trace is not None:
            warm_trace, trainer.mem_trace = _trace_rows(trainer.mem_trace), None
            live_trace("first step done")
    warm_s = time.perf_counter() - t0
    mx.clear_cache()
    static = mx.get_active_memory()
    mx.reset_peak_memory()
    sw0 = swapped_out_bytes()
    times, last = [], None
    for _ in range(a.steps):
        t = time.perf_counter()
        last = trainer.step(inputs, targets)
        times.append(time.perf_counter() - t)
    sw1 = swapped_out_bytes()
    swapped = (sw1 - sw0) if sw0 is not None and sw1 is not None else None
    med = statistics.median(times) if times else None
    peak = mx.get_peak_memory()
    footprint = (phys_footprint() or (None, None))[1]
    trace = None
    if a.mem_trace:  # one extra, untimed step with per-phase marks (they reset the peak)
        live_trace(f"timed steps done ({statistics.median(times):.2f} s median)" if times else "no timed steps")
        trainer.mem_trace = []
        trainer.step(inputs, targets)
        rec, trainer.mem_trace = trainer.mem_trace, None
        trace = _trace_rows(rec)
    return dict(
        config=a.config, opt=a.opt, loss_impl=a.loss, attn=a.attn, seq=T, batch=B, dtype=a.dtype,
        compile=a.compile, stochastic=a.stochastic, clip_norm=a.clip_norm, params=n_params,
        fused=a.fused, muon_fused=a.muon_fused, muon_inplace=a.muon_inplace, muon_pipeline=a.muon_pipeline, head_grad_rows=a.head_grad_rows, split_embed=a.split_embed, layer_vjp=a.layer_vjp, save_every=a.save_every,
        mlp_chunk=a.mlp_chunk,
        step_s_median=med, step_s_all=times, tokens_per_s=(B * T / med) if med else None,
        peak_bytes=peak, static_bytes=static, warmup_s=warm_s,
        opt_state_bytes=trainer.state_nbytes(),
        loss_first=first["loss"] if a.warmup else None, loss_last=last and last["loss"],
        grad_norm_last=last and last["grad_norm"], swapped_out_bytes=swapped,
        footprint_peak_bytes=footprint,
        arithmetic=memory_arithmetic(cfg, B, T, param_bytes=mx.zeros((), getattr(mx, a.dtype)).itemsize),
        mem_trace=trace, mem_trace_first_step=warm_trace,
        status="ok",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="1.7b", choices=["tiny", "0.6b", "1.7b", "3b"])
    p.add_argument("--opt", default="adam8", choices=["adam8", "adam_bf16", "adam_fp32", "muon8", "muon4", "muon_fp32"])
    p.add_argument("--loss", default="ce", choices=["ce", "cce", "cce_dev"])
    p.add_argument("--attn", default="mlx", choices=["mlx", "ours"])
    p.add_argument("--attn-module", default="attention")
    p.add_argument("--attn-config", default="")
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--clip-norm", type=float, default=None)
    p.add_argument("--stochastic", action="store_true", help="stochastic rounding of 8-bit states")
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--no-split-embed", dest="split_embed", action="store_false",
                   help="update the tied embedding in one pass at the end (holds dW through the layers)")
    p.add_argument("--no-head-grad-rows", dest="head_grad_rows", action="store_false",
                   help="build the full tied head gradient dW (default: chunk by chunk inside the "
                        "embedding update, with --loss cce_dev)")
    p.add_argument("--fused", default="auto", choices=["auto", "on", "off"],
                   help="8-bit Adam via the fused Metal kernel (auto: on the GPU)")
    p.add_argument("--muon-fused", default="auto", choices=["auto", "on", "off"],
                   help="--opt muon8/muon4: 8-/4-bit momentum via the fused Metal kernel (auto: on the GPU)")
    p.add_argument("--muon-inplace", default="on", choices=["on", "off"],
                   help="--opt muon*: update a layer one matrix at a time (on, less memory) or as one graph (off)")
    p.add_argument("--muon-pipeline", type=int, default=1,
                   help="with --muon-inplace on: update pieces in flight beyond the current one (0: least memory)")
    p.add_argument("--layer-vjp", default="whole", choices=["whole", "split"],
                   help="split: attention and MLP halves differentiated separately (less memory)")
    p.add_argument("--mlp-chunk", type=int, default=None,
                   help="with --layer-vjp split: MLP backward this many tokens at a time")
    p.add_argument("--save-every", type=int, default=1,
                   help="keep every k-th layer input, recompute the rest in the backward")
    p.add_argument("--mem-trace", action="store_true",
                   help="record per-phase MLX memory of the first (warmup) step and of one extra step after "
                        "the timed ones (adds syncs; the timed steps are not marked); each mark is also "
                        "printed to stderr at once, with a wall-clock stamp, as are model build marks")
    p.add_argument("--trace-layers", action="store_true",
                   help="with --mem-trace: also mark every layer's forward, backward and update")
    p.add_argument("--cache-limit-mb", type=float, default=None)
    p.add_argument("--cpu", action="store_true", help="run on the CPU (smoke tests)")
    p.add_argument("--arithmetic", action="store_true", help="print memory arithmetic and exit")
    a = p.parse_args()
    if a.arithmetic:
        print(json.dumps(memory_arithmetic(configs()[a.config], a.batch, a.seq), indent=1))
        return
    print(json.dumps(run_one(a)))


if __name__ == "__main__":
    main()

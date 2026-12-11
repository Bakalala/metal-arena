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
TINY = dict(  # tests / CPU smoke runs
    model_type="qwen3", hidden_size=64, num_hidden_layers=3, intermediate_size=128,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
    vocab_size=512, max_position_embeddings=512, rope_theta=1000000.0,
    tie_word_embeddings=True,
)


def configs():
    from arena.train_step import QWEN3_0_6B  # train_step imports nothing Metal at module level

    return {"tiny": TINY, "0.6b": QWEN3_0_6B, "1.7b": QWEN3_1_7B}


def build_model(config, dtype=mx.bfloat16, seed=0):
    """mlx-lm Qwen3 with `config`'s shapes, random init, cast to `dtype`.
    Evaluated one submodule at a time so the fp32 init never exists all at once."""
    from mlx_lm.models.qwen3 import Model, ModelArgs

    mx.random.seed(seed)
    model = Model(ModelArgs(**config))
    model.set_dtype(dtype)
    for layer in model.model.layers:
        mx.eval(layer.parameters())
    mx.eval(model.parameters())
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

    def __init__(self, signed, block=64, log_range=1e4):
        self.signed, self.block = signed, block
        self.K = 127 if signed else 255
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
    temporaries exist for one chunk at a time. That eval makes such an update
    impossible to trace inside an outer mx.compile; pass chunk_elems=None there.
    The per-chunk arithmetic is an mx.compile'd pure function (compile=True)."""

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

    def apply_single(self, gradient, parameter, state):
        lr = self.learning_rate.astype(mx.float32)
        b1, b2 = self.betas
        step = self.step.astype(mx.float32)
        c1 = lr / (1 - mx.power(b1, step))
        c2 = mx.rsqrt(1 - mx.power(b2, step))
        scalars = [lr, c1, c2]
        n = parameter.size
        spans = self._spans(n)
        if len(spans) == 1:
            new_p, new_s = self._core(parameter.reshape(-1), gradient.reshape(-1),
                                      self._chunk_state(state, 0), scalars, self._key(state))
            self._set_chunk_state(state, 0, new_s)
            return new_p.reshape(parameter.shape)
        pf, gf = parameter.reshape(-1), gradient.reshape(-1)
        outs = []
        for i, (a, b) in enumerate(spans):
            new_p, new_s = self._core(pf[a:b], gf[a:b], self._chunk_state(state, i), scalars,
                                      self._key(state))
            self._set_chunk_state(state, i, new_s)
            mx.eval(new_p, new_s)
            outs.append(new_p)
        return mx.concatenate(outs).reshape(parameter.shape)

    def _key(self, state):
        return None

    def _chunk_state(self, state, i):
        return {k: v[i] for k, v in state.items() if isinstance(v, list)}

    def _set_chunk_state(self, state, i, new):
        for k, v in new.items():
            state[k][i] = v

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
    by LayerwiseTrainer (one instance per parameter group)."""

    def __init__(self, learning_rate, block=64, m_range=1e4, v_range=1e4, stochastic=False,
                 min_8bit_size=4096, seed=0, **kw):
        self.m_codec = _Codec(True, block, m_range)
        self.v_codec = _Codec(False, block, v_range)
        self.block, self.stochastic, self.min_8bit_size = block, stochastic, min_8bit_size
        self._seed = seed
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

class LayerwiseTrainer:
    """Full-parameter training step for an mlx-lm Qwen3-style Model (model.model has
    embed_tokens, layers, norm; lm_head if untied) without ever holding all gradients.

    make_optimizer: () -> optimizer; one instance per parameter group ("model.embed_tokens",
        "model.layers.<i>", "model.norm", "lm_head"), each updated as soon as its gradient
        is complete. All instances step together, so step counts / schedules agree.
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

    Model parameters must all be trainable (full fine-tune)."""

    def __init__(self, model, make_optimizer=None, loss_fn=ce_loss, clip_norm=None, compile=True,
                 compile_head=False, save_dtype=None):
        self.model, self.inner = model, model.model
        self.tied = bool(model.args.tie_word_embeddings)
        self.loss_fn, self.clip_norm, self.save_dtype = loss_fn, clip_norm, save_dtype
        n_all = len(tree_flatten(model.parameters()))
        if len(tree_flatten(model.trainable_parameters())) != n_all:
            raise ValueError("LayerwiseTrainer needs every parameter trainable (full fine-tune)")
        self.groups = {"model.embed_tokens": self.inner.embed_tokens}
        for i, layer in enumerate(self.inner.layers):
            self.groups[f"model.layers.{i}"] = layer
        self.groups["model.norm"] = self.inner.norm
        if not self.tied:
            self.groups["lm_head"] = model.lm_head
        self.opts = {k: make_optimizer() for k in self.groups} if make_optimizer else None
        self._tmpl = self.inner.layers[0]
        self._keys = [k for k, _ in tree_flatten(self._tmpl.parameters())]
        self._norm_keys = [k for k, _ in tree_flatten(self.inner.norm.parameters())]
        fwd, vjp, head = self._layer_fwd, self._layer_vjp, self._head_vjp
        self._fwd = mx.compile(fwd) if compile else fwd
        self._vjp = mx.compile(vjp) if compile else vjp
        self._head = mx.compile(head) if compile_head else head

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

    def _head_vjp(self, h, norm_params, W, targets):
        norm, k = self.inner.norm, len(norm_params)

        def f(h, *rest):
            def run():
                hn = norm(h)
                return self.loss_fn(hn.reshape(-1, hn.shape[-1]), rest[k], targets.reshape(-1))

            return self._with_params(norm, self._norm_keys, list(rest[:k]), run).astype(mx.float32)

        (loss,), vjps = mx.vjp(f, [h] + list(norm_params) + [W], [mx.array(1.0, mx.float32)])
        return loss, vjps[0], vjps[1:1 + k], vjps[1 + k]

    @staticmethod
    def _flat(module):
        return [v for _, v in tree_flatten(module.parameters())]

    # --- the step ---
    def _run(self, inputs, targets, apply):
        """Forward + layer-wise backward; apply(name, module, grads_tree) -> arrays to eval.
        Returns (loss, global grad-norm^2, both fp32 scalars)."""
        inner, D = self.inner, self.inner.args.hidden_size
        h = inner.embed_tokens(inputs)
        mx.eval(h)
        saved = []
        for layer in inner.layers:
            saved.append(h if self.save_dtype is None else h.astype(self.save_dtype))
            h = self._fwd(self._flat(layer), h)
            mx.eval(h)

        head_W = inner.embed_tokens.weight if self.tied else self.model.lm_head.weight
        loss, dh, dnorm, dW = self._head(h, self._flat(inner.norm), head_W, targets)
        del h
        sq = mx.array(0.0, mx.float32)

        def finish(name, keys_or_tree, grads=None):
            nonlocal sq
            tree = keys_or_tree if grads is None else tree_unflatten(list(zip(keys_or_tree, grads)))
            leaves = [g for _, g in tree_flatten(tree)]
            gsq = sum((mx.square(g.astype(mx.float32)).sum() for g in leaves), mx.array(0.0))
            sq = sq + gsq
            if self.clip_norm is not None:
                scale = mx.minimum(1.0, self.clip_norm / (mx.sqrt(gsq) + 1e-6))
                tree = tree_unflatten([(k, (g * scale).astype(g.dtype)) for k, g in tree_flatten(tree)])
            return apply(name, self.groups[name], tree)

        # one eval for the whole head backward (so its intermediates are freed together);
        # tied: dW is then held until the embedding-lookup gradient is known
        mx.eval(loss, dh, dnorm, dW, finish("model.norm", self._norm_keys, dnorm), sq)
        if not self.tied:
            mx.eval(finish("lm_head", {"weight": dW}), sq)
            dW = None

        for i in reversed(range(len(inner.layers))):
            name = f"model.layers.{i}"
            dx, grads = self._vjp(self._flat(inner.layers[i]), saved[i], dh)
            saved[i] = None
            out = finish(name, self._keys, grads)
            del grads
            mx.eval(dx, out, sq)
            dh = dx

        ids = inputs.reshape(-1)
        dh = dh.reshape(-1, D)
        E = inner.embed_tokens.weight
        base = dW if self.tied else mx.zeros(E.shape, E.dtype)
        gE = base.at[ids].add(dh.astype(base.dtype))
        del dW, base, dh
        mx.eval(finish("model.embed_tokens", {"weight": gE}), sq)
        return loss, sq

    def step(self, inputs, targets):
        """One training step on token ids inputs [B, T] / targets [B, T]. Returns
        dict(loss, grad_norm) as Python floats (grad_norm: exact global L2 norm of the
        gradient, before any per-group clipping)."""
        if self.opts is None:
            raise ValueError("no optimizer: pass make_optimizer")

        def apply(name, module, grads):
            opt = self.opts[name]
            opt.update(module, grads)
            return [module.parameters(), opt.state]

        loss, sq = self._run(inputs, targets, apply)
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
        grads_all_at_once=N * param_bytes,  # what nn.value_and_grad + optimizer.update holds
        grads_one_layer=c["layer"] * param_bytes,
        tied_head_grad_held=(V * D * param_bytes) if cfg["tie_word_embeddings"] else 0,
        saved_layer_inputs=L * B * T * D * param_bytes,
        logits_one_copy=B * T * V * param_bytes,  # plain CE builds >= this (and its grad); CCE: none
        # the embedding update (Adam8bit/AdamTyped, chunk 2^24): each fp32 chunk-sized
        # temporary is this big; the new weight is assembled from bf16 chunks (+1 weight copy
        # for the chunks, +1 for the concatenation, +1 for the summed gradient gE)
        fp32_chunk_temp_each=(1 << 24) * 4,
        embed_copy=V * D * param_bytes,
    )


# ---------------------------------------------------------------------------
# CLI: measure a real step (mirrors arena/train_step.py's JSON line)
# ---------------------------------------------------------------------------

def run_one(a):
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
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    loss_fn = {"ce": ce_loss, "cce": lambda: metal_cce_loss("arena.cce"),
               "cce_dev": lambda: metal_cce_loss("arena.cce_dev")}[a.loss]
    loss_fn = loss_fn if a.loss == "ce" else loss_fn()
    make_opt = {
        "adam8": lambda: Adam8bit(a.lr, stochastic=a.stochastic, compile=a.compile),
        "adam_bf16": lambda: AdamTyped(a.lr, state_dtype=mx.bfloat16, compile=a.compile),
        "adam_fp32": lambda: AdamTyped(a.lr, state_dtype=mx.float32, compile=a.compile),
    }[a.opt]
    trainer = LayerwiseTrainer(model, make_opt, loss_fn=loss_fn, clip_norm=a.clip_norm, compile=a.compile)
    B, T = a.batch, a.seq
    batch = mx.random.randint(0, cfg["vocab_size"], (B, T + 1))
    mx.eval(batch)
    inputs, targets = batch[:, :-1], batch[:, 1:]

    from arena.harness import phys_footprint, swapped_out_bytes

    t0 = time.perf_counter()
    for _ in range(a.warmup):
        first = trainer.step(inputs, targets)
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
    return dict(
        config=a.config, opt=a.opt, loss_impl=a.loss, attn=a.attn, seq=T, batch=B, dtype=a.dtype,
        compile=a.compile, stochastic=a.stochastic, clip_norm=a.clip_norm, params=n_params,
        step_s_median=med, step_s_all=times, tokens_per_s=(B * T / med) if med else None,
        peak_bytes=mx.get_peak_memory(), static_bytes=static, warmup_s=warm_s,
        opt_state_bytes=trainer.state_nbytes(),
        loss_first=first["loss"] if a.warmup else None, loss_last=last and last["loss"],
        grad_norm_last=last and last["grad_norm"], swapped_out_bytes=swapped,
        footprint_peak_bytes=(phys_footprint() or (None, None))[1],
        arithmetic=memory_arithmetic(cfg, B, T, param_bytes=mx.zeros((), getattr(mx, a.dtype)).itemsize),
        status="ok",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="1.7b", choices=["tiny", "0.6b", "1.7b"])
    p.add_argument("--opt", default="adam8", choices=["adam8", "adam_bf16", "adam_fp32"])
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

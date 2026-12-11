"""Fused 8-bit Adam/AdamW update: one Metal kernel per tensor (or chunk) that reads the
weight, its gradient and the 8-bit m / sqrt(v) codes + block scales, decodes, does the
fp32 Adam step, re-encodes and writes the new weight, codes and scales. No fp32
temporaries exist outside registers.

It reproduces arena.big_ft.Adam8bit's Python update (`_Codec` + `_adam_math`):

* the same codebooks: decode levels are a table built by `_Codec._level` itself (MLX
  ops on the GPU), so decoded values are the ones the Python path computes;
* the same arithmetic in the same order in fp32 (weight decay, m, v, the step), the
  same encode (block absmax, a = |x|/s, floor of the log position, nearest of the two
  neighbouring levels, or stochastic with uniforms drawn from the same keys);
* padding: the tail of the last block is processed as p = g = 0, exactly as
  `_Codec.blocks` pads, so its codes and the block scale match too.

tests/test_adam8_metal.py compares it with Adam8bit on the GPU (bitwise on the
tested shapes; see there for what is pinned).

Layout: one simdgroup (32 threads) per block of `block` elements (block = 32 * E,
E elements per thread, strided by 32 so loads coalesce); the block absmax is a
simd_max, so no threadgroup memory and no barriers.
"""
import struct

import mlx.core as mx

_SRC = r"""
    uint tid = thread_position_in_grid.x;
    uint blk = tid / 32;
    uint lane = tid % 32;
    uint n = N[0];
    float lr = SC[0];
    float c1 = SC[1];
    float c2 = SC[2];
    float ms = MS[blk];
    float vs = VS[blk];
    float m_new[E];
    float sv_new[E];
    for (uint h = 0; h < E; ++h) {
        uint e = blk * (32 * E) + lane + 32 * h;
        bool live = e < n;
        float p = live ? float(P[e]) : 0.0f;
        float g = live ? float(G[e]) : 0.0f;
        int qm = int(MQ[e]);
        float m = (qm < 0 ? -1.0f : 1.0f) * MLEV[qm < 0 ? -qm : qm];
        m = m * ms;
        float sv = VLEV[uint(VQ[e])] * vs;
        float v = sv * sv;
        if (HAS_WD) {
            float f = lr * WD_;
            f = 1.0f - f;
            p = p * f;
        }
        float t0 = B1_ * m;
        float t1 = OMB1_ * g;
        m = t0 + t1;
        float g2 = g * g;
        float t2 = B2_ * v;
        float t3 = OMB2_ * g2;
        v = t2 + t3;
        float sq = metal::precise::sqrt(v);
        if (BIAS_CORR) {
            float num = c1 * m;
            float den = sq * c2;
            den = den + EPS_;
            p = p - num / den;
        } else {
            float num = lr * m;
            float den = sq + EPS_;
            p = p - num / den;
        }
        if (live) PN[e] = static_cast<T>(p);
        m_new[h] = m;
        sv_new[h] = sq;
    }
    // ---- encode m: signed log code, K = 127
    {
        float amax = 0.0f;
        for (uint h = 0; h < E; ++h) amax = metal::max(amax, metal::abs(m_new[h]));
        float s = simd_max(amax);
        float den = s > 0.0f ? s : 1.0f;
        for (uint h = 0; h < E; ++h) {
            uint e = blk * (32 * E) + lane + 32 * h;
            float x = m_new[h];
            float a = metal::abs(x) / den;
            float k;
            if (LOG_M) {
                float la = metal::precise::log(metal::max(a, 1e-30f));
                float pos = 126.0f * la;
                pos = pos / RM_;
                pos = 127.0f + pos;
                float kf = metal::clamp(metal::floor(pos), 0.0f, 126.0f);
                float lo = MLEV[int(kf)];
                float hi = MLEV[int(kf) + 1];
                float pr = (a - lo) / (hi - lo);
                float r = RND_M(e);
                k = kf + (r < pr ? 1.0f : 0.0f);
            } else {
                float pos = a * 127.0f;
                float kf = metal::clamp(metal::floor(pos), 0.0f, 126.0f);
                float lo = kf / 127.0f;
                float hi = (kf + 1.0f) / 127.0f;
                float pr = (a - lo) / (hi - lo);
                float r = RND_M(e);
                k = kf + (r < pr ? 1.0f : 0.0f);
            }
            if (x < 0.0f) k = -k;
            MQN[e] = static_cast<int8_t>(k);
        }
        if (lane == 0) MSN[blk] = s;
    }
    // ---- encode sqrt(v): unsigned log code, K = 255
    {
        float amax = 0.0f;
        for (uint h = 0; h < E; ++h) amax = metal::max(amax, metal::abs(sv_new[h]));
        float s = simd_max(amax);
        float den = s > 0.0f ? s : 1.0f;
        for (uint h = 0; h < E; ++h) {
            uint e = blk * (32 * E) + lane + 32 * h;
            float a = metal::abs(sv_new[h]) / den;
            float k;
            if (LOG_V) {
                float la = metal::precise::log(metal::max(a, 1e-30f));
                float pos = 255.0f * la;
                pos = pos / RV_;
                pos = 255.0f + pos;
                float kf = metal::clamp(metal::floor(pos), 0.0f, 254.0f);
                float lo = VLEV[int(kf)];
                float hi = VLEV[int(kf) + 1];
                float pr = (a - lo) / (hi - lo);
                float r = RND_V(e);
                k = kf + (r < pr ? 1.0f : 0.0f);
            } else {
                float pos = a * 255.0f;
                float kf = metal::clamp(metal::floor(pos), 0.0f, 254.0f);
                float lo = kf / 255.0f;
                float hi = (kf + 1.0f) / 255.0f;
                float pr = (a - lo) / (hi - lo);
                float r = RND_V(e);
                k = kf + (r < pr ? 1.0f : 0.0f);
            }
            VQN[e] = static_cast<uint8_t>(k);
        }
        if (lane == 0) VSN[blk] = s;
    }
"""


def _f32(x):
    """Exact fp32 literal for the Python float x rounded to fp32 (as MLX rounds a Python
    scalar in an fp32 expression)."""
    bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    return f"as_type<float>(0x{bits:08x}u)"


_kernels = {}
_tables = {}


def _kernel(b1, b2, eps, wd, bias_correction, R_m, R_v, stochastic):
    key = (b1, b2, eps, wd, bias_correction, R_m, R_v, stochastic)
    if key not in _kernels:
        defs = {
            "B1_": _f32(b1), "OMB1_": _f32(1 - b1), "B2_": _f32(b2), "OMB2_": _f32(1 - b2),
            "EPS_": _f32(eps), "WD_": _f32(wd), "RM_": _f32(R_m or 1.0), "RV_": _f32(R_v or 1.0),
            "HAS_WD": int(bool(wd)), "BIAS_CORR": int(bool(bias_correction)),
            "LOG_M": int(R_m is not None), "LOG_V": int(R_v is not None), "STOCH": int(stochastic),
        }
        header = "".join(f"#define {k} {v}\n" for k, v in defs.items())
        header += ("#define RND_M(e) RNDM[e]\n#define RND_V(e) RNDV[e]\n" if stochastic else
                   "#define RND_M(e) 0.5f\n#define RND_V(e) 0.5f\n")
        ins = ["P", "G", "MQ", "MS", "VQ", "VS", "MLEV", "VLEV", "SC", "N"]
        if stochastic:
            ins += ["RNDM", "RNDV"]
        _kernels[key] = mx.fast.metal_kernel(
            name=f"arena_adam8_{len(_kernels)}", input_names=ins,
            output_names=["PN", "MQN", "MSN", "VQN", "VSN"], source=_SRC, header=header)
    return _kernels[key]


def level_table(codec):
    """fp32 [K + 1]: codec._level(k) for k = 0..K, computed by the codec's own MLX ops
    (so the kernel decodes to the values the Python path computes)."""
    key = (codec.signed, codec.K, codec.R)
    if key not in _tables:
        t = codec._level(mx.arange(codec.K + 1).astype(mx.float32)).astype(mx.float32)
        mx.eval(t)
        _tables[key] = t
    return _tables[key]


def adam8_update(p, g, mq, ms, vq, vs, scalars, m_codec, v_codec, *, b1, b2, eps, weight_decay,
                 bias_correction, key=None):
    """One fused 8-bit Adam step on a flat tensor p [n] (any float dtype) with gradient g
    [n]; mq/vq are the [nb, block] codes, ms/vs the [nb] fp32 scales, scalars = [lr, c1,
    c2] (fp32 scalar arrays, as _ChunkedAdam.apply_single computes them). key: the
    stochastic-rounding key (as Adam8bit._key returns it) or None for nearest.
    Returns (new p [n] in p.dtype, mq, ms, vq, vs)."""
    n = p.size
    nb, block = mq.shape
    if block % 32 or block > 256:
        raise ValueError(f"fused kernel needs block = 32 * E with E <= 8 (got {block})")
    if m_codec.block != block or v_codec.block != block:
        raise ValueError("codec block != state block")
    E = block // 32
    stochastic = key is not None
    ker = _kernel(b1, b2, eps, weight_decay, bias_correction, m_codec.R, v_codec.R, stochastic)
    lr, c1, c2 = scalars
    sc = mx.stack([mx.array(lr, mx.float32).reshape(()), mx.array(c1, mx.float32).reshape(()),
                   mx.array(c2, mx.float32).reshape(())])
    ins = [p.reshape(-1), g.reshape(-1), mq.reshape(-1), ms, vq.reshape(-1), vs,
           level_table(m_codec), level_table(v_codec), sc, mx.array([n], mx.uint32)]
    if stochastic:
        km, kv = mx.random.split(key)
        ins += [mx.random.uniform(shape=(nb, block), key=km).reshape(-1),
                mx.random.uniform(shape=(nb, block), key=kv).reshape(-1)]
    pn, mqn, msn, vqn, vsn = ker(
        inputs=ins, template=[("T", p.dtype), ("E", E)], grid=(nb * 32, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n,), (nb, block), (nb,), (nb, block), (nb,)],
        output_dtypes=[p.dtype, mx.int8, mx.float32, mx.uint8, mx.float32])
    return pn, mqn, msn, vqn, vsn


def available():
    try:
        return mx.metal.is_available()
    except Exception:  # noqa: BLE001
        return False


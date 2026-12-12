"""Fused 8-bit momentum for Muon8bit (arena/muon8.py): one Metal kernel per weight
matrix that reads the gradient and the int8 momentum codes + block scales, decodes,
does the momentum EMA and the Nesterov blend in fp32, re-encodes the new momentum and
writes the new codes, scales and the Newton-Schulz input u (in the gradient's dtype).
No fp32 temporaries exist outside registers. Newton-Schulz itself stays in MLX (matmuls).

It reproduces Muon8bit's Python path (`_Codec.decode` -> `_muon_fn` -> `_Codec.encode`):

* the same codebook: decode levels are a table built by `_Codec._level` itself (MLX ops
  on the GPU, shared with arena/adam8_metal.py), so decoded values are the ones the
  Python path computes;
* the same fp32 arithmetic in the same order, one rounding per MLX op (no contraction
  into fma: each op is its own statement, as in MLX's compiled kernels):
      m = mu*m_prev; m = m + (1-mu)*g; u = g*(1-mu) + m*mu (Nesterov) or u = m;
      u is then cast to g's dtype, as _muon_fn casts it before Newton-Schulz;
* the same encode (block absmax, a = |x|/s, linear a*127 or the log position with
  precise::log, nearest of the two neighbouring levels);
* padding: the tail of the last block is processed as m = 0, exactly as `_Codec.blocks`
  zero-pads, so its codes and the block scale match too.

tests/test_muon8_metal.py compares it with the Python path on the GPU (bitwise on the
tested shapes and dtypes).

Layout: one simdgroup (32 threads) per block of `block` elements (block = 32 * E, E
elements per thread, strided by 32 so loads coalesce); the block absmax is a simd_max,
so no threadgroup memory and no barriers (as arena/adam8_metal.py).
"""
import mlx.core as mx

from arena.adam8_metal import _f32, available, level_table  # noqa: F401  (available re-exported)

_SRC = r"""
    uint tid = thread_position_in_grid.x;
    uint blk = tid / 32;
    uint lane = tid % 32;
    uint n = N[0];
    float ms = MS[blk];
    float m_new[E];
    for (uint h = 0; h < E; ++h) {
        uint e = blk * (32 * E) + lane + 32 * h;
        bool live = e < n;
        float g = live ? float(G[e]) : 0.0f;
        int qm = int(MQ[e]);
        float m = (qm < 0 ? -1.0f : 1.0f) * MLEV[qm < 0 ? -qm : qm];
        m = m * ms;
        float t0 = MU_ * m;
        float t1 = OMMU_ * g;
        m = t0 + t1;
        m = live ? m : 0.0f;
        float u;
        if (NESTEROV) {
            float t2 = g * OMMU_;
            float t3 = m * MU_;
            u = t2 + t3;
        } else {
            u = m;
        }
        if (live) U[e] = static_cast<T>(u);
        m_new[h] = m;
    }
    // ---- encode m: signed code, K = 127 (linear or log)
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
            k = kf + (0.5f < pr ? 1.0f : 0.0f);
        } else {
            float pos = a * 127.0f;
            float kf = metal::clamp(metal::floor(pos), 0.0f, 126.0f);
            float lo = kf / 127.0f;
            float hi = (kf + 1.0f) / 127.0f;
            float pr = (a - lo) / (hi - lo);
            k = kf + (0.5f < pr ? 1.0f : 0.0f);
        }
        if (x < 0.0f) k = -k;
        MQN[e] = static_cast<int8_t>(k);
    }
    if (lane == 0) MSN[blk] = s;
"""

_kernels = {}


def _kernel(mu, nesterov, R):
    key = (mu, bool(nesterov), R)
    if key not in _kernels:
        defs = {"MU_": _f32(mu), "OMMU_": _f32(1 - mu), "NESTEROV": int(bool(nesterov)),
                "LOG_M": int(R is not None), "RM_": _f32(R or 1.0)}
        header = "".join(f"#define {k} {v}\n" for k, v in defs.items())
        _kernels[key] = mx.fast.metal_kernel(
            name=f"arena_muon8_{len(_kernels)}", input_names=["G", "MQ", "MS", "MLEV", "N"],
            output_names=["U", "MQN", "MSN"], source=_SRC, header=header)
    return _kernels[key]


def muon8_momentum(g, mq, ms, codec, *, mu, nesterov=True):
    """One fused 8-bit momentum step. g: gradient (any shape, any float dtype); mq: the
    [nb, block] int8 codes, ms: the [nb] fp32 scales of the momentum, coded by `codec`
    (a signed big_ft._Codec, linear or log). Returns (u in g's shape and dtype, new mq,
    new ms): u is the Newton-Schulz input (the Nesterov blend, or m if not nesterov)."""
    if not codec.signed:
        raise ValueError("Muon momentum codec must be signed")
    n = g.size
    nb, block = mq.shape
    if block % 32 or block > 256:
        raise ValueError(f"fused kernel needs block = 32 * E with E <= 8 (got {block})")
    if codec.block != block or codec.nblocks(n) != nb:
        raise ValueError("codec / state block layout does not match the gradient")
    ker = _kernel(mu, nesterov, codec.R)
    u, mqn, msn = ker(
        inputs=[g.reshape(-1), mq.reshape(-1), ms, level_table(codec), mx.array([n], mx.uint32)],
        template=[("T", g.dtype), ("E", block // 32)], grid=(nb * 32, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n,), (nb, block), (nb,)], output_dtypes=[g.dtype, mx.int8, mx.float32])
    return u.reshape(g.shape), mqn, msn

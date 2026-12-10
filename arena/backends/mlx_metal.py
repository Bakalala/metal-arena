"""Our hand-written Metal kernels, launched through mx.fast.metal_kernel.

Phase 1 covers the memory-bound inference ops and the training kernels.
Design: one 256-thread threadgroup per row for row-wise ops, simdgroup
reductions (simd_sum / simd_max) combined through a small threadgroup scratch
buffer, vectorized (half4 / float4) loads, sizes passed as template constants.

Note: mx.fast.metal_kernel's `grid` is the total number of *threads*, not
threadgroups.
"""

from __future__ import annotations

from arena.backends.base import Backend
from arena.backends.mlx_common import MLXMixin, mlx_available, to_mx
from arena.kernels import EPS, adamw_scalars

TPB = 256

HEADER = f"""
#define TPB {TPB}
#define NSG (TPB / 32)

// Sum across the whole threadgroup; every thread gets the result.
inline float tg_sum(float v, threadgroup float* scratch, uint lane, uint sg) {{
    v = simd_sum(v);
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = lane < NSG ? scratch[lane] : 0.0f;
    r = simd_sum(r);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}}

inline float tg_max(float v, threadgroup float* scratch, uint lane, uint sg) {{
    v = simd_max(v);
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = lane < NSG ? scratch[lane] : -INFINITY;
    r = simd_max(r);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}}

inline float hsum(float4 v) {{ return v.x + v.y + v.z + v.w; }}
inline float hmax(float4 v) {{ return metal::max(metal::max(v.x, v.y), metal::max(v.z, v.w)); }}
"""

ROW_PROLOGUE = """
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float scratch[32];
"""

# ---------------------------------------------------------------- inference

RMSNORM = ROW_PROLOGUE + """
    constexpr int D4 = D / 4;
    constexpr int NP = (D4 + TPB - 1) / TPB;
    const device half4* xr = (const device half4*)(x) + row * D4;
    const device half4* w4 = (const device half4*)(w);
    device half4* yr = (device half4*)(out) + row * D4;
    float4 v[NP];
    float acc = 0.0f;
    for (int j = 0; j < NP; j++) {
        uint i = tid + j * TPB;
        v[j] = i < D4 ? float4(xr[i]) : float4(0.0f);
        acc += hsum(v[j] * v[j]);
    }
    float r = metal::rsqrt(tg_sum(acc, scratch, lane, sg) / D + EPS);
    for (int j = 0; j < NP; j++) {
        uint i = tid + j * TPB;
        if (i < D4) yr[i] = half4(v[j] * r * float4(w4[i]));
    }
"""

SOFTMAX = ROW_PROLOGUE + """
    constexpr int C4 = C / 4;
    constexpr int NP = (C4 + TPB - 1) / TPB;
    const device float4* xr = (const device float4*)(x) + row * C4;
    device float4* yr = (device float4*)(out) + row * C4;
    float4 v[NP];
    float m = -INFINITY;
    for (int j = 0; j < NP; j++) {
        uint i = tid + j * TPB;
        v[j] = i < C4 ? xr[i] : float4(-INFINITY);
        m = metal::max(m, hmax(v[j]));
    }
    m = tg_max(m, scratch, lane, sg);
    float s = 0.0f;
    for (int j = 0; j < NP; j++) { v[j] = metal::exp(v[j] - m); s += hsum(v[j]); }
    float inv = 1.0f / tg_sum(s, scratch, lane, sg);
    for (int j = 0; j < NP; j++) {
        uint i = tid + j * TPB;
        if (i < C4) yr[i] = v[j] * inv;
    }
"""

SILU_MUL = """
    uint i = thread_position_in_grid.x;
    if (i >= N4) return;
    float4 gv = float4(((const device half4*)g)[i]);
    float4 uv = float4(((const device half4*)u)[i]);
    ((device half4*)out)[i] = half4(gv / (1.0f + metal::exp(-gv)) * uv);
"""

# ----------------------------------------------------------------- training

SOFTMAX_BWD = ROW_PROLOGUE + """
    constexpr int C4 = C / 4;
    constexpr int NP = (C4 + TPB - 1) / TPB;
    const device float4* yr = (const device float4*)(y) + row * C4;
    const device float4* dyr = (const device float4*)(dy) + row * C4;
    device float4* dxr = (device float4*)(dx) + row * C4;
    float4 yv[NP], dv[NP];
    float acc = 0.0f;
    for (int j = 0; j < NP; j++) {
        uint i = tid + j * TPB;
        yv[j] = i < C4 ? yr[i] : float4(0.0f);
        dv[j] = i < C4 ? dyr[i] : float4(0.0f);
        acc += hsum(yv[j] * dv[j]);
    }
    float dot = tg_sum(acc, scratch, lane, sg);
    for (int j = 0; j < NP; j++) {
        uint i = tid + j * TPB;
        if (i < C4) dxr[i] = yv[j] * (dv[j] - dot);
    }
"""

# Fused RMSNorm backward. Each threadgroup owns RPT consecutive rows; thread
# tid always owns the same float4 columns, so it accumulates its share of dw in
# registers across those rows. x and dy are read from DRAM exactly once.
#   r  = rsqrt(mean(x^2) + eps)
#   dx = r*dy*w - r^3 * x * sum(dy*w*x) / D
#   dw_partial[block] = sum_{rows in block} dy * x * r
# A tiny second pass sums the T/RPT partials.
RMSNORM_BWD = """
    uint blk = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float scratch[32];
    constexpr int D4 = D / 4;
    constexpr int NP = (D4 + TPB - 1) / TPB;
    const device float4* w4 = (const device float4*)(w);
    float4 wv[NP], dwacc[NP];
    for (int j = 0; j < NP; j++) {
        uint i = tid + j * TPB;
        wv[j] = i < D4 ? w4[i] : float4(0.0f);
        dwacc[j] = float4(0.0f);
    }
    uint r0 = blk * RPT;
    uint r1 = metal::min(r0 + RPT, (uint)T);
    for (uint row = r0; row < r1; row++) {
        const device float4* xr = (const device float4*)(x) + row * D4;
        const device float4* dyr = (const device float4*)(dy) + row * D4;
        device float4* dxr = (device float4*)(dx) + row * D4;
        float4 xv[NP], dv[NP];
        float sxx = 0.0f, sgx = 0.0f;
        for (int j = 0; j < NP; j++) {
            uint i = tid + j * TPB;
            xv[j] = i < D4 ? xr[i] : float4(0.0f);
            dv[j] = i < D4 ? dyr[i] : float4(0.0f);
            sxx += hsum(xv[j] * xv[j]);
            sgx += hsum(dv[j] * wv[j] * xv[j]);
        }
        sxx = tg_sum(sxx, scratch, lane, sg);
        sgx = tg_sum(sgx, scratch, lane, sg);
        float r = metal::rsqrt(sxx / D + EPS);
        float c = r * r * r * sgx / D;
        for (int j = 0; j < NP; j++) {
            uint i = tid + j * TPB;
            if (i < D4) dxr[i] = r * dv[j] * wv[j] - c * xv[j];
            dwacc[j] += dv[j] * xv[j] * r;
        }
    }
    device float4* pr = (device float4*)(partial) + blk * D4;
    for (int j = 0; j < NP; j++) {
        uint i = tid + j * TPB;
        if (i < D4) pr[i] = dwacc[j];
    }
"""

CROSS_ENTROPY = ROW_PROLOGUE + """
    constexpr int V4 = V / 4;
    const device float4* lr = (const device float4*)(logits) + row * V4;
    device float4* gr = (device float4*)(dlogits) + row * V4;
    // Pass 1: online max / sum-exp per thread, then combine across the threadgroup.
    float m = -INFINITY, s = 0.0f;
    for (uint i = tid; i < V4; i += TPB) {
        float4 v = lr[i];
        float vm = hmax(v);
        if (vm > m) { s *= metal::exp(m - vm); m = vm; }
        s += hsum(metal::exp(v - m));
    }
    float M = tg_max(m, scratch, lane, sg);
    float S = tg_sum(s * metal::exp(m - M), scratch, lane, sg);
    int tgt = targets[row];
    if (tid == 0) loss_rows[row] = M + metal::log(S) - logits[row * V + tgt];
    // Pass 2: dlogits = (softmax - onehot) / T.
    float a = 1.0f / (S * T);
    float invT = 1.0f / T;
    for (uint i = tid; i < V4; i += TPB) {
        float4 p = metal::exp(lr[i] - M) * a;
        int off = tgt - int(4 * i);
        if (off >= 0 && off < 4) p[off] -= invT;
        gr[i] = p;
    }
"""

ADAMW = """
    uint i = thread_position_in_grid.x;
    if (i >= N4) return;
    float lr = hp[0], b1 = hp[1], b2 = hp[2], eps = hp[3], wd = hp[4], bc1 = hp[5], bc2 = hp[6];
    float4 pp = ((const device float4*)p)[i];
    float4 gg = ((const device float4*)g)[i];
    float4 mm = ((const device float4*)m)[i];
    float4 vv = ((const device float4*)v)[i];
    pp = pp - lr * wd * pp;
    mm = b1 * mm + (1.0f - b1) * gg;
    vv = b2 * vv + (1.0f - b2) * gg * gg;
    pp = pp - lr * (mm / bc1) / (metal::sqrt(vv / bc2) + eps);
    ((device float4*)p_out)[i] = pp;
    ((device float4*)m_out)[i] = mm;
    ((device float4*)v_out)[i] = vv;
"""

_cache = {}


# In-place variants for linear_cross_entropy. mx.fast.metal_kernel has no
# in-place outputs and MLX never reuses dW's buffer for addmm (we measured an
# extra 250-500 MiB per update), so these kernels write into an *input* buffer
# and return a 1-element dummy output. This sidesteps MLX's functional
# semantics: the caller must eval() before anything else reads the buffer.

# CE whose gradient overwrites the logits buffer. The target logit is read
# before the first threadgroup barrier (inside tg_max), so no thread of this
# row can have overwritten it yet.
CROSS_ENTROPY_INPLACE = ROW_PROLOGUE + """
    constexpr int V4 = V / 4;
    device float4* gr = (device float4*)(logits) + row * V4;
    int tgt = targets[row];
    float xt = logits[row * V + tgt];
    float m = -INFINITY, s = 0.0f;
    for (uint i = tid; i < V4; i += TPB) {
        float4 v = gr[i];
        float vm = hmax(v);
        if (vm > m) { s *= metal::exp(m - vm); m = vm; }
        s += hsum(metal::exp(v - m));
    }
    float M = tg_max(m, scratch, lane, sg);
    float S = tg_sum(s * metal::exp(m - M), scratch, lane, sg);
    if (tid == 0) loss_rows[row] = M + metal::log(S) - xt;
    float a = 1.0f / (S * T);
    float invT = 1.0f / T;
    for (uint i = tid; i < V4; i += TPB) {
        float4 p = metal::exp(gr[i] - M) * a;
        int off = tgt - int(4 * i);
        if (off >= 0 && off < 4) p[off] -= invT;
        gr[i] = p;
    }
"""

# dst[off4 + i] += src[i] (float4 elements), in place in dst.
ADD_INPLACE = """
    uint i = thread_position_in_grid.x;
    if (i < n4[0]) {
        device float4* d = (device float4*)(dst) + off4[0];
        d[i] += ((const device float4*)(src))[i];
    }
    if (i == 0) done[0] = 1.0f;
"""


# dW[V, D] += g[c, V]^T @ h[c, D], in place in dW, with 8x8 simdgroup matrices.
# Threadgroup = 4 simdgroups (2x2) covering a 64x64 tile of dW; each simdgroup
# owns a 32x32 sub-tile (4x4 accumulator fragments) and walks K = c in steps of
# 8, loading fragments straight from device memory (A^T via a transposed
# simdgroup_load of g). The UNROLL pragmas matter: without them the fragment
# arrays were not kept in registers and the kernel ran at 0.7 TFLOP/s instead
# of 2.8 (MLX's addmm: 2.9). Staging tiles in threadgroup memory was slower
# (2.5-2.6). Needs V % 64 == 0, D % 64 == 0, c % 8 == 0 (else the caller falls back).
GEMM_TN_ACC = """
    uint sg = simdgroup_index_in_threadgroup;
    uint v0 = threadgroup_position_in_grid.y * 64 + (sg / 2) * 32;
    uint d0 = threadgroup_position_in_grid.x * 64 + (sg % 2) * 32;
    device float* C = (device float*)(dW);
    simdgroup_float8x8 acc[4][4];
    UNROLL for (uint i = 0; i < 4; i++)
        UNROLL for (uint j = 0; j < 4; j++)
            simdgroup_load(acc[i][j], C + (v0 + 8 * i) * D + d0 + 8 * j, D);
    for (uint k = 0; k < c; k += 8) {
        simdgroup_float8x8 a[4], b[4];
        UNROLL for (uint i = 0; i < 4; i++)
            simdgroup_load(a[i], g + k * V + v0 + 8 * i, V, ulong2(0, 0), true);
        UNROLL for (uint j = 0; j < 4; j++)
            simdgroup_load(b[j], h + k * D + d0 + 8 * j, D);
        UNROLL for (uint i = 0; i < 4; i++)
            UNROLL for (uint j = 0; j < 4; j++)
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    UNROLL for (uint i = 0; i < 4; i++)
        UNROLL for (uint j = 0; j < 4; j++)
            simdgroup_store(acc[i][j], C + (v0 + 8 * i) * D + d0 + 8 * j, D);
    if (threadgroup_position_in_grid.x == 0 && threadgroup_position_in_grid.y == 0
        && thread_position_in_threadgroup.x == 0) done[0] = 1.0f;
"""


def _kernel(name, inputs, outputs, source):
    import mlx.core as mx

    if name not in _cache:
        _cache[name] = mx.fast.metal_kernel(
            name=f"arena_{name}", input_names=inputs, output_names=outputs,
            source=source, header=HEADER.replace("#define TPB", f"#define EPS {EPS}f\n#define TPB"),
        )
    return _cache[name]


class MLXMetal(MLXMixin, Backend):
    name = "mlx_metal"
    label = "Ours: hand-written Metal (mx.fast.metal_kernel)"
    kind = "ours"
    kernels = ("rmsnorm", "softmax", "silu_mul", "softmax_bwd", "rmsnorm_bwd", "cross_entropy", "adamw_step",
               "linear_cross_entropy")
    notes = {
        "linear_cross_entropy": "fused, chunks of 256 tokens: MLX matmuls for logits and dh, our CE kernel "
                                "writes dlogits over the logits slab, our simdgroup-matrix kernel adds into dW in place",
    }
    # linear_cross_entropy variants (compared in the README):
    #   "chunked": dlogits as a new array per chunk, dW via addmm (fastest; MLX keeps
    #              a second [V, D] buffer alive per update)
    #   "inplace": dlogits over the logits slab, dW/dh += via MLX matmul + in-place add
    #   "inplace_gemm": same, but dW += g^T h by our simdgroup-matrix kernel (no temp)
    FLCE_MODE = "inplace_gemm"
    FLCE_CHUNK = 256
    FLCE_VBLOCK = 4096

    def available(self):
        return mlx_available()

    def prepare(self, spec, cfg, inputs):
        import mlx.core as mx

        a = to_mx(inputs)
        k = spec.name

        if k == "rmsnorm":
            T, D = cfg["T"], cfg["D"]
            assert D % 4 == 0
            kern = _kernel("rmsnorm", ["x", "w"], ["out"], RMSNORM)
            fn = lambda: {"out": kern(inputs=[a["x"], a["w"]], template=[("D", D)],
                                      grid=(T * TPB, 1, 1), threadgroup=(TPB, 1, 1),
                                      output_shapes=[(T, D)], output_dtypes=[mx.float16])[0]}
        elif k == "softmax":
            R, C = cfg["R"], cfg["C"]
            assert C % 4 == 0
            kern = _kernel("softmax", ["x"], ["out"], SOFTMAX)
            fn = lambda: {"out": kern(inputs=[a["x"]], template=[("C", C)],
                                      grid=(R * TPB, 1, 1), threadgroup=(TPB, 1, 1),
                                      output_shapes=[(R, C)], output_dtypes=[mx.float32])[0]}
        elif k == "silu_mul":
            T, F = cfg["T"], cfg["F"]
            n4 = T * F // 4
            kern = _kernel("silu_mul", ["g", "u"], ["out"], SILU_MUL)
            fn = lambda: {"out": kern(inputs=[a["g"], a["u"]], template=[("N4", n4)],
                                      grid=(n4, 1, 1), threadgroup=(min(TPB, n4), 1, 1),
                                      output_shapes=[(T, F)], output_dtypes=[mx.float16])[0]}
        elif k == "softmax_bwd":
            R, C = cfg["R"], cfg["C"]
            kern = _kernel("softmax_bwd", ["y", "dy"], ["dx"], SOFTMAX_BWD)
            fn = lambda: {"dx": kern(inputs=[a["y"], a["dy"]], template=[("C", C)],
                                     grid=(R * TPB, 1, 1), threadgroup=(TPB, 1, 1),
                                     output_shapes=[(R, C)], output_dtypes=[mx.float32])[0]}
        elif k == "rmsnorm_bwd":
            T, D = cfg["T"], cfg["D"]
            assert D % 4 == 0
            RPT = 32  # rows per threadgroup
            nblk = (T + RPT - 1) // RPT
            kern = _kernel("rmsnorm_bwd", ["x", "w", "dy"], ["dx", "partial"], RMSNORM_BWD)

            def fn():
                dx, part = kern(inputs=[a["x"], a["w"], a["dy"]], template=[("D", D), ("T", T), ("RPT", RPT)],
                                grid=(nblk * TPB, 1, 1), threadgroup=(TPB, 1, 1),
                                output_shapes=[(T, D), (nblk, D)], output_dtypes=[mx.float32, mx.float32])
                return {"dx": dx, "dw": part.sum(axis=0)}
        elif k == "cross_entropy":
            T, V = cfg["T"], cfg["V"]
            assert V % 4 == 0
            kern = _kernel("cross_entropy", ["logits", "targets"], ["loss_rows", "dlogits"], CROSS_ENTROPY)

            def fn():
                rows, g = kern(inputs=[a["logits"], a["targets"]], template=[("V", V), ("T", T)],
                               grid=(T * TPB, 1, 1), threadgroup=(TPB, 1, 1),
                               output_shapes=[(T,), (T, V)], output_dtypes=[mx.float32, mx.float32])
                return {"loss": rows.mean(), "dlogits": g}
        elif k == "adamw_step":
            N = cfg["N"]
            assert N % 4 == 0
            n4 = N // 4
            hp = mx.array(adamw_scalars())
            kern = _kernel("adamw", ["p", "g", "m", "v", "hp"], ["p_out", "m_out", "v_out"], ADAMW)

            def fn():
                p, m, v = kern(inputs=[a["p"], a["g"], a["m"], a["v"], hp], template=[("N4", n4)],
                               grid=(n4, 1, 1), threadgroup=(TPB, 1, 1),
                               output_shapes=[(N,)] * 3, output_dtypes=[mx.float32] * 3)
                return {"p": p, "m": m, "v": v}
        elif k == "linear_cross_entropy":
            if self.FLCE_MODE == "chunked":
                fn = self._linear_cross_entropy_chunked(cfg, a, self.FLCE_CHUNK)
            else:
                fn = self._linear_cross_entropy(cfg, a, self.FLCE_CHUNK, self.FLCE_VBLOCK,
                                                gemm_kernel=self.FLCE_MODE == "inplace_gemm")
        else:
            raise NotImplementedError(k)
        return self.wrap(fn)

    @staticmethod
    def _linear_cross_entropy_chunked(cfg, a, chunk):
        """Fused linear + cross-entropy, chunked over tokens (functional MLX).

        Per chunk: logits = h_c @ W^T, our CE kernel -> loss rows and dlogits,
        dh_c = dlogits @ W, dW = addmm(dW, dlogits^T, h_c). Only a [chunk, V]
        slab of logits (and its gradient) is live, but MLX allocates a new
        [V, D] buffer for every addmm, so dW is briefly doubled.
        """
        import mlx.core as mx

        T, D, V = cfg["T"], cfg["D"], cfg["V"]
        assert V % 4 == 0
        kern = _kernel("cross_entropy", ["logits", "targets"], ["loss_rows", "dlogits"], CROSS_ENTROPY)
        h, W, tg = a["h"], a["W"], a["targets"]

        def fn():
            dW = None
            dh_parts, loss_parts = [], []
            for s0 in range(0, T, chunk):
                h_c = h[s0:s0 + chunk]
                c = h_c.shape[0]
                logits = h_c @ W.T
                rows, g = kern(inputs=[logits, tg[s0:s0 + chunk]], template=[("V", V), ("T", T)],
                               grid=(c * TPB, 1, 1), threadgroup=(TPB, 1, 1),
                               output_shapes=[(c,), (c, V)], output_dtypes=[mx.float32, mx.float32])
                dh_c = g @ W
                dW = g.T @ h_c if dW is None else mx.addmm(dW, g.T, h_c)
                mx.eval(dW, dh_c, rows)  # free this chunk's [chunk, V] slabs before the next
                dh_parts.append(dh_c)
                loss_parts.append(rows)
            loss = mx.concatenate(loss_parts).mean()
            return {"loss": loss, "dh": mx.concatenate(dh_parts, axis=0), "dW": dW}

        return fn

    @staticmethod
    def _linear_cross_entropy(cfg, a, chunk, vblock=4096, gemm_kernel=True):
        """Fused linear + cross-entropy, forward and backward, with in-place updates.

        For each chunk of tokens:
          logits = h_c @ W^T                     (MLX matmul, one [chunk, V] slab)
          our CE kernel: loss rows, and dlogits written over the logits slab
          dh[chunk rows] += dlogits @ W           (MLX matmul + in-place add)
          dW += dlogits^T @ h_c                  (our simdgroup-matrix kernel, in place; or, for
                                                  shapes it doesn't cover, MLX matmul per vocab
                                                  block into a [vblock, D] temp + in-place add)
        So the only large buffers are the outputs (dW, dh), one logits slab and
        one [vblock, D] temp. MLX doesn't know these buffers change, so the
        code orders the steps itself with evals (two per chunk).
        """
        import mlx.core as mx

        T, D, V = cfg["T"], cfg["D"], cfg["V"]
        assert V % 4 == 0 and D % 4 == 0
        ce = _kernel("cross_entropy_inplace", ["logits", "targets"], ["loss_rows"], CROSS_ENTROPY_INPLACE)
        add = mx.fast.metal_kernel(name="arena_add_inplace", input_names=["dst", "src", "off4", "n4"],
                                   output_names=["done"], source=ADD_INPLACE)
        gemm = mx.fast.metal_kernel(name="arena_gemm_tn_acc", input_names=["dW", "g", "h"], output_names=["done"],
                                    source=GEMM_TN_ACC, header="#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
                                    "#define UNROLL _Pragma(\"clang loop unroll(full)\")\n")
        fast_gemm = gemm_kernel and V % 64 == 0 and D % 64 == 0
        h, W, tg = a["h"], a["W"], a["targets"]

        def add_into(dst, src, off):
            n4 = src.size // 4
            (done,) = add(inputs=[dst, src, mx.array([off // 4], mx.uint32), mx.array([n4], mx.uint32)],
                          grid=(n4, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(1,)], output_dtypes=[mx.float32])
            return done

        def fn():
            dW = mx.zeros((V, D), dtype=mx.float32)
            dh = mx.zeros((T, D), dtype=mx.float32)
            mx.eval(dW, dh)
            loss_parts = []
            for s0 in range(0, T, chunk):
                h_c = h[s0:s0 + chunk]
                c = h_c.shape[0]
                g = h_c @ W.T  # logits now, dlogits after the CE kernel
                (rows,) = ce(inputs=[g, tg[s0:s0 + chunk]], template=[("V", V), ("T", T)],
                             grid=(c * TPB, 1, 1), threadgroup=(TPB, 1, 1),
                             output_shapes=[(c,)], output_dtypes=[mx.float32])
                # The gradient now sits in g's buffer, but MLX doesn't know: it
                # runs kernels of one command buffer concurrently and only puts a
                # barrier before a kernel that reads a declared output. mx.depends
                # orders the graph but adds no barrier (we measured the dh matmul
                # reading the logits), so sync here. The eval at the end of each
                # chunk likewise orders this chunk's dW / dh writes before the next.
                mx.eval(rows)
                loss_parts.append(rows)
                gd = g
                d1 = add_into(dh, gd @ W, s0 * D)
                if fast_gemm and c % 8 == 0:
                    (d2,) = gemm(inputs=[dW, gd, h_c], template=[("V", V), ("D", D), ("c", c)],
                                 grid=(D // 64 * 128, V // 64, 1), threadgroup=(128, 1, 1),
                                 output_shapes=[(1,)], output_dtypes=[mx.float32])
                    mx.eval(d1, d2, rows)
                else:  # shapes the simdgroup kernel doesn't cover: MLX matmul per vocab block + in-place add
                    mx.eval(d1, rows)
                    for v0 in range(0, V, vblock):
                        mx.eval(add_into(dW, gd[:, v0:v0 + vblock].T @ h_c, v0 * D))
            loss = mx.concatenate(loss_parts).mean()
            return {"loss": loss, "dh": dh, "dW": dW}

        return fn


BACKEND = MLXMetal()

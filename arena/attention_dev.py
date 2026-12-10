"""Causal (GQA) attention for MLX training with a FlashAttention-2 style Metal backward.

    from arena.attention import attention
    o = attention(q, k, v, scale)   # q [B, Hq, T, d], k / v [B, Hkv, T, d], Hq % Hkv == 0

An mx.custom_function. bf16, fp16 or fp32 inputs (all three of the same dtype).

Forward (default fwd="sdpa"): mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
(MLX's fused kernel, ~85% of the bf16 matmul peak on an M4). It returns only O,
so the logsumexp L the backward needs is *not* produced by the forward.

Backward (default dq_mode="recompute"): two Metal kernels, no float atomics, no [T, T] buffer:

  kernel A (_DQ_SRC)  one threadgroup per (batch, query head, query block of BQ rows).
      Walks the KV blocks 0 .. diagonal (causal block skipping) and computes, for
      its query rows, in one pass:
        D  = rowsum(dO * O)                         (fp32, from the stashed O)
        S  = Q K^T,  dP = dO V^T                     (simdgroup MMA, fp32 accum)
        online softmax: m, l (running max / sum of exp2), p~ = exp2(S*scale*log2e - m)
        dQ_acc = dQ_acc * exp2(m_old - m_new) + (p~ * (dP - D)) K
      At the end dQ = scale * dQ_acc / l, and it writes L = m + log2(l) (log2
      domain, already scaled) and D for kernel B.
      This works because D is known before the loop, so dS = P (dP - D) only
      needs the softmax *normalisation* at the end, exactly like the O
      accumulator of a FlashAttention forward. So L costs no extra pass over
      K: kernel A does S, dP and dS K = 3 of the 7 matmul-sized products of
      this two-kernel backward, the same as a dQ kernel that was given L.

  kernel B (_DKV_SRC) one threadgroup per (batch, KV head, KV block of BKV rows),
      covering all Hq/Hkv query heads of the GQA group. Walks query blocks from
      the diagonal to the end (causal block skipping), recomputes
        S^T = K Q^T, dP^T = V dO^T, P^T = exp2(S^T*scale*log2e - L), dS^T = P^T (dP^T - D)
        dV += P^T dO,  dK += dS^T Q
      and writes dK (* scale) and dV once.

Why not emit L from the forward? Options were (a) our own FA2 forward kernel
that also writes L, (b) SDPA for O plus a separate L kernel (one extra Q K^T
pass, ~half a forward), or (c) this: SDPA for O and L folded into the dQ
kernel's online softmax. (c) keeps MLX's fast forward and costs no extra
matmul; its only cost is a per-block rescale of the dQ accumulator (d/8
fragment-scalar multiplies per KV block, negligible next to the 3 * d/8 * BK/8
MMAs of that block). The forward stays a plain SDPA call, so the stash is
just O, which custom_function hands to the vjp anyway (no Python-side state,
works under mx.compile).

Fragment layout (8x8 simdgroup matrices, as MLX steel's BaseMMAFrag): lane
holds elements (fm, fn) and (fm, fn+1) with qid = lane/4,
fm = (qid & 4) + (lane/2) % 4, fn = (qid & 2) * 2 + (lane % 2) * 2. Lanes of
one row differ in lane bits 0 and 3, so row reductions are two
simd_shuffle_xor's (1, 8). Operand fragments are in the input dtype (bf16
fragments with fp32 accumulators, like MLX's own attention), P and dS are
rounded to the input dtype before their MMAs (as FlashAttention does).

Each simdgroup owns 8 rows (query rows in A, KV rows in B) across the full
head dim; the operands that only it uses (Q/dO rows in A, K/V rows in B) live
in registers as input-dtype fragments, the shared ones (K/V tile in A, Q/dO
tile in B) are staged in threadgroup memory with rows padded by 16 bytes
(bank-conflict free for both the plain and the transposed fragment reads).

Variants (CONFIG knobs; the defaults are the path above, bitwise unchanged):

  dq_mode="atomic"  fused backward. A stats kernel (_ST_SRC) computes L and D
      with one Q K^T pass (kernel A minus dP and dQ), then kernel B also
      produces dQ: per query block it writes dS to threadgroup memory and adds
      dS K_block into an fp32 dQ buffer with relaxed float atomics. Backward
      products: S (stats) + S, dP, dV, dK, dQ (B) = 6 instead of 7. The atomic
      count is B * Hq * d * (~T^2/2) / BKV (BKV = 8 * dkv_nsg), so larger dkv_nsg
      means fewer atomics. dQ summation order varies run to run.
  fwd="own"         our forward kernel (_FWD_SRC) instead of SDPA; it also writes
      L, which reaches the vjp as a second custom_function output. With
      dq_mode="atomic" the backward is then a row-dot kernel for D plus the
      fused kernel B: 5 products, the FlashAttention-2 minimum.
  dq_tr / dkv_tr / st_tr / fwd_tr: stage the operand that is read transposed
      (K^T, V^T in A; Q^T, dO^T in B; K^T in stats / forward) as a transposed
      tile, as MLX's steel forward does for K, so those fragment reads become one
      2-element load instead of two scalar loads.
  dkv_kvtg          kernel B stages its own K (and V) rows in threadgroup memory
      once, instead of re-reading fragments from device memory every step.

Tuning knobs: CONFIG below (per dtype). See set_config().
Limitations: equal query/key length (self-attention, no KV cache offset),
causal only, d % 8 == 0 (and d * itemsize % 16 == 0), T is a kernel template
constant (a new T compiles a new kernel). For T <= 8 the forward is plain MLX ops
(MLX's SDPA vector kernel cannot be traced for grad there).

Input layout (CONFIG strided, default True): every kernel reads q, k, v, o and dO
through the strides MLX passes for each input (metal_kernel's automatic X_strides
argument, read at run time, so one compiled kernel serves every layout), with
ensure_row_contiguous=False, so the transposed [B, T, H, d] views of mlx-lm's
models (and their transposed cotangent) are read in place, not copied. Python
exposes no strides, so the layout test is in the kernel: per input, a uniform
flag selects the vector loads (last-dim stride 1, 16-byte aligned base and
batch / head / seq strides) or scalar gathers (any other layout, broadcasts
included). strided=False is the old path: MLX copies non-row-contiguous inputs
to [B, H, T, d] and the kernels index them with compile-time strides. Outputs
are always row-contiguous [B, H, T, d] (L, D: [B, Hq, T]).
"""
from __future__ import annotations

import mlx.core as mx

_HEADER = """
#include <metal_simdgroup_matrix>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")

template <typename U>
inline thread vec<U, 2>& el(thread simdgroup_matrix<U, 8, 8>& m) {
    return reinterpret_cast<thread vec<U, 2>&>(m.thread_elements());
}

// Stage rows [r0, r0 + R) of a [SEQ, HD] matrix (row stride st, column stride cs)
// *transposed* into threadgroup memory: dst[c * LDT + r] = src[r0 + r][c] (rows past SEQ are 0).
// Each work item takes a pair of rows and one 16-byte chunk of columns and
// writes (row r, row r + 1) pairs as one 2-element store; consecutive lanes
// take consecutive row pairs, so one store instruction hits consecutive banks.
// Fragment reads of the transposed operand (element (i, j) = src[j][i]) are
// then contiguous 2-element loads instead of two scalar loads LDT apart.
// Loads from an input row (row = the row's first element). u: the tensor's fast-path
// flag (last-dim stride 1, 16-byte aligned base and batch / head / seq strides), a
// kernel-uniform value; otherwise the elements are gathered one by one with column
// stride cs (any layout, broadcasts included). In the row-contiguous build u is the
// constant true and cs the constant 1, so these fold to the plain vector loads.
template <typename U, typename S>
inline vec<U, 2> ld2(const device U* row, int col, S cs, bool u) {
    if (u) return *(const device vec<U, 2>*)(row + col);
    return vec<U, 2>(row[col * cs], row[(col + 1) * cs]);
}
template <typename U, typename S>
inline uint4 ld16(const device U* row, int col, S cs, bool u) {
    if (u) return *(const device uint4*)(row + col);
    constexpr int CH = 16 / sizeof(U);
    uint4 x;
    thread U* e = reinterpret_cast<thread U*>(&x);
    for (int i = 0; i < CH; i++) e[i] = row[(col + i) * cs];
    return x;
}

template <typename U, int R, int HD, int LDT, int NT, int SEQ, typename S, typename C>
inline void stage_t(threadgroup U* dst, const device U* src, uint r0, uint tid, S st, C cs, bool u) {
    constexpr int CH = 16 / sizeof(U);
    constexpr int RP = R / 2;
    constexpr int NI = RP * (HD / CH);
    for (uint i = tid; i < NI; i += NT) {
        const uint r = 2 * (i % RP), cc = (i / RP) * CH;
        uint4 a = uint4(0), b = uint4(0);
        if (r0 + r < SEQ) a = ld16(src + (r0 + r) * st, cc, cs, u);
        if (r0 + r + 1 < SEQ) b = ld16(src + (r0 + r + 1) * st, cc, cs, u);
        thread const U* ae = reinterpret_cast<thread const U*>(&a);
        thread const U* be = reinterpret_cast<thread const U*>(&b);
        UNROLL for (int e = 0; e < CH; e++)
            *(threadgroup vec<U, 2>*)(dst + (cc + e) * LDT + r) = vec<U, 2>(ae[e], be[e]);
    }
}
"""

# Common prologue: fragment coordinates of this lane.
_PRO = """
    const uint tid = thread_position_in_threadgroup.x;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    constexpr int DF = HD / 8;               // fragments along the head dim
    constexpr int NT = NSG * 32;             // threads per threadgroup
    constexpr int PAD = 16 / sizeof(T);      // 16-byte row padding in threadgroup tiles
    constexpr int LD = HD + PAD;
    constexpr int CH = 16 / sizeof(T);       // elements per 16-byte chunk
    constexpr int RCH = HD / CH;             // chunks per row
    constexpr int G = HQ / HKV;
    const float sl2 = scale[0] * M_LOG2E_F;
    typedef simdgroup_matrix<T, 8, 8> fragT;
    typedef simdgroup_matrix<float, 8, 8> fragF;
"""

# Kernel A: dQ, L (log2 domain), D. Grid (nqb * NT, HQ, B).
# Inputs q, k, v, o, dout, scale. Outputs dq, lse, dl.
# TR (dq_tr): 0 = K and V staged row-major (K^T / V^T fragment reads are two
# scalar loads); 1 = V staged transposed (V is only used as V^T); 2 = V
# transposed plus a second, transposed copy of K for S = Q K^T (the row-major
# K tile stays for dQ += dS K).
_DQ_SRC = _PRO + """
    constexpr int BQ = NSG * 8;
    constexpr int KF = BK / 8;
    constexpr int LDT = BK + PAD;                // transposed tiles: [HD][BK + PAD]
    threadgroup T Ks[BK * LD];
    threadgroup T Vs[TR >= 1 ? HD * LDT : BK * LD];
    threadgroup T Kt[TR >= 2 ? HD * LDT : 1];

    const uint nqb = (SEQ + BQ - 1) / BQ;
    const uint qb = nqb - 1 - threadgroup_position_in_grid.x;   // heaviest (last) blocks first
    const uint h = threadgroup_position_in_grid.y;
    const uint b = threadgroup_position_in_grid.z;
    const ulong bh = (ulong)b * HQ + h;
    const uint hk = h / G;
    const device T* Qh = q + b * q_sb + h * q_sh;
    const device T* Gh = dout + b * dout_sb + h * dout_sh;
    const device T* Oh = o + b * o_sb + h * o_sh;
    const device T* Kh = k + b * k_sb + hk * k_sh;
    const device T* Vh = v + b * v_sb + hk * v_sh;

    const uint q0 = qb * BQ;
    const uint r0 = q0 + sg * 8;
    const uint row = r0 + fm;
    const bool rv = row < SEQ;

    // Private operands: this simdgroup's 8 rows of Q and dO; D = rowsum(dO * O).
    fragT qf[DF], gf[DF];
    float dsum = 0.0f;
    UNROLL for (int c = 0; c < DF; c++) {
        vec<T, 2> qv = vec<T, 2>(0), gv = vec<T, 2>(0), ov = vec<T, 2>(0);
        if (rv) {
            qv = ld2(Qh + row * q_st, c * 8 + fn, q_sc, q_u);
            gv = ld2(Gh + row * dout_st, c * 8 + fn, dout_sc, dout_u);
            ov = ld2(Oh + row * o_st, c * 8 + fn, o_sc, o_u);
        }
        if (PRIV_REG) { el(qf[c]) = qv; el(gf[c]) = gv; }
        dsum += float(gv.x) * float(ov.x) + float(gv.y) * float(ov.y);
    }
    dsum += simd_shuffle_xor(dsum, 1);
    dsum += simd_shuffle_xor(dsum, 8);

    fragF acc[DF];
    UNROLL for (int c = 0; c < DF; c++) acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m = -INFINITY, l = 0.0f;

    const uint qlast = min(q0 + BQ, (uint)SEQ) - 1;
    const uint nkb = qlast / BK + 1;                 // causal: KV blocks up to the diagonal
    for (uint kb = 0; kb < nkb; kb++) {
        const uint k0 = kb * BK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < BK * RCH; i += NT) {
            const uint r = i / RCH, cc = (i % RCH) * CH;
            uint4 kx = uint4(0), vx = uint4(0);
            if (k0 + r < SEQ) {
                kx = ld16(Kh + (k0 + r) * k_st, cc, k_sc, k_u);
                if (TR == 0) vx = ld16(Vh + (k0 + r) * v_st, cc, v_sc, v_u);
            }
            *(threadgroup uint4*)(Ks + r * LD + cc) = kx;
            if (TR == 0) *(threadgroup uint4*)(Vs + r * LD + cc) = vx;
        }
        if (TR >= 1) stage_t<T, BK, HD, LDT, NT, SEQ>(Vs, Vh, k0, tid, v_st, v_sc, v_u);
        if (TR >= 2) stage_t<T, BK, HD, LDT, NT, SEQ>(Kt, Kh, k0, tid, k_st, k_sc, k_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 > r0 + 7) continue;                   // whole block above this simdgroup's rows

        // S = Q K^T, dP = dO V^T   (8 x BK each)
        fragF s[KF], dp[KF];
        UNROLL for (int n = 0; n < KF; n++) {
            s[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dp[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        UNROLL for (int c = 0; c < DF; c++) {
            fragT qa, ga;
            if (PRIV_REG) { qa = qf[c]; ga = gf[c]; }
            else {
                vec<T, 2> qv = vec<T, 2>(0), gv = vec<T, 2>(0);
                if (rv) {
                    qv = ld2(Qh + row * q_st, c * 8 + fn, q_sc, q_u);
                    gv = ld2(Gh + row * dout_st, c * 8 + fn, dout_sc, dout_u);
                }
                el(qa) = qv; el(ga) = gv;
            }
            UNROLL for (int n = 0; n < KF; n++) {
                fragT kt, vt;   // K^T, V^T fragments: element (i, j) = K[n*8 + j][c*8 + i]
                if (TR >= 2) {
                    el(kt) = *(const threadgroup vec<T, 2>*)(Kt + (c * 8 + fm) * LDT + n * 8 + fn);
                } else {
                    const threadgroup T* kp = Ks + (n * 8 + fn) * LD + c * 8 + fm;
                    el(kt) = vec<T, 2>(kp[0], kp[LD]);
                }
                if (TR >= 1) {
                    el(vt) = *(const threadgroup vec<T, 2>*)(Vs + (c * 8 + fm) * LDT + n * 8 + fn);
                } else {
                    const threadgroup T* vp = Vs + (n * 8 + fn) * LD + c * 8 + fm;
                    el(vt) = vec<T, 2>(vp[0], vp[LD]);
                }
                simdgroup_multiply_accumulate(s[n], qa, kt, s[n]);
                simdgroup_multiply_accumulate(dp[n], ga, vt, dp[n]);
            }
        }

        // Online softmax (log2 domain) and dS~ = p~ (dP - D).
        const bool msk = k0 + BK - 1 > r0;           // block touches the diagonal
        float mn = m;
        UNROLL for (int n = 0; n < KF; n++) {
            thread vec<float, 2>& e = el(s[n]);
            UNROLL for (int t = 0; t < 2; t++) {
                float x = e[t] * sl2;
                if (msk && k0 + n * 8 + fn + t > row) x = -INFINITY;
                e[t] = x;
                mn = max(mn, x);
            }
        }
        mn = max(mn, simd_shuffle_xor(mn, 1));
        mn = max(mn, simd_shuffle_xor(mn, 8));
        const float ms = mn == -INFINITY ? 0.0f : mn;
        const float alpha = exp2(m - ms);
        m = mn;
        float rs = 0.0f;
        fragT dsf[KF];
        UNROLL for (int n = 0; n < KF; n++) {
            thread vec<float, 2>& e = el(s[n]);
            thread vec<float, 2>& d = el(dp[n]);
            const float p0 = exp2(e[0] - ms), p1 = exp2(e[1] - ms);
            rs += p0 + p1;
            el(dsf[n]) = vec<T, 2>(T(p0 * (d[0] - dsum)), T(p1 * (d[1] - dsum)));
        }
        rs += simd_shuffle_xor(rs, 1);
        rs += simd_shuffle_xor(rs, 8);
        l = l * alpha + rs;

        // dQ_acc = alpha * dQ_acc + dS~ K
        UNROLL for (int c = 0; c < DF; c++) {
            el(acc[c]) *= alpha;
            UNROLL for (int n = 0; n < KF; n++) {
                fragT kf;   // element (i, j) = K[n*8 + i][c*8 + j]
                el(kf) = *(const threadgroup vec<T, 2>*)(Ks + (n * 8 + fm) * LD + c * 8 + fn);
                simdgroup_multiply_accumulate(acc[c], dsf[n], kf, acc[c]);
            }
        }
    }

    if (rv) {
        const float inv = scale[0] / l;
        device T* dqr = dq + bh * SEQ * HD + row * HD;
        UNROLL for (int c = 0; c < DF; c++) {
            thread vec<float, 2>& e = el(acc[c]);
            *(device vec<T, 2>*)(dqr + c * 8 + fn) = vec<T, 2>(T(e[0] * inv), T(e[1] * inv));
        }
        if ((lane & 9) == 0) {
            lse[bh * SEQ + row] = m + log2(l);
            dl[bh * SEQ + row] = dsum;
        }
    }
"""

# Kernel B: dK, dV. Grid (nkb * NT, HKV, B).
# Inputs q, k, v, dout, lse, dl, scale. Outputs dk, dv (+ dqa with DQ_ATOMIC).
# TR (dkv_tr): also stage transposed copies of the Q / dO tiles, so the Q^T, dO^T
#   fragments of S^T = K Q^T and dP^T = V dO^T are contiguous 2-element loads.
# KVTG (dkv_kvtg): 0 = this simdgroup's K / V fragments are re-read from device
#   memory per step; 1 = this threadgroup's K rows are staged once in threadgroup
#   memory (V still from device); 2 = K and V both staged.
# DQ_ATOMIC (preprocessor, a separate kernel object "dkvq"): the fused backward.
#   Per query block, after dK / dV, the threadgroup writes dS (BQ x BKV) to
#   threadgroup memory and computes its partial dQ = dS K_block (BQ x d), each
#   simdgroup taking every NSG-th 8-column slice of d, and adds it into an fp32
#   dQ buffer with relaxed atomics. Atomic adds per call: B * Hq * d * (~T^2/2) / BKV.
_DKV_SRC = _PRO + """
    constexpr int BKV = NSG * 8;
    constexpr int QF = BQ / 8;
    constexpr int LDT = BQ + PAD;                // transposed Q / dO tiles: [HD][BQ + PAD]
    constexpr int LDS = BKV + PAD;               // dS tile: [BQ][BKV + PAD]
    threadgroup T Qs[BQ * LD];
    threadgroup T Gs[BQ * LD];
    threadgroup T Qt[TR ? HD * LDT : 1];
    threadgroup T Gt[TR ? HD * LDT : 1];
    threadgroup T Ks[KVTG >= 1 ? BKV * LD : 1];
    threadgroup T Vs[KVTG >= 2 ? BKV * LD : 1];
    threadgroup float Ls[BQ];
    threadgroup float Ds[BQ];
#if DQ_ATOMIC
    threadgroup T dS[BQ * LDS];
#endif

    const uint kb = threadgroup_position_in_grid.x;  // low kb = most work, dispatched first
    const uint hk = threadgroup_position_in_grid.y;
    const uint b = threadgroup_position_in_grid.z;
    const ulong bk = (ulong)b * HKV + hk;
    const device T* Kh = k + b * k_sb + hk * k_sh;
    const device T* Vh = v + b * v_sb + hk * v_sh;

    const uint k0 = kb * BKV;
    const uint r0 = k0 + sg * 8;
    const uint krow = r0 + fm;
    const bool kvld = krow < SEQ;

    if (KVTG >= 1) {    // this threadgroup's K (and V) rows, staged once (barrier at the loop top)
        for (uint i = tid; i < BKV * RCH; i += NT) {
            const uint r = i / RCH, cc = (i % RCH) * CH;
            uint4 kx = uint4(0), vx = uint4(0);
            if (k0 + r < SEQ) {
                kx = ld16(Kh + (k0 + r) * k_st, cc, k_sc, k_u);
                if (KVTG >= 2) vx = ld16(Vh + (k0 + r) * v_st, cc, v_sc, v_u);
            }
            *(threadgroup uint4*)(Ks + r * LD + cc) = kx;
            if (KVTG >= 2) *(threadgroup uint4*)(Vs + r * LD + cc) = vx;
        }
    }

    // Private operands: this simdgroup's 8 rows of K and V.
    fragT kf[DF], vf[DF];
    if (PRIV_REG) {
        UNROLL for (int c = 0; c < DF; c++) {
            vec<T, 2> kx = vec<T, 2>(0), vx = vec<T, 2>(0);
            if (kvld) {
                kx = ld2(Kh + krow * k_st, c * 8 + fn, k_sc, k_u);
                vx = ld2(Vh + krow * v_st, c * 8 + fn, v_sc, v_u);
            }
            el(kf[c]) = kx; el(vf[c]) = vx;
        }
    }
    fragF dk_acc[DF], dv_acc[DF];
    UNROLL for (int c = 0; c < DF; c++) {
        dk_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        dv_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint qb0 = k0 / BQ;                        // causal: query blocks from the diagonal on
    const uint nqb = (SEQ + BQ - 1) / BQ;
    for (uint gi = 0; gi < G; gi++) {
        const uint h = hk * G + gi;
        const ulong bh = (ulong)b * HQ + h;
        const device T* Qh = q + b * q_sb + h * q_sh;
        const device T* Gh = dout + b * dout_sb + h * dout_sh;
        const device float* Lh = lse + bh * SEQ;
        const device float* Dh = dl + bh * SEQ;
        for (uint qb = qb0; qb < nqb; qb++) {
            const uint q0 = qb * BQ;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < BQ * RCH; i += NT) {
                const uint r = i / RCH, cc = (i % RCH) * CH;
                uint4 qx = uint4(0), gx = uint4(0);
                if (q0 + r < SEQ) {
                    qx = ld16(Qh + (q0 + r) * q_st, cc, q_sc, q_u);
                    gx = ld16(Gh + (q0 + r) * dout_st, cc, dout_sc, dout_u);
                }
                *(threadgroup uint4*)(Qs + r * LD + cc) = qx;
                *(threadgroup uint4*)(Gs + r * LD + cc) = gx;
            }
            if (TR) {
                stage_t<T, BQ, HD, LDT, NT, SEQ>(Qt, Qh, q0, tid, q_st, q_sc, q_u);
                stage_t<T, BQ, HD, LDT, NT, SEQ>(Gt, Gh, q0, tid, dout_st, dout_sc, dout_u);
            }
            for (uint i = tid; i < BQ; i += NT) {
                const bool ok = q0 + i < SEQ;
                Ls[i] = ok ? Lh[q0 + i] : INFINITY;  // P = 0 for padding query rows
                Ds[i] = ok ? Dh[q0 + i] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#if DQ_ATOMIC
            // No early exit: every simdgroup must reach the dS barrier below. A simdgroup
            // whose keys all lie after this query block leaves its dS columns unwritten;
            // the dQ product skips exactly those columns.
            if (q0 + BQ - 1 >= r0) {
#else
            if (q0 + BQ - 1 < r0) continue;          // whole block before this simdgroup's keys
            {
#endif

            // S^T = K Q^T, dP^T = V dO^T   (8 x BQ each)
            fragF st[QF], dpt[QF];
            UNROLL for (int n = 0; n < QF; n++) {
                st[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                dpt[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            UNROLL for (int c = 0; c < DF; c++) {
                fragT ka, va;
                if (PRIV_REG) { ka = kf[c]; va = vf[c]; }
                else {
                    vec<T, 2> kx = vec<T, 2>(0), vx = vec<T, 2>(0);
                    if (KVTG >= 1) kx = *(const threadgroup vec<T, 2>*)(Ks + (sg * 8 + fm) * LD + c * 8 + fn);
                    else if (kvld) kx = ld2(Kh + krow * k_st, c * 8 + fn, k_sc, k_u);
                    if (KVTG >= 2) vx = *(const threadgroup vec<T, 2>*)(Vs + (sg * 8 + fm) * LD + c * 8 + fn);
                    else if (kvld) vx = ld2(Vh + krow * v_st, c * 8 + fn, v_sc, v_u);
                    el(ka) = kx; el(va) = vx;
                }
                UNROLL for (int n = 0; n < QF; n++) {
                    fragT qt, gt;   // element (i, j) = Q[n*8 + j][c*8 + i]
                    if (TR) {
                        el(qt) = *(const threadgroup vec<T, 2>*)(Qt + (c * 8 + fm) * LDT + n * 8 + fn);
                        el(gt) = *(const threadgroup vec<T, 2>*)(Gt + (c * 8 + fm) * LDT + n * 8 + fn);
                    } else {
                        const threadgroup T* qp = Qs + (n * 8 + fn) * LD + c * 8 + fm;
                        const threadgroup T* gp = Gs + (n * 8 + fn) * LD + c * 8 + fm;
                        el(qt) = vec<T, 2>(qp[0], qp[LD]);
                        el(gt) = vec<T, 2>(gp[0], gp[LD]);
                    }
                    simdgroup_multiply_accumulate(st[n], ka, qt, st[n]);
                    simdgroup_multiply_accumulate(dpt[n], va, gt, dpt[n]);
                }
            }

            // P^T = exp2(S^T * scale * log2e - L), dS^T = P^T (dP^T - D)
            const bool msk = q0 < r0 + 7;            // block touches the diagonal
            fragT pf[QF], dsf[QF];
            UNROLL for (int n = 0; n < QF; n++) {
                thread vec<float, 2>& e = el(st[n]);
                thread vec<float, 2>& d = el(dpt[n]);
                float pv[2], dv2[2];
                UNROLL for (int t = 0; t < 2; t++) {
                    const int j = n * 8 + fn + t;
                    float p = exp2(e[t] * sl2 - Ls[j]);
                    if (msk && q0 + j < krow) p = 0.0f;
                    pv[t] = p;
                    dv2[t] = p * (d[t] - Ds[j]);
                }
                el(pf[n]) = vec<T, 2>(T(pv[0]), T(pv[1]));
                el(dsf[n]) = vec<T, 2>(T(dv2[0]), T(dv2[1]));
            }

            // dV += P^T dO, dK += dS^T Q
            UNROLL for (int c = 0; c < DF; c++) {
                UNROLL for (int n = 0; n < QF; n++) {
                    fragT gb, qb_;  // element (i, j) = dO[n*8 + i][c*8 + j]
                    el(gb) = *(const threadgroup vec<T, 2>*)(Gs + (n * 8 + fm) * LD + c * 8 + fn);
                    el(qb_) = *(const threadgroup vec<T, 2>*)(Qs + (n * 8 + fm) * LD + c * 8 + fn);
                    simdgroup_multiply_accumulate(dv_acc[c], pf[n], gb, dv_acc[c]);
                    simdgroup_multiply_accumulate(dk_acc[c], dsf[n], qb_, dk_acc[c]);
                }
            }
#if DQ_ATOMIC
            // dS[q][kv] = dS^T[kv][q]: transpose on the store (2 scalar stores per
            // fragment, once) so the NSG simdgroups that read it get 2-element loads.
            UNROLL for (int n = 0; n < QF; n++) {
                thread vec<T, 2>& e = el(dsf[n]);
                dS[(n * 8 + fn) * LDS + sg * 8 + fm] = e[0];
                dS[(n * 8 + fn + 1) * LDS + sg * 8 + fm] = e[1];
            }
#endif
            }

#if DQ_ATOMIC
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // dQ[q0 : q0 + BQ, :] += scale * dS K_block. Key fragment kk is live iff
            // its first key k0 + 8 kk <= the block's last query (else dS there is 0 / unwritten).
            fragT af[QF][NSG];
            UNROLL for (int kk = 0; kk < NSG; kk++) {
                UNROLL for (int qi = 0; qi < QF; qi++)
                    el(af[qi][kk]) = *(const threadgroup vec<T, 2>*)(dS + (qi * 8 + fm) * LDS + kk * 8 + fn);
            }
            const float sc = scale[0];
            device float* dqh = dqa + bh * SEQ * HD;
            constexpr int CPS = (DF + NSG - 1) / NSG;
            UNROLL for (int ci = 0; ci < CPS; ci++) {
                const int c = ci * NSG + sg;
                if (c >= DF) break;
                fragF qacc[QF];
                UNROLL for (int qi = 0; qi < QF; qi++) qacc[qi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                UNROLL for (int kk = 0; kk < NSG; kk++) {
                    if (k0 + kk * 8 > q0 + BQ - 1) break;
                    fragT kfr;      // element (i, j) = K[k0 + kk*8 + i][c*8 + j]
                    if (KVTG >= 1) {
                        el(kfr) = *(const threadgroup vec<T, 2>*)(Ks + (kk * 8 + fm) * LD + c * 8 + fn);
                    } else {
                        vec<T, 2> kx = vec<T, 2>(0);
                        if (k0 + kk * 8 + fm < SEQ) kx = ld2(Kh + (k0 + kk * 8 + fm) * k_st, c * 8 + fn, k_sc, k_u);
                        el(kfr) = kx;
                    }
                    UNROLL for (int qi = 0; qi < QF; qi++)
                        simdgroup_multiply_accumulate(qacc[qi], af[qi][kk], kfr, qacc[qi]);
                }
                UNROLL for (int qi = 0; qi < QF; qi++) {
                    const uint qr = q0 + qi * 8 + fm;
                    if (qr < SEQ) {
                        thread vec<float, 2>& e = el(qacc[qi]);
                        device atomic_float* p = (device atomic_float*)(dqh + qr * HD + c * 8 + fn);
                        atomic_fetch_add_explicit(p, e[0] * sc, memory_order_relaxed);
                        atomic_fetch_add_explicit(p + 1, e[1] * sc, memory_order_relaxed);
                    }
                }
            }
#endif
        }
    }

    if (kvld) {
        const float sc = scale[0];
        device T* dkr = dk + bk * SEQ * HD + krow * HD;
        device T* dvr = dv + bk * SEQ * HD + krow * HD;
        UNROLL for (int c = 0; c < DF; c++) {
            thread vec<float, 2>& a = el(dk_acc[c]);
            thread vec<float, 2>& w = el(dv_acc[c]);
            *(device vec<T, 2>*)(dkr + c * 8 + fn) = vec<T, 2>(T(a[0] * sc), T(a[1] * sc));
            *(device vec<T, 2>*)(dvr + c * 8 + fn) = vec<T, 2>(T(w[0]), T(w[1]));
        }
    }
"""

# Stats kernel (dq_mode="atomic" only): L (log2 domain) and D = rowsum(dO * O), i.e.
# kernel A without dP and dQ: one Q K^T pass, the only matmul-sized product. Grid
# (nqb * NT, HQ, B). Inputs q, k, o, dout, scale. Outputs lse, dl.
# Q rows live in registers (16 32-bit registers at d=128: no dO / dQ state here).
# TR (st_tr): stage K transposed (the only use of K here is K^T), as MLX's forward does.
_ST_SRC = _PRO + """
    constexpr int BQ = NSG * 8;
    constexpr int KF = BK / 8;
    constexpr int LDT = BK + PAD;
    threadgroup T Ks[TR ? HD * LDT : BK * LD];

    const uint nqb = (SEQ + BQ - 1) / BQ;
    const uint qb = nqb - 1 - threadgroup_position_in_grid.x;   // heaviest (last) blocks first
    const uint h = threadgroup_position_in_grid.y;
    const uint b = threadgroup_position_in_grid.z;
    const ulong bh = (ulong)b * HQ + h;
    const device T* Qh = q + b * q_sb + h * q_sh;
    const device T* Gh = dout + b * dout_sb + h * dout_sh;
    const device T* Oh = o + b * o_sb + h * o_sh;
    const device T* Kh = k + b * k_sb + (h / G) * k_sh;

    const uint q0 = qb * BQ;
    const uint r0 = q0 + sg * 8;
    const uint row = r0 + fm;
    const bool rv = row < SEQ;

    fragT qf[DF];
    float dsum = 0.0f;
    UNROLL for (int c = 0; c < DF; c++) {
        vec<T, 2> qv = vec<T, 2>(0), gv = vec<T, 2>(0), ov = vec<T, 2>(0);
        if (rv) {
            qv = ld2(Qh + row * q_st, c * 8 + fn, q_sc, q_u);
            gv = ld2(Gh + row * dout_st, c * 8 + fn, dout_sc, dout_u);
            ov = ld2(Oh + row * o_st, c * 8 + fn, o_sc, o_u);
        }
        el(qf[c]) = qv;
        dsum += float(gv.x) * float(ov.x) + float(gv.y) * float(ov.y);
    }
    dsum += simd_shuffle_xor(dsum, 1);
    dsum += simd_shuffle_xor(dsum, 8);

    float m = -INFINITY, l = 0.0f;
    const uint qlast = min(q0 + BQ, (uint)SEQ) - 1;
    const uint nkb = qlast / BK + 1;
    for (uint kb = 0; kb < nkb; kb++) {
        const uint k0 = kb * BK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (TR) {
            stage_t<T, BK, HD, LDT, NT, SEQ>(Ks, Kh, k0, tid, k_st, k_sc, k_u);
        } else {
            for (uint i = tid; i < BK * RCH; i += NT) {
                const uint r = i / RCH, cc = (i % RCH) * CH;
                uint4 kx = uint4(0);
                if (k0 + r < SEQ) kx = ld16(Kh + (k0 + r) * k_st, cc, k_sc, k_u);
                *(threadgroup uint4*)(Ks + r * LD + cc) = kx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 > r0 + 7) continue;

        fragF s[KF];
        UNROLL for (int n = 0; n < KF; n++) s[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        UNROLL for (int c = 0; c < DF; c++) {
            UNROLL for (int n = 0; n < KF; n++) {
                fragT kt;   // element (i, j) = K[n*8 + j][c*8 + i]
                if (TR) {
                    el(kt) = *(const threadgroup vec<T, 2>*)(Ks + (c * 8 + fm) * LDT + n * 8 + fn);
                } else {
                    const threadgroup T* kp = Ks + (n * 8 + fn) * LD + c * 8 + fm;
                    el(kt) = vec<T, 2>(kp[0], kp[LD]);
                }
                simdgroup_multiply_accumulate(s[n], qf[c], kt, s[n]);
            }
        }

        const bool msk = k0 + BK - 1 > r0;
        float mn = m;
        UNROLL for (int n = 0; n < KF; n++) {
            thread vec<float, 2>& e = el(s[n]);
            UNROLL for (int t = 0; t < 2; t++) {
                float x = e[t] * sl2;
                if (msk && k0 + n * 8 + fn + t > row) x = -INFINITY;
                e[t] = x;
                mn = max(mn, x);
            }
        }
        mn = max(mn, simd_shuffle_xor(mn, 1));
        mn = max(mn, simd_shuffle_xor(mn, 8));
        const float ms = mn == -INFINITY ? 0.0f : mn;
        float rs = 0.0f;
        UNROLL for (int n = 0; n < KF; n++) {
            thread vec<float, 2>& e = el(s[n]);
            rs += exp2(e[0] - ms) + exp2(e[1] - ms);
        }
        rs += simd_shuffle_xor(rs, 1);
        rs += simd_shuffle_xor(rs, 8);
        l = l * exp2(m - ms) + rs;
        m = mn;
    }

    if (rv && (lane & 9) == 0) {
        lse[bh * SEQ + row] = m + log2(l);
        dl[bh * SEQ + row] = dsum;
    }
"""

# Forward kernel (fwd="own"): O and L in one pass, so the backward needs no L pass
# at all. Shaped like MLX's steel forward at d=128 (8 query rows per simdgroup, K
# staged transposed, V row-major, small KV block) but with Q held in registers and
# K, V staged together. P V runs on fp32 fragments (P unrounded), as MLX's WN=1
# forward does. Grid (nqb * NT, HQ, B). Inputs q, k, v, scale. Outputs out, lse.
_FWD_SRC = _PRO + """
    constexpr int BQ = NSG * 8;
    constexpr int KF = BK / 8;
    constexpr int LDT = BK + PAD;
    threadgroup T Ks[TR ? HD * LDT : BK * LD];
    threadgroup T Vs[BK * LD];

    const uint nqb = (SEQ + BQ - 1) / BQ;
    const uint qb = nqb - 1 - threadgroup_position_in_grid.x;   // heaviest (last) blocks first
    const uint h = threadgroup_position_in_grid.y;
    const uint b = threadgroup_position_in_grid.z;
    const ulong bh = (ulong)b * HQ + h;
    const uint hk = h / G;
    const device T* Qh = q + b * q_sb + h * q_sh;
    const device T* Kh = k + b * k_sb + hk * k_sh;
    const device T* Vh = v + b * v_sb + hk * v_sh;

    const uint q0 = qb * BQ;
    const uint r0 = q0 + sg * 8;
    const uint row = r0 + fm;
    const bool rv = row < SEQ;

    fragT qf[DF];
    UNROLL for (int c = 0; c < DF; c++) {
        vec<T, 2> qv = vec<T, 2>(0);
        if (rv) qv = ld2(Qh + row * q_st, c * 8 + fn, q_sc, q_u);
        el(qf[c]) = qv;
    }
    fragF acc[DF];
    UNROLL for (int c = 0; c < DF; c++) acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m = -INFINITY, l = 0.0f;

    const uint qlast = min(q0 + BQ, (uint)SEQ) - 1;
    const uint nkb = qlast / BK + 1;
    for (uint kb = 0; kb < nkb; kb++) {
        const uint k0 = kb * BK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < BK * RCH; i += NT) {
            const uint r = i / RCH, cc = (i % RCH) * CH;
            uint4 kx = uint4(0), vx = uint4(0);
            if (k0 + r < SEQ) {
                if (!TR) kx = ld16(Kh + (k0 + r) * k_st, cc, k_sc, k_u);
                vx = ld16(Vh + (k0 + r) * v_st, cc, v_sc, v_u);
            }
            if (!TR) *(threadgroup uint4*)(Ks + r * LD + cc) = kx;
            *(threadgroup uint4*)(Vs + r * LD + cc) = vx;
        }
        if (TR) stage_t<T, BK, HD, LDT, NT, SEQ>(Ks, Kh, k0, tid, k_st, k_sc, k_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 > r0 + 7) continue;

        fragF s[KF];
        UNROLL for (int n = 0; n < KF; n++) s[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        UNROLL for (int c = 0; c < DF; c++) {
            UNROLL for (int n = 0; n < KF; n++) {
                fragT kt;   // element (i, j) = K[n*8 + j][c*8 + i]
                if (TR) {
                    el(kt) = *(const threadgroup vec<T, 2>*)(Ks + (c * 8 + fm) * LDT + n * 8 + fn);
                } else {
                    const threadgroup T* kp = Ks + (n * 8 + fn) * LD + c * 8 + fm;
                    el(kt) = vec<T, 2>(kp[0], kp[LD]);
                }
                simdgroup_multiply_accumulate(s[n], qf[c], kt, s[n]);
            }
        }

        const bool msk = k0 + BK - 1 > r0;
        float mn = m;
        UNROLL for (int n = 0; n < KF; n++) {
            thread vec<float, 2>& e = el(s[n]);
            UNROLL for (int t = 0; t < 2; t++) {
                float x = e[t] * sl2;
                if (msk && k0 + n * 8 + fn + t > row) x = -INFINITY;
                e[t] = x;
                mn = max(mn, x);
            }
        }
        mn = max(mn, simd_shuffle_xor(mn, 1));
        mn = max(mn, simd_shuffle_xor(mn, 8));
        const float ms = mn == -INFINITY ? 0.0f : mn;
        const float alpha = exp2(m - ms);
        m = mn;
        float rs = 0.0f;
        UNROLL for (int n = 0; n < KF; n++) {
            thread vec<float, 2>& e = el(s[n]);
            e[0] = exp2(e[0] - ms);
            e[1] = exp2(e[1] - ms);
            rs += e[0] + e[1];
        }
        rs += simd_shuffle_xor(rs, 1);
        rs += simd_shuffle_xor(rs, 8);
        l = l * alpha + rs;

        // O_acc = alpha * O_acc + P V   (P in fp32, V fragments widened to fp32)
        UNROLL for (int c = 0; c < DF; c++) {
            el(acc[c]) *= alpha;
            UNROLL for (int n = 0; n < KF; n++) {
                fragF vf;   // element (i, j) = V[n*8 + i][c*8 + j]
                const vec<T, 2> vv = *(const threadgroup vec<T, 2>*)(Vs + (n * 8 + fm) * LD + c * 8 + fn);
                el(vf) = vec<float, 2>(float(vv.x), float(vv.y));
                simdgroup_multiply_accumulate(acc[c], s[n], vf, acc[c]);
            }
        }
    }

    if (rv) {
        const float inv = 1.0f / l;
        device T* orow = out + bh * SEQ * HD + row * HD;
        UNROLL for (int c = 0; c < DF; c++) {
            thread vec<float, 2>& e = el(acc[c]);
            *(device vec<T, 2>*)(orow + c * 8 + fn) = vec<T, 2>(T(e[0] * inv), T(e[1] * inv));
        }
        if ((lane & 9) == 0) lse[bh * SEQ + row] = m + log2(l);
    }
"""

# D = rowsum(dO * O) in fp32 (fwd="own" + dq_mode="atomic", where no stats kernel runs).
# One simdgroup per row. Grid (rows * 32, 1, 1). Inputs o, dout. Output dl.
_ROWDOT_SRC = """
    const uint r = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    if (r >= ROWS) return;
    const uint t = r % SEQ, bh = r / SEQ, h = bh % HQ, b = bh / HQ;
    const device T* orow = o + b * o_sb + h * o_sh + t * o_st;
    const device T* grow = dout + b * dout_sb + h * dout_sh + t * dout_st;
    float acc = 0.0f;
    for (uint c = lane; c < HD; c += 32) acc += float(orow[c * o_sc]) * float(grow[c * dout_sc]);
    acc = simd_sum(acc);
    if (lane == 0) dl[r] = acc;
"""

# Tuning knobs, per input dtype.
#   dq_mode: "recompute" = kernel A (dQ + L + D: S, dP, dS K) then kernel B (dK, dV: S, dP,
#            P^T dO, dS^T Q), 7 matmul-sized products; "atomic" = stats kernel (L, D: S only)
#            then the fused kernel B (dK, dV and dQ via fp32 atomics: S, dP, P^T dO, dS^T Q,
#            dS K), 6 products. Atomic dQ is not bitwise deterministic run to run.
#   dq_nsg:  simdgroups per threadgroup in kernel A; query block BQ = 8 * dq_nsg rows
#   dq_bk:   KV block (rows of K/V staged in threadgroup memory per step) in kernel A, multiple of 8
#   dq_reg:  kernel A keeps its Q / dO rows in registers (True) or re-reads them from device memory
#   dq_tr:   kernel A transposed staging: 0 none, 1 V^T, 2 V^T and a K^T copy (see _DQ_SRC)
#   dkv_nsg: simdgroups per threadgroup in kernel B; KV block BKV = 8 * dkv_nsg rows. In atomic
#            mode this also sets the atomic count (one add per dQ element per KV block).
#   dkv_bq:  query block (rows of Q/dO staged per step) in kernel B, multiple of 8
#   dkv_reg: kernel B keeps its K / V rows in registers (True) or re-reads them from device memory
#   dkv_tr:  kernel B also stages transposed Q / dO copies for S^T, dP^T (bool)
#   dkv_kvtg: kernel B stages its own K (1) or K and V (2) rows in threadgroup memory once,
#            instead of re-reading fragments from device memory (0). Ignored if dkv_reg.
#   st_nsg, st_bk, st_tr: the stats kernel (atomic mode): simdgroups (BQ = 8 * st_nsg), KV block,
#            and whether K is staged transposed.
#   fwd:     "sdpa" = forward is MLX's SDPA (O only); "own" = our forward kernel (_FWD_SRC),
#            which also writes L. With dq_mode="atomic" the backward then skips the stats
#            kernel (D comes from a row-dot kernel): 5 matmul-sized backward products.
#            With dq_mode="recompute" kernel A recomputes L anyway (own L unused).
#   fwd_nsg, fwd_bk, fwd_tr: our forward: simdgroups (BQ = 8 * fwd_nsg), KV block, K transposed.
#   strided: True = every kernel reads q, k, v, o and dO through their strides (no copy for the
#            transposed [B, T, H, d] views mlx-lm passes, or any other layout); False = MLX copies
#            each non-row-contiguous input to [B, H, T, d] before the kernels run (the old path).
#            See _views. Layouts with last-dim stride != 1 or 16-byte-misaligned rows still run
#            without a copy, through scalar gathers (slow but correct).
# Threadgroup memory (bytes, item = dtype size, ld = d + 16/item, pad = 16/item) must be <= 32 KiB:
#   A:     item * (dq_bk * ld + (dq_tr ? d * (dq_bk + pad) : dq_bk * ld) + (dq_tr == 2) * d * (dq_bk + pad))
#   B:     item * (2 * dkv_bq * ld + dkv_tr * 2 * d * (dkv_bq + pad) + min(dkv_kvtg, 2) * 8 * dkv_nsg * ld
#                  + atomic * dkv_bq * (8 * dkv_nsg + pad)) + 8 * dkv_bq
#   stats: item * (st_tr ? d * (st_bk + pad) : st_bk * ld)
#   fwd:   item * ((fwd_tr ? d * (fwd_bk + pad) : fwd_bk * ld) + fwd_bk * ld)
# Defaults from a sweep on an M4 at Qwen3-0.6B shapes (bf16, d=128, T=4096): keeping Q/dO or K/V
# rows in registers (dq_reg / dkv_reg = True) spilled and cost ~20% each; re-reading them is faster.
# The dq_mode / *_tr / dkv_kvtg / st_* variants are untimed so far; defaults keep the timed path.
_DEFAULT = dict(dq_mode="recompute", dq_nsg=4, dq_bk=32, dq_reg=False, dq_tr=0,
                dkv_nsg=4, dkv_bq=16, dkv_reg=False, dkv_tr=False, dkv_kvtg=0,
                st_nsg=4, st_bk=32, st_tr=True,
                fwd="sdpa", fwd_nsg=4, fwd_bk=16, fwd_tr=True, strided=True)
CONFIG = {
    mx.bfloat16: dict(_DEFAULT),
    mx.float16: dict(_DEFAULT),
    mx.float32: dict(_DEFAULT, dq_bk=16, dkv_bq=16),
}
TG_MEM_LIMIT = 32768


def set_config(dtype=mx.bfloat16, **kw):
    """Change tuning knobs for one dtype, e.g. set_config(mx.bfloat16, dq_bk=16, dkv_bq=32).

    Takes effect on the next (traced) call; an mx.compile'd function traced earlier
    keeps the config it was traced with.
    """
    unknown = set(kw) - set(_DEFAULT)
    if unknown:
        raise ValueError(f"unknown knobs {sorted(unknown)}")
    CONFIG[dtype].update(kw)


# Per-input layout views, spliced in after _PRO. For each input X the kernel body uses
#   X_sb, X_sh, X_st, X_sc   batch, head, sequence and last-dim strides (elements)
#   X_u                      fast path: X_sc == 1, batch / head / seq strides and the
#                            base pointer 16-byte aligned (else ld2 / ld16 gather scalars)
# strided=False: the row-contiguous layout as compile-time constants (MLX copies non-contiguous
# inputs first, as before); the loads fold to the plain vector loads. strided=True: the strides
# MLX passes for each input (X_strides, int64, read at run time: one compiled kernel serves every
# layout) and no copy.
_STRIDED = {"q": "HQ", "k": "HKV", "v": "HKV", "o": "HQ", "dout": "HQ"}


def _views(names, strided, flags=True):
    lines = []
    for x in names:
        nh = _STRIDED[x]
        if strided:
            lines.append(f"    const long {x}_sb = {x}_strides[0], {x}_sh = {x}_strides[1], "
                         f"{x}_st = {x}_strides[2], {x}_sc = {x}_strides[3];")
            if flags:
                lines.append(f"    const bool {x}_u = {x}_sc == 1 && (({x}_sb | {x}_sh | {x}_st) & (CH - 1)) == 0"
                             f" && ((ulong){x} & 15) == 0;")
        else:
            lines.append(f"    constexpr long {x}_sb = (long){nh} * SEQ * HD, {x}_sh = (long)SEQ * HD;")
            lines.append(f"    constexpr int {x}_st = HD, {x}_sc = 1;")
            if flags:
                lines.append(f"    constexpr bool {x}_u = true;")
    return "\n".join(lines) + "\n"


def _src(body, names, strided):
    """Kernel source: _PRO, the layout views of the strided inputs, then the body."""
    assert body.startswith(_PRO)
    return _PRO + _views(names, strided) + body[len(_PRO):]


_kernels = {}


def _get_kernels(strided):
    if strided not in _kernels:
        sfx = "_s" if strided else ""
        mk = lambda name, ins, outs, src: mx.fast.metal_kernel(
            name=f"arena_attn_dev_{name}{sfx}", input_names=ins, output_names=outs, source=src,
            header=_HEADER, ensure_row_contiguous=not strided)
        qkvg = ["q", "k", "v", "dout"]
        _kernels[strided] = dict(
            dq=mk("bwd_dq", ["q", "k", "v", "o", "dout", "scale"], ["dq", "lse", "dl"],
                  _src(_DQ_SRC, ["q", "k", "v", "o", "dout"], strided)),
            dkv=mk("bwd_dkv", qkvg + ["lse", "dl", "scale"], ["dk", "dv"],
                   "#define DQ_ATOMIC 0\n" + _src(_DKV_SRC, qkvg, strided)),
            dkvq=mk("bwd_dkvq", qkvg + ["lse", "dl", "scale"], ["dk", "dv", "dqa"],
                    "#define DQ_ATOMIC 1\n" + _src(_DKV_SRC, qkvg, strided)),
            st=mk("bwd_stats", ["q", "k", "o", "dout", "scale"], ["lse", "dl"],
                  _src(_ST_SRC, ["q", "k", "o", "dout"], strided)),
            fwd=mk("fwd", ["q", "k", "v", "scale"], ["out", "lse"],
                   _src(_FWD_SRC, ["q", "k", "v"], strided)),
            rowdot=mk("rowdot", ["o", "dout"], ["dl"],
                      _views(["o", "dout"], strided, flags=False) + _ROWDOT_SRC),
        )
    return _kernels[strided]


def _check(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("expected q [B, Hq, T, d], k / v [B, Hkv, T, d]")
    B, Hq, T, d = q.shape
    if k.shape != v.shape or k.shape[0] != B or k.shape[2] != T or k.shape[3] != d:
        raise ValueError(f"shape mismatch q {q.shape} k {k.shape} v {v.shape} (needs equal q/kv length)")
    if Hq % k.shape[1]:
        raise ValueError("Hq must be a multiple of Hkv")
    if not (q.dtype == k.dtype == v.dtype) or q.dtype not in CONFIG:
        raise ValueError(f"q, k, v must share one of {list(CONFIG)} (got {q.dtype}, {k.dtype}, {v.dtype})")
    item = q.dtype.size
    if d % 8 or (d * item) % 16:
        raise ValueError(f"head dim {d} must be a multiple of 8 (and d * itemsize a multiple of 16)")


def _tg_bytes(cfg, d, item):
    """Threadgroup memory of (kernel A, kernel B, stats kernel) under cfg."""
    ld, pad = d + 16 // item, 16 // item
    bk, tr = cfg["dq_bk"], cfg["dq_tr"]
    a = bk * ld + (d * (bk + pad) if tr >= 1 else bk * ld) + (d * (bk + pad) if tr >= 2 else 0)
    bq, bkv = cfg["dkv_bq"], 8 * cfg["dkv_nsg"]
    kvtg = 0 if cfg["dkv_reg"] else cfg["dkv_kvtg"]
    b = (2 * bq * ld + (2 * d * (bq + pad) if cfg["dkv_tr"] else 0) + min(kvtg, 2) * bkv * ld
         + (bq * (bkv + pad) if cfg["dq_mode"] == "atomic" else 0))
    sbk = cfg["st_bk"]
    s = d * (sbk + pad) if cfg["st_tr"] else sbk * ld
    fbk = cfg["fwd_bk"]
    f = (d * (fbk + pad) if cfg["fwd_tr"] else fbk * ld) + fbk * ld
    return a * item, b * item + 8 * bq, s * item, f * item


def attention_fwd(q, k, v, scale):
    """Our causal GQA forward (fwd="own"). Returns (O, L), L the log2-domain logsumexp
    of the scaled scores, fp32 [B, Hq, T]."""
    _check(q, k, v)
    B, Hq, T, d = q.shape
    dt = q.dtype
    cfg = CONFIG[dt]
    if cfg["fwd_bk"] % 8:
        raise ValueError("fwd_bk must be a multiple of 8")
    tg = _tg_bytes(cfg, d, dt.size)[3]
    if tg > TG_MEM_LIMIT:
        raise ValueError(f"forward tile config needs {tg} > {TG_MEM_LIMIT} bytes of threadgroup memory")
    nsg = cfg["fwd_nsg"]
    nt = nsg * 32
    nqb = -(-T // (8 * nsg))
    o, lse = _get_kernels(bool(cfg["strided"]))["fwd"](
        inputs=[q, k, v, mx.array([scale], dtype=mx.float32)],
        template=[("T", dt), ("HD", d), ("SEQ", T), ("HQ", Hq), ("HKV", k.shape[1]),
                  ("NSG", nsg), ("BK", cfg["fwd_bk"]), ("TR", bool(cfg["fwd_tr"]))],
        grid=(nqb * nt, Hq, B), threadgroup=(nt, 1, 1),
        output_shapes=[q.shape, (B, Hq, T)], output_dtypes=[dt, mx.float32])
    return o, lse


def attention_bwd(q, k, v, o, do, scale, return_stats=False, lse=None):
    """FlashAttention-2 backward for causal GQA attention. Returns (dq, dk, dv).

    o is the forward output, do its cotangent. With return_stats=True also returns
    (L, D): L = log2-domain logsumexp of the scaled scores (natural-log lse = L * ln 2),
    D = rowsum(dO * O); both fp32 [B, Hq, T]. lse: L from attention_fwd; with
    dq_mode="atomic" it replaces the stats kernel (ignored with "recompute").
    """
    _check(q, k, v)
    B, Hq, T, d = q.shape
    Hkv = k.shape[1]
    dt = q.dtype
    cfg = CONFIG[dt]
    item = dt.size
    mode = cfg["dq_mode"]
    if mode not in ("recompute", "atomic"):
        raise ValueError(f"dq_mode must be 'recompute' or 'atomic' (got {mode!r})")
    nsg_a, bk_a, nsg_b, bq_b = cfg["dq_nsg"], cfg["dq_bk"], cfg["dkv_nsg"], cfg["dkv_bq"]
    nsg_s, bk_s = cfg["st_nsg"], cfg["st_bk"]
    if bk_a % 8 or bq_b % 8 or bk_s % 8:
        raise ValueError("dq_bk, dkv_bq and st_bk must be multiples of 8")
    if cfg["dq_tr"] not in (0, 1, 2) or cfg["dkv_kvtg"] not in (0, 1, 2):
        raise ValueError("dq_tr and dkv_kvtg must be 0, 1 or 2")
    tg_a, tg_b, tg_s, _ = _tg_bytes(cfg, d, item)
    if max(tg_b, tg_s if mode == "atomic" else 0, tg_a if mode == "recompute" else 0) > TG_MEM_LIMIT:
        raise ValueError(f"tile config {cfg} needs more than {TG_MEM_LIMIT} bytes of threadgroup memory "
                         f"(kernel A {tg_a}, kernel B {tg_b}, stats {tg_s})")
    o = o.astype(dt)
    do = do.astype(dt)
    sc = mx.array([scale], dtype=mx.float32)
    strided = bool(cfg["strided"])
    ker = _get_kernels(strided)
    if strided and lse is not None and mode == "atomic":
        # The strided kernels read lse / dl flat (they are our own row-contiguous outputs);
        # a caller's lse might not be. No copy when it already is row-contiguous.
        lse = mx.contiguous(lse)
    common = [("T", dt), ("HD", d), ("SEQ", T), ("HQ", Hq), ("HKV", Hkv)]

    if mode == "recompute":
        nt_a = nsg_a * 32
        nqb = -(-T // (8 * nsg_a))
        dq, lse, dl = ker["dq"](
            inputs=[q, k, v, o, do, sc],
            template=common + [("NSG", nsg_a), ("BK", bk_a), ("PRIV_REG", bool(cfg["dq_reg"])),
                               ("TR", int(cfg["dq_tr"]))],
            grid=(nqb * nt_a, Hq, B), threadgroup=(nt_a, 1, 1),
            output_shapes=[q.shape, (B, Hq, T), (B, Hq, T)], output_dtypes=[dt, mx.float32, mx.float32])
    elif lse is not None:
        rows = B * Hq * T
        dl = ker["rowdot"](
            inputs=[o, do], template=[("T", dt), ("HD", d), ("ROWS", rows), ("SEQ", T), ("HQ", Hq)],
            grid=(rows * 32, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(B, Hq, T)], output_dtypes=[mx.float32])[0]
    else:
        nt_s = nsg_s * 32
        nqb = -(-T // (8 * nsg_s))
        lse, dl = ker["st"](
            inputs=[q, k, o, do, sc],
            template=common + [("NSG", nsg_s), ("BK", bk_s), ("TR", bool(cfg["st_tr"]))],
            grid=(nqb * nt_s, Hq, B), threadgroup=(nt_s, 1, 1),
            output_shapes=[(B, Hq, T), (B, Hq, T)], output_dtypes=[mx.float32, mx.float32])

    nt_b = nsg_b * 32
    nkb = -(-T // (8 * nsg_b))
    tmpl_b = common + [("NSG", nsg_b), ("BQ", bq_b), ("PRIV_REG", bool(cfg["dkv_reg"])),
                       ("TR", bool(cfg["dkv_tr"])), ("KVTG", 0 if cfg["dkv_reg"] else int(cfg["dkv_kvtg"]))]
    if mode == "recompute":
        dk, dv = ker["dkv"](
            inputs=[q, k, v, do, lse, dl, sc], template=tmpl_b,
            grid=(nkb * nt_b, Hkv, B), threadgroup=(nt_b, 1, 1),
            output_shapes=[k.shape, v.shape], output_dtypes=[dt, dt])
    else:
        # init_value zero-fills all three outputs (dk / dv are then fully overwritten).
        dk, dv, dqa = ker["dkvq"](
            inputs=[q, k, v, do, lse, dl, sc], template=tmpl_b,
            grid=(nkb * nt_b, Hkv, B), threadgroup=(nt_b, 1, 1),
            output_shapes=[k.shape, v.shape, q.shape], output_dtypes=[dt, dt, mx.float32], init_value=0)
        dq = dqa.astype(dt)
    if return_stats:
        return dq, dk, dv, (lse, dl)
    return dq, dk, dv


_fns = {}


def _make(scale):
    @mx.custom_function
    def attn(q, k, v):
        T = q.shape[2]
        if T <= 8:
            # Under grad tracing MLX builds SDPA with an extra logsumexp output (for
            # its own vjp), which its vector kernel (T <= 8) refuses to produce, even
            # inside a custom_function. Tiny T: plain ops.
            G = q.shape[1] // k.shape[1]
            kk, vv = (mx.repeat(x, G, axis=1) if G > 1 else x for x in (k, v))
            s = (q.astype(mx.float32) @ kk.astype(mx.float32).transpose(0, 1, 3, 2)) * scale
            s = mx.where(mx.tril(mx.ones((T, T), dtype=mx.bool_)), s, -mx.inf)
            return (mx.softmax(s, axis=-1) @ vv.astype(mx.float32)).astype(q.dtype)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")

    @attn.vjp
    def attn_vjp(primals, cotangent, output):
        q, k, v = primals
        if isinstance(cotangent, (list, tuple)):
            cotangent = cotangent[0]
        if isinstance(output, (list, tuple)):
            output = output[0]
        return attention_bwd(q, k, v, output, cotangent, scale)

    return attn


def _make_own(scale):
    # fwd="own": the forward returns (O, L); the vjp gets L back as a forward output.
    @mx.custom_function
    def attn(q, k, v):
        return attention_fwd(q, k, v, scale)

    @attn.vjp
    def attn_vjp(primals, cotangents, outputs):
        q, k, v = primals
        o, lse = outputs
        return attention_bwd(q, k, v, o, cotangents[0], scale, lse=lse)

    return attn


def attention(q, k, v, scale):
    """Causal GQA attention; q [B, Hq, T, d], k / v [B, Hkv, T, d]. Metal FA-2 backward."""
    _check(q, k, v)
    scale = float(scale)
    fwd = CONFIG[q.dtype]["fwd"]
    if fwd not in ("sdpa", "own"):
        raise ValueError(f"fwd must be 'sdpa' or 'own' (got {fwd!r})")
    key = (scale, fwd)
    if key not in _fns:
        _fns[key] = _make(scale) if fwd == "sdpa" else _make_own(scale)
    if fwd == "own":
        return _fns[key](q, k, v)[0]
    return _fns[key](q, k, v)

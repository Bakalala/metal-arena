"""Cut cross-entropy for MLX: fused LM head + cross-entropy that never materialises [N, V].

    from arena.cce import make_cce
    ce = make_cce()                    # trainable head (full fine-tune, tied embeddings)
    loss = ce(h, W, targets)           # h [N, D], W [V, D], targets [N] int -> mean CE (fp32 scalar)
    ce = make_cce(head_grad=False)     # frozen head (LoRA): no dW work, W's cotangent is zeros
    ce = make_cce(reduction="none")    # per-token losses [N] (multiply by a mask, sum, divide)

After Wijmans et al., "Cut Your Losses in Large-Vocabulary Language Models" (Apple,
2024; github.com/apple/ml-cross-entropy). Metal kernels via mx.fast.metal_kernel, no
mx.eval inside, so it works under mx.compile and mx.value_and_grad. The forward's
logsumexp reaches the vjp as a second custom_function output (as arena/attention.py
does with L), so there is no Python-side stash.

Kernels (each tile is a GEMM tile computed with 8x8 simdgroup MMA, fp32 accumulators,
operands in the input dtype; layout and fragment helpers as in arena/attention.py):

  logits tile (shared by all kernels): a threadgroup of WM x WN simdgroups computes
      S = h[m0 : m0+BM] . W[n0 : n0+BN]^T,  BM = 8*TM*WM, BN = 8*TN*WN,
      each simdgroup an (8 TM) x (8 TN) sub-tile. The reduction over D runs in chunks
      of BK: an h chunk [BM, BK] and a W chunk [BN, BK] are staged in threadgroup
      memory (rows padded by 16 bytes), then BK/8 MMA steps.

  fwd   grid (ceil(N/BM), SPLITS). One threadgroup per (row block, vocab split); it
        loops over the vocab blocks of its split. Each lane keeps an online
        (max, sumexp) for each of its TM rows over the columns it holds (no shuffles
        in the loop); lanes / simdgroups are combined once at the end and the split's
        logsumexp is written to lse_part [SPLITS, N]. The lane that holds a row's
        target column writes the target logit (one writer per row). The splits are
        combined by mx.logsumexp over [SPLITS, N] (tiny).

  dh    grid (ceil(N/BM), DH_SPLITS). One threadgroup per (row block, vocab split),
        looping over the split's vocab blocks: recompute S, then
        G = (exp(S - lse) - onehot) * cot_row (fp32 math, rounded to the input dtype
        into threadgroup memory), then dh[m0 : m0+BM, :] += G . W[n0 : n0+BN, :].
        The threadgroup owns its rows, so the [BM, D] accumulator is a plain fp32
        read-modify-write in device memory (no atomics; D = 1024 is too wide to keep
        in registers). Per-split partials [DH_SPLITS, N, D] fp32 are summed by MLX.

  dw    (bwd="split") grid (SLOTS,): persistent threadgroups; slot p takes vocab
        blocks p, p + SLOTS, ... and for each loops over all row blocks: recompute S,
        G^T into threadgroup memory, dW[n0 : n0+BN, :] += G^T . h[m0 : m0+BM, :].
        The fp32 [BN, D] accumulator lives in a per-slot scratch [SLOTS, BN, D]
        (16 MiB at the defaults and Qwen3 shapes); the last row block writes dW
        directly in W's dtype. So there is no [V, D] fp32 buffer. No atomics:
        deterministic. Costs one more logits recompute than "atomic".

  fused (bwd="atomic") grid (ceil(N/BM), DH_SPLITS): the dh kernel that also adds
        G^T . h into an fp32 [V, D] buffer with relaxed float atomics (3 matmul-sized
        products instead of 4, but a [V, D] fp32 buffer plus its cast, and dW
        summation order varies run to run).

  head_grad=False: only the dh kernel runs.

  Gradient filtering (filter_eps > 0, off by default): in the backward, a tile whose
  |p - onehot| are all below filter_eps (rows with a zero cotangent ignored) skips its
  dh / dW products (the logits recompute is still paid). CCE uses 2**-12 for bf16.
  Not exact.

Matmul-sized products (2*N*V*D flops each): forward 1; backward split 4 (dh: S, G W;
dW: S, G^T h), atomic 3, frozen head 2. Naive autodiff: 1 + 2.

Limitations: D * itemsize % 16 == 0 and D % BK == 0; no ignore_index (use
reduction="none" with a mask); no logit soft-capping / bias; logits are kept in fp32
(not rounded to the input dtype as h @ W.T in bf16 would be).
"""
from __future__ import annotations

import mlx.core as mx

_HEADER = """
#include <metal_simdgroup_matrix>
#include <metal_atomic>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")

template <typename U>
inline thread vec<U, 2>& el(thread simdgroup_matrix<U, 8, 8>& m) {
    return reinterpret_cast<thread vec<U, 2>&>(m.thread_elements());
}
"""

# Common prologue. Template constants: T (dtype), D, V, WM, WN, TM, TN, BK.
# Runtime: N = number of rows (tgt_shape[0]), so a new sequence length needs no new kernel.
_PRO = """
    const uint N = (uint)tgt_shape[0];
    const uint tid = thread_position_in_threadgroup.x;
    const ushort sg = simdgroup_index_in_threadgroup;
    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    constexpr int NSG = WM * WN;
    constexpr int NT = NSG * 32;
    constexpr int BM = 8 * TM * WM;
    constexpr int BN = 8 * TN * WN;
    constexpr int PAD = 16 / sizeof(T);
    constexpr int CH = 16 / sizeof(T);        // elements per 16-byte chunk
    constexpr int LDK = BK + PAD;
    constexpr int KCH = BK / CH;
    constexpr uint NVB = (V + BN - 1) / BN;
    const ushort sgm = sg / WN, sgn = sg % WN;
    const uint sm = sgm * 8 * TM, sn = sgn * 8 * TN;
    typedef simdgroup_matrix<T, 8, 8> fragT;
    typedef simdgroup_matrix<float, 8, 8> fragF;
    threadgroup T As[BM * LDK];
    threadgroup T Bs[BN * LDK];
"""

# s[TM][TN] = h[m0 : m0+BM] . W[n0 : n0+BN]^T (this simdgroup's sub-tile). Rows >= N and
# vocab rows >= V are staged as zeros. Starts with a barrier, so threadgroup buffers
# written after the previous tile's last read are safe to overwrite.
_LOGITS = """
    UNROLL for (int i = 0; i < TM; i++)
        UNROLL for (int j = 0; j < TN; j++) s[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < D; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint x = tid; x < (BM + BN) * KCH; x += NT) {
            const uint r = x / KCH, cc = (x % KCH) * CH;
            uint4 val = uint4(0);
            if (r < BM) {
                if (m0 + r < N) val = *(const device uint4*)(h + (ulong)(m0 + r) * D + k0 + cc);
                *(threadgroup uint4*)(As + r * LDK + cc) = val;
            } else {
                const uint rr = r - BM;
                if (n0 + rr < V) val = *(const device uint4*)(W + (ulong)(n0 + rr) * D + k0 + cc);
                *(threadgroup uint4*)(Bs + rr * LDK + cc) = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (int kk = 0; kk < BK / 8; kk++) {
            fragT a[TM], b[TN];
            UNROLL for (int i = 0; i < TM; i++)
                el(a[i]) = *(const threadgroup vec<T, 2>*)(As + (sm + i * 8 + fm) * LDK + kk * 8 + fn);
            UNROLL for (int j = 0; j < TN; j++) {   // W^T fragment: element (r, c) = W[n0 + sn + 8j + c][k0 + 8kk + r]
                const threadgroup T* bp = Bs + (sn + j * 8 + fn) * LDK + kk * 8 + fm;
                el(b[j]) = vec<T, 2>(bp[0], bp[LDK]);
            }
            UNROLL for (int i = 0; i < TM; i++)
                UNROLL for (int j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(s[i][j], a[i], b[j], s[i][j]);
        }
    }
"""

# Per-row backward values of this lane's TM rows for row block m0.
_ROWS = """
    float lse_i[TM], rs_i[TM];
    uint tg_i[TM];
    UNROLL for (int i = 0; i < TM; i++) {
        const uint row = m0 + sm + i * 8 + fm;
        const bool rv = row < N;
        lse_i[i] = rv ? lse[row] : 0.0f;
        rs_i[i] = rv ? rsc[row] : 0.0f;
        tg_i[i] = rv ? (uint)tgt[row] : 0xFFFFFFFFu;
    }
"""

# G = (exp(S - lse) - onehot) * cot_row, written to threadgroup memory: GT == 0 as
# Gs[m][v] (row-major, ld LDG), GT == 1 as Gt[v][m] (ld LDGT). Sets `sig` (filtering).
_G = """
    bool sig = false;
    UNROLL for (int i = 0; i < TM; i++) {
        UNROLL for (int j = 0; j < TN; j++) {
            thread vec<float, 2>& e = el(s[i][j]);
            float gg[2];
            UNROLL for (int t = 0; t < 2; t++) {
                const uint col = n0 + sn + j * 8 + fn + t;
                const float p = col < V ? exp(e[t] - lse_i[i]) : 0.0f;
                const float g = p - (col == tg_i[i] ? 1.0f : 0.0f);
                if (FILTER) sig = sig || (rs_i[i] != 0.0f && fabs(g) >= feps[0]);
                gg[t] = g * rs_i[i];
            }
            const uint lr = sm + i * 8 + fm, lc = sn + j * 8 + fn;
            if (GT) {
                Gx[lc * LDGX + lr] = T(gg[0]);
                Gx[(lc + 1) * LDGX + lr] = T(gg[1]);
            } else {
                *(threadgroup vec<T, 2>*)(Gx + lr * LDGX + lc) = vec<T, 2>(T(gg[0]), T(gg[1]));
            }
        }
    }
    if (FILTER) {
        const bool any_sig = simd_any(sig);
        if (lane == 0) flags[sg] = any_sig ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool skip = false;
    if (FILTER) {
        int a = 0;
        UNROLL for (int w = 0; w < NSG; w++) a |= flags[w];
        skip = a == 0;
    }
"""

# dh[m0 : m0+BM, :] += Gs . W[n0 : n0+BN, :] into fp32 dst (rows owned by this threadgroup).
# Simdgroup (sgm, sgn): rows sm .. sm + 8 TM, column chunks of 8 TND from sgn, stride WN.
_DH_UPDATE = """
    {
        device float* dst = dhp + (ulong)split * N * D;
        for (uint dc = sgn * 8 * TND; dc < D; dc += WN * 8 * TND) {
            fragF acc[TM][TND];
            UNROLL for (int i = 0; i < TM; i++) {
                const uint row = m0 + sm + i * 8 + fm;
                UNROLL for (int jd = 0; jd < TND; jd++) {
                    float2 v = float2(0.0f);
                    if (row < N) v = *(const device float2*)(dst + (ulong)row * D + dc + jd * 8 + fn);
                    el(acc[i][jd]) = v;
                }
            }
            UNROLL for (int k = 0; k < BN / 8; k++) {
                fragT a[TM], b[TND];
                UNROLL for (int i = 0; i < TM; i++)
                    el(a[i]) = *(const threadgroup vec<T, 2>*)(Gx + (sm + i * 8 + fm) * LDGX + k * 8 + fn);
                const uint vrow = n0 + k * 8 + fm;
                UNROLL for (int jd = 0; jd < TND; jd++) {
                    vec<T, 2> v = vec<T, 2>(0);
                    if (vrow < V) v = *(const device vec<T, 2>*)(W + (ulong)vrow * D + dc + jd * 8 + fn);
                    el(b[jd]) = v;
                }
                UNROLL for (int i = 0; i < TM; i++)
                    UNROLL for (int jd = 0; jd < TND; jd++)
                        simdgroup_multiply_accumulate(acc[i][jd], a[i], b[jd], acc[i][jd]);
            }
            UNROLL for (int i = 0; i < TM; i++) {
                const uint row = m0 + sm + i * 8 + fm;
                if (row < N) {
                    UNROLL for (int jd = 0; jd < TND; jd++)
                        *(device float2*)(dst + (ulong)row * D + dc + jd * 8 + fn) = float2(el(acc[i][jd]));
                }
            }
        }
    }
"""

# ---- forward: lse_part [SPLITS, N], tl [N] --------------------------------------------
_FWD_SRC = _PRO + """
    threadgroup float redm[WN * BM];
    threadgroup float redl[WN * BM];
    const uint m0 = threadgroup_position_in_grid.x * BM;
    const uint split = threadgroup_position_in_grid.y;
    constexpr uint PER = (NVB + SPLITS - 1) / SPLITS;
    const uint vb0 = split * PER, vb1 = min(NVB, vb0 + PER);

    float mrun[TM], lrun[TM];
    uint tg_i[TM];
    UNROLL for (int i = 0; i < TM; i++) {
        const uint row = m0 + sm + i * 8 + fm;
        tg_i[i] = row < N ? (uint)tgt[row] : 0xFFFFFFFFu;
        mrun[i] = -INFINITY;
        lrun[i] = 0.0f;
    }

    fragF s[TM][TN];
    for (uint vb = vb0; vb < vb1; vb++) {
        const uint n0 = vb * BN;
""" + _LOGITS + """
        UNROLL for (int i = 0; i < TM; i++) {
            const uint row = m0 + sm + i * 8 + fm;
            float mx = mrun[i];
            UNROLL for (int j = 0; j < TN; j++) {
                thread vec<float, 2>& e = el(s[i][j]);
                UNROLL for (int t = 0; t < 2; t++) {
                    const uint col = n0 + sn + j * 8 + fn + t;
                    float x = e[t];
                    if (col >= V) x = -INFINITY;
                    else if (col == tg_i[i]) tl[row] = x;   // one writer per row in the whole grid
                    e[t] = x;
                    mx = max(mx, x);
                }
            }
            if (mx == -INFINITY) continue;
            float acc = lrun[i] * exp(mrun[i] - mx);
            UNROLL for (int j = 0; j < TN; j++) {
                thread vec<float, 2>& e = el(s[i][j]);
                acc += exp(e[0] - mx) + exp(e[1] - mx);
            }
            lrun[i] = acc;
            mrun[i] = mx;
        }
    }

    // Combine: lanes of a row differ in lane bits 0 and 3, then the WN column simdgroups.
    UNROLL for (int i = 0; i < TM; i++) {
        float m = mrun[i], l = lrun[i];
        UNROLL for (int off = 1; off <= 8; off *= 8) {
            const float m2 = simd_shuffle_xor(m, (ushort)off), l2 = simd_shuffle_xor(l, (ushort)off);
            const float M = max(m, m2);
            l = M == -INFINITY ? 0.0f : l * exp(m - M) + l2 * exp(m2 - M);
            m = M;
        }
        if ((lane & 9) == 0) {
            redm[sgn * BM + sm + i * 8 + fm] = m;
            redl[sgn * BM + sm + i * 8 + fm] = l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid; r < BM; r += NT) {
        float M = -INFINITY;
        UNROLL for (int w = 0; w < WN; w++) M = max(M, redm[w * BM + r]);
        float L = 0.0f;
        if (M != -INFINITY) {
            UNROLL for (int w = 0; w < WN; w++) L += redl[w * BM + r] * exp(redm[w * BM + r] - M);
        }
        if (m0 + r < N) lse_part[(ulong)split * N + m0 + r] = L > 0.0f ? M + log(L) : -INFINITY;
    }
"""

# ---- dh (and the fused atomic variant): dhp [SPLITS, N, D] fp32 (+ dwa [V, D] fp32) ----
_DH_SRC = _PRO + """
    constexpr int LDGX = BN + PAD;
    threadgroup T Gx[BM * LDGX];
    threadgroup int flags[NSG];
    constexpr bool GT = false;
    const uint m0 = threadgroup_position_in_grid.x * BM;
    const uint split = threadgroup_position_in_grid.y;
    constexpr uint PER = (NVB + SPLITS - 1) / SPLITS;
    const uint vb0 = split * PER, vb1 = min(NVB, vb0 + PER);
""" + _ROWS + """
    fragF s[TM][TN];
    for (uint vb = vb0; vb < vb1; vb++) {
        const uint n0 = vb * BN;
""" + _LOGITS + _G + """
        if (skip) continue;
""" + _DH_UPDATE + """
#if FUSED_DW
        // dW[n0 : n0+BN, :] += G^T . h[m0 : m0+BM, :] with relaxed fp32 atomics.
        // Simdgroup (sgm, sgn): vocab rows sn .. sn + 8 TN, column chunks from sgm, stride WM.
        for (uint dc = sgm * 8 * TND; dc < D; dc += WM * 8 * TND) {
            fragF acc[TN][TND];
            UNROLL for (int a = 0; a < TN; a++)
                UNROLL for (int jd = 0; jd < TND; jd++) acc[a][jd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            UNROLL for (int k = 0; k < BM / 8; k++) {
                fragT ga[TN], hb[TND];
                UNROLL for (int a = 0; a < TN; a++) {   // G^T fragment: element (r, c) = Gs[8k + c][sn + 8a + r]
                    const threadgroup T* gp = Gx + (k * 8 + fn) * LDGX + sn + a * 8 + fm;
                    el(ga[a]) = vec<T, 2>(gp[0], gp[LDGX]);
                }
                const uint hrow = m0 + k * 8 + fm;
                UNROLL for (int jd = 0; jd < TND; jd++) {
                    vec<T, 2> v = vec<T, 2>(0);
                    if (hrow < N) v = *(const device vec<T, 2>*)(h + (ulong)hrow * D + dc + jd * 8 + fn);
                    el(hb[jd]) = v;
                }
                UNROLL for (int a = 0; a < TN; a++)
                    UNROLL for (int jd = 0; jd < TND; jd++)
                        simdgroup_multiply_accumulate(acc[a][jd], ga[a], hb[jd], acc[a][jd]);
            }
            UNROLL for (int a = 0; a < TN; a++) {
                const uint vrow = n0 + sn + a * 8 + fm;
                if (vrow < V) {
                    UNROLL for (int jd = 0; jd < TND; jd++) {
                        thread vec<float, 2>& e = el(acc[a][jd]);
                        device atomic_float* p = (device atomic_float*)(dwa + (ulong)vrow * D + dc + jd * 8 + fn);
                        atomic_fetch_add_explicit(p, e[0], memory_order_relaxed);
                        atomic_fetch_add_explicit(p + 1, e[1], memory_order_relaxed);
                    }
                }
            }
        }
#endif
    }
"""

# ---- dW (bwd="split"): persistent slots; dw [V, D] in T, scratch wacc [SLOTS, BN, D] fp32 ----
_DW_SRC = _PRO + """
    constexpr int LDGX = BM + PAD;
    threadgroup T Gx[BN * LDGX];                 // G^T: Gx[v][m]
    threadgroup int flags[NSG];
    constexpr bool GT = true;
    const uint slot = threadgroup_position_in_grid.x;
    device float* scr = wacc + (ulong)slot * BN * D;
    const uint nmb = (N + BM - 1) / BM;

    fragF s[TM][TN];
    for (uint vb = slot; vb < NVB; vb += SLOTS) {
        const uint n0 = vb * BN;
        bool started = false;
        for (uint mb = 0; mb < nmb; mb++) {
            const uint m0 = mb * BM;
""" + _ROWS + _LOGITS + _G + """
            const bool last = mb == nmb - 1;
            if (skip && !last) continue;
            // dW[n0 : n0+BN, :] += G^T . h[m0 : m0+BM, :]. Simdgroup (sgm, sgn): vocab rows
            // sn .. sn + 8 TN, column chunks from sgm, stride WM. The same lane always owns
            // the same scratch elements, so the read-modify-write needs no barrier.
            for (uint dc = sgm * 8 * TND; dc < D; dc += WM * 8 * TND) {
                fragF acc[TN][TND];
                UNROLL for (int a = 0; a < TN; a++) {
                    UNROLL for (int jd = 0; jd < TND; jd++) {
                        float2 v = float2(0.0f);
                        if (started) v = *(const device float2*)(scr + (ulong)(sn + a * 8 + fm) * D + dc + jd * 8 + fn);
                        el(acc[a][jd]) = v;
                    }
                }
                if (!skip) {
                    UNROLL for (int k = 0; k < BM / 8; k++) {
                        fragT ga[TN], hb[TND];
                        UNROLL for (int a = 0; a < TN; a++)
                            el(ga[a]) = *(const threadgroup vec<T, 2>*)(Gx + (sn + a * 8 + fm) * LDGX + k * 8 + fn);
                        const uint hrow = m0 + k * 8 + fm;
                        UNROLL for (int jd = 0; jd < TND; jd++) {
                            vec<T, 2> v = vec<T, 2>(0);
                            if (hrow < N) v = *(const device vec<T, 2>*)(h + (ulong)hrow * D + dc + jd * 8 + fn);
                            el(hb[jd]) = v;
                        }
                        UNROLL for (int a = 0; a < TN; a++)
                            UNROLL for (int jd = 0; jd < TND; jd++)
                                simdgroup_multiply_accumulate(acc[a][jd], ga[a], hb[jd], acc[a][jd]);
                    }
                }
                UNROLL for (int a = 0; a < TN; a++) {
                    const uint lr = sn + a * 8 + fm;
                    UNROLL for (int jd = 0; jd < TND; jd++) {
                        thread vec<float, 2>& e = el(acc[a][jd]);
                        if (last) {
                            if (n0 + lr < V)
                                *(device vec<T, 2>*)(dw + (ulong)(n0 + lr) * D + dc + jd * 8 + fn) = vec<T, 2>(T(e[0]), T(e[1]));
                        } else {
                            *(device float2*)(scr + (ulong)lr * D + dc + jd * 8 + fn) = float2(e);
                        }
                    }
                }
            }
            started = true;
        }
    }
"""

# Tuning knobs (per input dtype). Tile of a kernel: BM = 8 * tm * wm rows, BN = 8 * tn * wn
# vocab columns, wm * wn simdgroups, D reduced in staged chunks of bk.
#   fwd_*:    forward kernel tile; fwd_splits = vocab splits (grid y), partial lse combined by MLX.
#   dh_*:     dh kernel tile (also the fused kernel with bwd="atomic"); dh_tnd = 8-column
#             fragments of D per simdgroup step of the G . W product; dh_splits = vocab splits
#             (each adds an fp32 [N, D] partial, summed by MLX).
#   dw_*:     dW kernel tile (bwd="split"); dw_tnd as dh_tnd for G^T . h; dw_slots = persistent
#             threadgroups (fp32 scratch of dw_slots * BN * D * 4 bytes).
#   bwd:      "split" (dh and dW kernels, deterministic, 4 products) or "atomic" (one kernel,
#             dW via fp32 atomics into a [V, D] fp32 buffer, 3 products).
#   filter_eps: 0 = exact. > 0: skip the backward products of tiles with all |p - onehot| < eps.
# Threadgroup memory (bytes, item = dtype size, pad = 16 / item) must be <= 32 KiB:
#   fwd: item * (BM + BN) * (bk + pad) + 8 * wn * BM
#   dh:  item * ((BM + BN) * (bk + pad) + BM * (BN + pad)) + 4 * wm * wn
#   dw:  item * ((BM + BN) * (bk + pad) + BN * (BM + pad)) + 4 * wm * wn
# Measured (docs/training-plan.md): bwd="atomic" is 4-6% faster for a full fine-tune step at
# 4-8k tokens (+0.3-0.5 GiB peak); the default stays "split" (deterministic, leaner).
# Defaults are a structural first guess (64 x 64 tiles, 2 x 2 simdgroups of 32 x 32, like
# MLX's steel GEMM and the 64 x 64 GEMM_TN kernel in backends/mlx_metal.py); not swept yet.
_TILE = dict(wm=2, wn=2, tm=4, tn=4)
_DEFAULT = dict(
    **{f"fwd_{k}": v for k, v in _TILE.items()}, fwd_bk=32, fwd_splits=4,
    **{f"dh_{k}": v for k, v in _TILE.items()}, dh_bk=32, dh_tnd=4, dh_splits=2,
    **{f"dw_{k}": v for k, v in _TILE.items()}, dw_bk=32, dw_tnd=4, dw_slots=64,
    bwd="split", filter_eps=0.0,
)
CONFIG = {
    mx.bfloat16: dict(_DEFAULT),
    mx.float16: dict(_DEFAULT),
    mx.float32: dict(_DEFAULT, fwd_bk=16, dh_bk=16, dw_bk=16),
}
TG_MEM_LIMIT = 32768

_kernels = {}


def _get_kernels():
    if not _kernels:
        mk = mx.fast.metal_kernel
        _kernels["fwd"] = mk(name="arena_cce_fwd", input_names=["h", "W", "tgt"],
                             output_names=["lse_part", "tl"], source=_FWD_SRC, header=_HEADER)
        _kernels["dh"] = mk(name="arena_cce_dh", input_names=["h", "W", "tgt", "lse", "rsc", "feps"],
                            output_names=["dhp"], source="#define FUSED_DW 0\n" + _DH_SRC, header=_HEADER)
        _kernels["fused"] = mk(name="arena_cce_fused", input_names=["h", "W", "tgt", "lse", "rsc", "feps"],
                               output_names=["dhp", "dwa"], source="#define FUSED_DW 1\n" + _DH_SRC,
                               header=_HEADER)
        _kernels["dw"] = mk(name="arena_cce_dw", input_names=["h", "W", "tgt", "lse", "rsc", "feps"],
                            output_names=["dw", "wacc"], source=_DW_SRC, header=_HEADER)
    return _kernels


def _tile(cfg, k, D, item):
    """(template list, BM, BN, NT) of kernel k's tile; validates shapes and threadgroup memory."""
    wm, wn, tm, tn, bk = (int(cfg[f"{k}_{x}"]) for x in ("wm", "wn", "tm", "tn", "bk"))
    if min(wm, wn, tm, tn, bk) < 1 or bk % 8 or (bk * item) % 16:
        raise ValueError(f"{k}: bad tile wm={wm} wn={wn} tm={tm} tn={tn} bk={bk} (bk % 8 == 0)")
    if D % bk or (D * item) % 16:
        raise ValueError(f"{k}: D={D} must be a multiple of {k}_bk={bk} (and D * itemsize of 16)")
    if f"{k}_tnd" in cfg and D % (8 * int(cfg[f"{k}_tnd"])):
        raise ValueError(f"{k}: D={D} must be a multiple of 8 * {k}_tnd")
    BM, BN, pad = 8 * tm * wm, 8 * tn * wn, 16 // item
    tg = item * (BM + BN) * (bk + pad)
    if k == "fwd":
        tg += 8 * wn * BM
    elif k == "dh":
        tg += item * BM * (BN + pad) + 4 * wm * wn
    else:
        tg += item * BN * (BM + pad) + 4 * wm * wn
    if tg > TG_MEM_LIMIT:
        raise ValueError(f"{k} tile needs {tg} > {TG_MEM_LIMIT} bytes of threadgroup memory")
    tmpl = [("WM", wm), ("WN", wn), ("TM", tm), ("TN", tn), ("BK", bk)]
    return tmpl, BM, BN, 32 * wm * wn


def _check(h, W, t):
    if h.ndim != 2 or W.ndim != 2 or t.ndim != 1 or h.shape[1] != W.shape[1] or t.shape[0] != h.shape[0]:
        raise ValueError(f"expected h [N, D], W [V, D], targets [N] (got {h.shape}, {W.shape}, {t.shape})")
    if h.dtype != W.dtype or h.dtype not in CONFIG:
        raise ValueError(f"h and W must share one of {list(CONFIG)} (got {h.dtype}, {W.dtype})")


def cce_forward(h, W, t, cfg=None):
    """(lse [N] fp32, target logit [N] fp32). Per-token loss = lse - target logit."""
    _check(h, W, t)
    cfg = cfg or CONFIG[h.dtype]
    (N, D), V = h.shape, W.shape[0]
    tmpl, BM, BN, NT = _tile(cfg, "fwd", D, h.dtype.size)
    S = max(1, min(int(cfg["fwd_splits"]), -(-V // BN)))
    lse_part, tl = _get_kernels()["fwd"](
        inputs=[h, W, t.astype(mx.int32)],
        template=[("T", h.dtype), ("D", D), ("V", V), ("SPLITS", S)] + tmpl,
        grid=(-(-N // BM) * NT, S, 1), threadgroup=(NT, 1, 1),
        output_shapes=[(S, N), (N,)], output_dtypes=[mx.float32, mx.float32], init_value=0)
    lse = lse_part[0] if S == 1 else mx.logsumexp(lse_part, axis=0)
    return lse, tl


def cce_backward(h, W, t, lse, rsc, head_grad=True, cfg=None):
    """(dh like h, dW like W or None). rsc [N] fp32: the cotangent of each row's loss."""
    _check(h, W, t)
    cfg = cfg or CONFIG[h.dtype]
    (N, D), V = h.shape, W.shape[0]
    dt, item = h.dtype, h.dtype.size
    t = t.astype(mx.int32)
    lse = lse.astype(mx.float32)
    rsc = rsc.astype(mx.float32)
    eps = float(cfg["filter_eps"])
    feps = mx.array([eps], dtype=mx.float32)
    ker = _get_kernels()
    mode = cfg["bwd"]
    if mode not in ("split", "atomic"):
        raise ValueError(f"bwd must be 'split' or 'atomic' (got {mode!r})")
    fused = head_grad and mode == "atomic"

    tmpl, BM, BN, NT = _tile(cfg, "dh", D, item)
    S = max(1, min(int(cfg["dh_splits"]), -(-V // BN)))
    common = [("T", dt), ("D", D), ("V", V), ("FILTER", eps > 0)]
    tmpl_dh = common + tmpl + [("TND", int(cfg["dh_tnd"])), ("SPLITS", S)]
    ins = [h, W, t, lse, rsc, feps]
    grid = (-(-N // BM) * NT, S, 1)
    dW = None
    if fused:
        dhp, dwa = ker["fused"](inputs=ins, template=tmpl_dh, grid=grid, threadgroup=(NT, 1, 1),
                                output_shapes=[(S, N, D), (V, D)], output_dtypes=[mx.float32, mx.float32],
                                init_value=0)
        dW = dwa.astype(W.dtype)
    else:
        (dhp,) = ker["dh"](inputs=ins, template=tmpl_dh, grid=grid, threadgroup=(NT, 1, 1),
                           output_shapes=[(S, N, D)], output_dtypes=[mx.float32], init_value=0)
    dh = (dhp[0] if S == 1 else dhp.sum(axis=0)).astype(dt)

    if head_grad and not fused:
        tmpl, BM, BN, NT = _tile(cfg, "dw", D, item)
        P = max(1, min(int(cfg["dw_slots"]), -(-V // BN)))
        dW, _ = ker["dw"](inputs=ins, template=common + tmpl + [("TND", int(cfg["dw_tnd"])), ("SLOTS", P)],
                          grid=(P * NT, 1, 1), threadgroup=(NT, 1, 1),
                          output_shapes=[(V, D), (P, BN, D)], output_dtypes=[dt, mx.float32])
    return dh, dW


def make_cce(head_grad=True, reduction="mean", **knobs):
    """Fused linear + cross-entropy f(h [N, D], W [V, D], targets [N]) -> loss.

    reduction="mean": mean over the N rows (fp32 scalar); "none": per-row losses [N] fp32.
    head_grad=False: W's cotangent is zeros and no dW work is done (frozen head / LoRA).
    knobs override CONFIG[dtype] entries for this function (e.g. bwd="atomic", dh_splits=4).
    The returned function calls an mx.custom_function (exposed as f.custom_function) whose
    outputs are (loss, lse); the logsumexp is the forward output the vjp reuses.
    """
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none' (got {reduction!r})")
    unknown = set(knobs) - set(_DEFAULT)
    if unknown:
        raise ValueError(f"unknown knobs {sorted(unknown)}")

    def cfg_for(dt):
        return dict(CONFIG[dt], **knobs)

    @mx.custom_function
    def cce(h, W, targets):
        lse, tl = cce_forward(h, W, targets, cfg_for(h.dtype))
        rows = lse - tl
        return (rows.mean() if reduction == "mean" else rows), lse

    @cce.vjp
    def cce_vjp(primals, cotangents, outputs):
        h, W, targets = primals
        cot = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        lse = outputs[1]
        N = h.shape[0]
        cot = cot.astype(mx.float32)
        rsc = mx.broadcast_to(cot / N, (N,)) if reduction == "mean" else cot
        dh, dW = cce_backward(h, W, targets, lse, rsc, head_grad, cfg_for(h.dtype))
        if dW is None:
            dW = mx.zeros_like(W)
        return dh, dW, mx.zeros_like(targets)

    def f(h, W, targets):
        return cce(h, W, targets)[0]

    f.custom_function = cce
    return f

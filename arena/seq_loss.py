"""Sequential chunked LM head + cross-entropy, pure MLX.

Why: MLX evaluates a lazy graph breadth-first, so a loss split into chunks (mlx-lm
PR #1983's pattern) still materialises every chunk's logits, and with a trainable
head every chunk's [V, D] weight gradient, at the same time. Measured with
arena/head_mem.py at T=8192, V=151936, D=1024: 6.92 GiB extra for the chunked loss
with a trainable head vs 2.32 GiB for the naive one.

Here chunk c+1's work is made to depend on chunk c's result with mx.depends, so
the scheduler must finish (and free) one chunk before starting the next. Forward:
per chunk, logits -> per-row logsumexp and target logit; only [T] floats are kept.
Backward (custom vjp): per chunk, recompute logits, g = softmax - onehot (scaled by
the cotangent), dh_c = g @ W, dW += g^T h_c in fp32.

  loss = make_seq_ce(chunk=512)(h [N, D], W [V, D], targets [N])   # mean over N
"""
import mlx.core as mx


def _chain(x, dep):
    """x, made to wait for dep (no data flows)."""
    if dep is None:
        return x
    return mx.depends(x, dep)


def make_seq_ce(chunk=512, head_grad=True):
    @mx.custom_function
    def seq_ce(h, W, targets):
        N = h.shape[0]
        lse_parts, tgt_parts = [], []
        dep = None
        for s in range(0, N, chunk):
            hc = _chain(h[s:s + chunk], dep)
            logits = (hc @ W.T).astype(mx.float32)
            lse = mx.logsumexp(logits, axis=-1)
            tl = mx.take_along_axis(logits, targets[s:s + chunk, None], axis=-1)[:, 0]
            lse_parts.append(lse)
            tgt_parts.append(tl)
            dep = lse
        lse = mx.concatenate(lse_parts)
        tl = mx.concatenate(tgt_parts)
        return (lse - tl).mean()

    @seq_ce.vjp
    def seq_ce_vjp(primals, cotangent, output):
        h, W, targets = primals
        N, V = h.shape[0], W.shape[0]
        cot = cotangent[0] if isinstance(cotangent, (list, tuple)) else cotangent
        scale = cot.astype(mx.float32) / N
        dh_parts = []
        dW = mx.zeros(W.shape, dtype=mx.float32) if head_grad else None
        dep = None
        for s in range(0, N, chunk):
            hc = _chain(h[s:s + chunk], dep)
            tc = targets[s:s + chunk]
            logits = (hc @ W.T).astype(mx.float32)
            p = mx.softmax(logits, axis=-1)
            onehot = mx.arange(V)[None, :] == tc[:, None]
            g = ((p - onehot) * scale).astype(W.dtype)
            dhc = g @ W
            dh_parts.append(dhc)
            if head_grad:
                dW = dW + (g.T @ hc).astype(mx.float32)
                dep = dW
            else:
                dep = dhc
        dh = mx.concatenate(dh_parts)
        dWo = dW.astype(W.dtype) if head_grad else mx.zeros_like(W)
        return dh, dWo, mx.zeros_like(targets)

    return seq_ce

"""Training-facing fused ops for MLX models, built on the arena's Metal kernels.

linear_cross_entropy(h, W, targets): mean cross-entropy of h @ W^T against
targets, as an mx.custom_function. Like Liger's FusedLinearCrossEntropy, the
forward pass already computes the gradients (chunk by chunk, never holding the
full [N, V] logits) and the backward pass only scales and returns them.

Works with bf16 or fp32 h / W: logits are computed by MLX's matmul in the
model dtype, then upcast per chunk; the softmax/gradient math runs in fp32; dW
is accumulated in an fp32 buffer by our in-place simdgroup kernel and cast to
the model dtype at the end; dh is computed per chunk in the model dtype.

Not usable inside mx.compile: the chunks are ordered with mx.eval (our kernels
write into buffers MLX doesn't know changed; see mlx_metal.py).
"""
import mlx.core as mx

from arena.backends.mlx_metal import (
    ADD_INPLACE, CROSS_ENTROPY_INPLACE, GEMM_TN_ACC, TPB, _kernel,
)

CHUNK = 256
_gemm = None


def _gemm_kernel():
    global _gemm
    if _gemm is None:
        _gemm = mx.fast.metal_kernel(
            name="arena_gemm_tn_acc", input_names=["dW", "g", "h"], output_names=["done"],
            source=GEMM_TN_ACC,
            header='#include <metal_simdgroup_matrix>\nusing namespace metal;\n'
                   '#define UNROLL _Pragma("clang loop unroll(full)")\n')
    return _gemm


def forward_backward(h, W, targets, chunk=None, need_dW=True):
    """Returns (mean loss fp32, dh like h, dW like W or None). h [N, D], W [V, D], targets [N] int."""
    chunk = chunk or CHUNK
    N, D = h.shape
    V = W.shape[0]
    assert V % 64 == 0 and D % 64 == 0, "simdgroup dW kernel needs V, D multiples of 64"
    ce = _kernel("cross_entropy_inplace", ["logits", "targets"], ["loss_rows"], CROSS_ENTROPY_INPLACE)
    gemm = _gemm_kernel()
    targets = targets.astype(mx.int32)
    dW = mx.zeros((V, D), dtype=mx.float32) if need_dW else None
    if need_dW:
        mx.eval(dW)
    dh_parts, loss_parts = [], []
    for s0 in range(0, N, chunk):
        h_c = h[s0:s0 + chunk]
        c = h_c.shape[0]
        g = (h_c @ W.T).astype(mx.float32)  # logits slab; becomes dlogits in place
        (rows,) = ce(inputs=[g, targets[s0:s0 + chunk]], template=[("V", V), ("T", N)],
                     grid=(c * TPB, 1, 1), threadgroup=(TPB, 1, 1),
                     output_shapes=[(c,)], output_dtypes=[mx.float32])
        mx.eval(rows)  # g now holds dlogits; MLX doesn't know, so sync before reading it
        loss_parts.append(rows)
        dh_c = g.astype(W.dtype) @ W
        if not need_dW:
            mx.eval(dh_c)
            dh_parts.append(dh_c)
            continue
        if c % 8 == 0:
            (done,) = gemm(inputs=[dW, g, h_c.astype(mx.float32)], template=[("V", V), ("D", D), ("c", c)],
                           grid=(D // 64 * 128, V // 64, 1), threadgroup=(128, 1, 1),
                           output_shapes=[(1,)], output_dtypes=[mx.float32])
        else:  # ragged last chunk: MLX matmul into a temp + in-place add
            add = mx.fast.metal_kernel(name="arena_add_inplace", input_names=["dst", "src", "off4", "n4"],
                                       output_names=["done"], source=ADD_INPLACE)
            src = g.T @ h_c.astype(mx.float32)
            (done,) = add(inputs=[dW, src, mx.array([0], mx.uint32), mx.array([src.size // 4], mx.uint32)],
                          grid=(src.size // 4, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(1,)], output_dtypes=[mx.float32])
        mx.eval(dh_c, done)
        dh_parts.append(dh_c)
    loss = mx.concatenate(loss_parts).sum() / N
    dh = mx.concatenate(dh_parts, axis=0)
    if not need_dW:
        mx.eval(loss, dh)
        return loss, dh, None
    dWc = dW.astype(W.dtype) if dW.dtype != W.dtype else dW
    del dW
    mx.eval(loss, dWc, dh)
    return loss, dh, dWc


def _scaled(x, cot):
    # A plain loss gets cotangent 1: return the stored gradient as is instead of
    # allocating a scaled copy (a [V, D] buffer for dW).
    return x if cot.item() == 1.0 else (x * cot).astype(x.dtype)


def make_linear_cross_entropy(chunk=None, W=None):
    """A fresh custom_function (it stashes this call's gradients between forward and vjp).

    make_linear_cross_entropy()(h, W, targets): gradients for h and W.
    make_linear_cross_entropy(W=W)(h, targets): W is a constant (frozen head, e.g.
    LoRA); only dh is computed, no dW buffer or dW matmul.
    """
    stash = {}
    if W is not None:
        Wc = W

        @mx.custom_function
        def lce_frozen(h, targets):
            loss, dh, _ = forward_backward(h, Wc, targets, chunk, need_dW=False)
            stash["dh"] = dh
            return loss

        @lce_frozen.vjp
        def lce_frozen_vjp(primals, cotangent, output):
            return _scaled(stash.pop("dh"), cotangent), mx.zeros_like(primals[1])

        return lce_frozen

    @mx.custom_function
    def lce(h, W, targets):
        loss, dh, dW = forward_backward(h, W, targets, chunk)
        stash["dh"], stash["dW"] = dh, dW
        return loss

    @lce.vjp
    def lce_vjp(primals, cotangent, output):
        return _scaled(stash.pop("dh"), cotangent), _scaled(stash.pop("dW"), cotangent), mx.zeros_like(primals[2])

    return lce

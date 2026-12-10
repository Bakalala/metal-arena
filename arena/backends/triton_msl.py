"""Triton on Metal, via the mocusez/triton-metal port.

Port: https://github.com/mocusez/triton-metal (release 20261122, wheel
triton-3.9.0+gitfaeadbc2-cp312-abi3-macosx_15_0_arm64.whl). It replaces the
`triton` package: @triton.jit kernels lower TTGIR -> Metal Shading Language, and
launching goes through `torch.mps.compile_shader` on PyTorch's MPS stream, so
kernels take ordinary torch MPS tensors (zero-copy) and `torch.mps.synchronize()`
waits for them. Needs torch with MPS + `torch.mps.compile_shader` (>= 2.7) and
macOS 15+.

Install (wheel has no dependencies; does not touch numpy/mlx/torch):
    gh release download 20261122 -R mocusez/triton-metal -p '*.whl'
    uv pip install --python .venv/bin/python triton-3.9.0+gitfaeadbc2-*.whl

Launch parameters (num_warps, block sizes) were picked by a small sweep on
the main config of each kernel on an M4; num_warps matters a lot on this port
(up to 10x on loop-heavy kernels).

Kernels are plain Triton source (the same code would run on the CUDA/ROCm
backends). Like every other backend, `run()` allocates its outputs
(through PyTorch's caching allocator) and launches the kernel.
"""

from __future__ import annotations

from arena.backends.torch_mps import TorchBase, torch_mps_available
from arena.kernels import EPS, adamw_scalars

PORT = "mocusez/triton-metal"
WHEEL = "triton-3.9.0+gitfaeadbc2 (mocusez/triton-metal release 20261122)"

_K = None  # lazily built dict of jitted kernels


def _kernels():
    global _K
    if _K is not None:
        return _K
    import triton
    import triton.language as tl

    @triton.jit
    def softmax_k(x_ptr, out_ptr, C, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < C
        x = tl.load(x_ptr + row * C + offs, mask=mask, other=-float("inf"))
        x = x - tl.max(x, axis=0)
        e = tl.exp(x)
        tl.store(out_ptr + row * C + offs, e / tl.sum(e, axis=0), mask=mask)

    @triton.jit
    def rmsnorm_k(x_ptr, w_ptr, out_ptr, D, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        r = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * D + offs, (x * r * w).to(tl.float16), mask=mask)

    @triton.jit
    def gemv_k(W_ptr, x_ptr, out_ptr, N, K, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        rn = pid * BN + tl.arange(0, BN)
        nmask = rn < N
        acc = tl.zeros((BN,), dtype=tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            kmask = rk < K
            w = tl.load(W_ptr + rn[:, None] * K + rk[None, :],
                        mask=nmask[:, None] & kmask[None, :], other=0.0)
            xv = tl.load(x_ptr + rk, mask=kmask, other=0.0)
            acc += tl.sum(w.to(tl.float32) * xv.to(tl.float32)[None, :], axis=1)
        tl.store(out_ptr + rn, acc.to(tl.float16), mask=nmask)

    # ---- training kernels (Liger-Kernel style) ----
    @triton.jit
    def silu_mul_k(g_ptr, u_ptr, out_ptr, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, (g / (1.0 + tl.exp(-g)) * u).to(tl.float16), mask=mask)


    @triton.jit
    def softmax_bwd_k(y_ptr, dy_ptr, dx_ptr, C, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < C
        y = tl.load(y_ptr + row * C + offs, mask=mask, other=0.0)
        dy = tl.load(dy_ptr + row * C + offs, mask=mask, other=0.0)
        dot = tl.sum(y * dy, axis=0)
        tl.store(dx_ptr + row * C + offs, y * (dy - dot), mask=mask)


    @triton.jit
    def rmsnorm_bwd_k(x_ptr, w_ptr, dy_ptr, dx_ptr, part_ptr, T, D, eps,
                      RPP: tl.constexpr, BLOCK: tl.constexpr):
        # Liger-style: each program owns RPP rows and accumulates its dw partial.
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        dw = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in range(RPP):
            row = pid * RPP + i
            if row < T:
                x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0)
                dy = tl.load(dy_ptr + row * D + offs, mask=mask, other=0.0)
                r = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps)
                sgx = tl.sum(dy * w * x, axis=0)
                dx = r * dy * w - (r * r * r * sgx / D) * x
                tl.store(dx_ptr + row * D + offs, dx, mask=mask)
                dw += dy * x * r
        tl.store(part_ptr + pid * D + offs, dw, mask=mask)


    @triton.jit
    def cross_entropy_k(logits_ptr, t_ptr, loss_ptr, grad_ptr, T, V, BLOCK: tl.constexpr):
        # Liger-style: online max/sum-exp over the row, then a second pass for the gradient.
        row = tl.program_id(0)
        base = logits_ptr + row * V
        tgt = tl.load(t_ptr + row)
        # The target logit is picked out of the first pass's loads, not read with
        # its own tl.load: when grad_ptr aliases logits_ptr (in-place use in
        # linear_cross_entropy) the compiler assumes the pointers don't alias and
        # may sink a standalone load (even one written first) past the gradient
        # stores. We saw the loss off by up to 9e-4. Accumulate per lane, reduce once.
        xt_vec = tl.zeros([BLOCK], dtype=tl.float32)
        m = -float("inf")
        s = 0.0
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            x = tl.load(base + offs, mask=offs < V, other=-float("inf"))
            m_new = tl.maximum(m, tl.max(x, axis=0))
            s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m = m_new
            xt_vec += tl.where(offs == tgt, x, 0.0)
        xt = tl.sum(xt_vec, axis=0)
        tl.store(loss_ptr + row, m + tl.log(s) - xt)
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < V
            x = tl.load(base + offs, mask=mask, other=-float("inf"))
            p = tl.exp(x - m) / s
            p = tl.where(offs == tgt, p - 1.0, p)
            tl.store(grad_ptr + row * V + offs, p / T, mask=mask)


    @triton.jit
    def adamw_k(p_ptr, g_ptr, m_ptr, v_ptr, po_ptr, mo_ptr, vo_ptr, N,
                lr, b1, b2, eps, wd, bc1, bc2, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        p = p - lr * wd * p
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * g * g
        p = p - lr * (m / bc1) / (tl.sqrt(v / bc2) + eps)
        tl.store(po_ptr + offs, p, mask=mask)
        tl.store(mo_ptr + offs, m, mask=mask)
        tl.store(vo_ptr + offs, v, mask=mask)

    _K = {"softmax": softmax_k, "rmsnorm": rmsnorm_k, "gemv": gemv_k,
          "silu_mul": silu_mul_k, "softmax_bwd": softmax_bwd_k, "rmsnorm_bwd": rmsnorm_bwd_k,
          "cross_entropy": cross_entropy_k, "adamw_step": adamw_k,
          "next_pow2": triton.next_power_of_2, "cdiv": triton.cdiv}
    return _K


class TritonMSL(TorchBase):
    name = "triton_msl"
    label = f"Triton (Metal port: {PORT})"
    kind = "third_party"
    kernels = ("softmax", "rmsnorm", "gemv", "silu_mul",
               "softmax_bwd", "rmsnorm_bwd", "cross_entropy", "adamw_step", "linear_cross_entropy")
    FLCE_CHUNK = 512  # swept 256/512/1024: 512 balances time and memory
    notes = {
        "softmax": "one program per row, whole row in one block",
        "rmsnorm": "one program per row, whole row in one block",
        "gemv": "BN=32 rows x BK=128 tile per program, fp32 accumulate",
        "rmsnorm_bwd": "Liger-style row kernel + dw partials (1 row/program was fastest here)",
        "cross_entropy": "Liger-style: online max/sum-exp, then gradient pass (256-wide blocks)",
        "linear_cross_entropy": "Liger-style fused: chunks of FLCE_CHUNK tokens; torch matmuls + Triton CE "
                                "kernel writing dlogits in place over the logits chunk",
    }

    def available(self):
        ok, reason = torch_mps_available()
        if not ok:
            return ok, reason
        try:
            import torch
            import triton
        except Exception as e:
            return False, f"triton not importable ({type(e).__name__}: {e}); install {WHEEL}"
        if not hasattr(torch.mps, "compile_shader"):
            return False, f"{PORT} needs torch.mps.compile_shader (torch >= 2.7); have {torch.__version__}"
        try:
            backends = triton.backends.backends
            if "metal" not in backends:
                return False, f"installed triton {triton.__version__} has no 'metal' backend " \
                              f"(found {sorted(backends)}); install {WHEEL}"
        except Exception:
            pass  # registry layout differs; the launch itself will tell
        try:
            _kernels()
        except Exception as e:
            return False, f"defining Triton kernels failed: {type(e).__name__}: {e}"
        return True, ""

    def prepare(self, spec, cfg, inputs):
        import torch

        K = _kernels()
        t = self.to_dev(inputs)
        k = spec.name
        if k == "softmax":
            R, C = cfg["R"], cfg["C"]
            x = t["x"]
            fn, B = K["softmax"], K["next_pow2"](C)

            def run():
                out = torch.empty_like(x)
                fn[(R,)](x, out, C, BLOCK=B, num_warps=16)
                return {"out": out}
        elif k == "rmsnorm":
            T, D = cfg["T"], cfg["D"]
            x, w = t["x"], t["w"]
            fn, B = K["rmsnorm"], K["next_pow2"](D)

            def run():
                out = torch.empty_like(x)
                fn[(T,)](x, w, out, D, EPS, BLOCK=B, num_warps=4)
                return {"out": out}
        elif k == "gemv":
            N, Kd = cfg["N"], cfg["K"]
            W, x = t["W"], t["x"]
            fn, BN, BK = K["gemv"], 32, 128
            grid = (K["cdiv"](N, BN),)

            def run():
                out = torch.empty(N, dtype=torch.float16, device="mps")
                fn[grid](W, x, out, N, Kd, BN=BN, BK=BK, num_warps=2)
                return {"out": out}
        elif k == "silu_mul":
            g, u = t["g"], t["u"]
            n = g.numel()
            fn, grid = K["silu_mul"], (K["cdiv"](n, 1024),)

            def run():
                out = torch.empty_like(g)
                fn[grid](g, u, out, n, BLOCK=1024, num_warps=16)
                return {"out": out}
        elif k == "softmax_bwd":
            R, C = cfg["R"], cfg["C"]
            y, dy = t["y"], t["dy"]
            fn, B = K["softmax_bwd"], K["next_pow2"](C)

            def run():
                dx = torch.empty_like(y)
                fn[(R,)](y, dy, dx, C, BLOCK=B, num_warps=32)
                return {"dx": dx}
        elif k == "rmsnorm_bwd":
            T, D = cfg["T"], cfg["D"]
            RPP = 1
            nb = K["cdiv"](T, RPP)
            x, w, dy = t["x"], t["w"], t["dy"]
            fn, B = K["rmsnorm_bwd"], K["next_pow2"](D)

            def run():
                dx = torch.empty_like(x)
                part = torch.empty((nb, D), dtype=torch.float32, device="mps")
                fn[(nb,)](x, w, dy, dx, part, T, D, EPS, RPP=RPP, BLOCK=B, num_warps=32)
                return {"dx": dx, "dw": part.sum(0)}
        elif k == "cross_entropy":
            T, V = cfg["T"], cfg["V"]
            logits, tg = t["logits"], t["targets"]
            fn = K["cross_entropy"]

            def run():
                rows = torch.empty(T, dtype=torch.float32, device="mps")
                grad = torch.empty_like(logits)
                fn[(T,)](logits, tg, rows, grad, T, V, BLOCK=256, num_warps=8)
                return {"loss": rows.mean(), "dlogits": grad}
        elif k == "adamw_step":
            N = cfg["N"]
            h = [float(v) for v in adamw_scalars()]
            p, g, m, v = t["p"], t["g"], t["m"], t["v"]
            fn, grid = K["adamw_step"], (K["cdiv"](N, 512),)

            def run():
                po, mo, vo = (torch.empty_like(p) for _ in range(3))
                fn[grid](p, g, m, v, po, mo, vo, N, *h, BLOCK=512, num_warps=16)
                return {"p": po, "m": mo, "v": vo}
        elif k == "linear_cross_entropy":
            T, D, V = cfg["T"], cfg["D"], cfg["V"]
            h, W, tg = t["h"], t["W"], t["targets"]
            fn, chunk = K["cross_entropy"], self.FLCE_CHUNK

            def run():
                dW = torch.zeros_like(W)
                dh = torch.empty_like(h)
                rows = torch.empty(T, dtype=torch.float32, device="mps")
                for s0 in range(0, T, chunk):
                    h_c = h[s0:s0 + chunk]
                    c = h_c.shape[0]
                    logits = h_c @ W.T  # [c, V]
                    # loss rows + dlogits, written in place over the logits chunk
                    fn[(c,)](logits, tg[s0:s0 + chunk], rows[s0:s0 + chunk], logits, T, V,
                             BLOCK=256, num_warps=8)
                    torch.mm(logits, W, out=dh[s0:s0 + chunk])
                    dW.addmm_(logits.T, h_c)
                return {"loss": rows.mean(), "dh": dh, "dW": dW}
        else:
            raise NotImplementedError(k)
        torch.mps.synchronize()
        return run


BACKEND = TritonMSL()

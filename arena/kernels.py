"""Kernel specs: shapes, seeded inputs, fp32 numpy references, FLOPs and minimal bytes.

Shapes come from small models (Llama-3.2-1B: D=2048, FFN=8192, 32 q-heads,
8 kv-heads, head_dim 64, vocab 128256).

`bytes(cfg)` is the *minimal* DRAM traffic: every input read once and every
output written once. `flops(cfg)` counts the useful arithmetic (a matmul is
2*M*N*K; elementwise ops count roughly one FLOP per arithmetic op, exp = 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Tuple

import numpy as np

F16, F32 = np.float16, np.float32


@dataclass
class KernelSpec:
    name: str
    category: str  # "inference" | "training"
    description: str
    configs: Dict[str, dict]
    make_inputs: Callable[[dict, int], Dict[str, np.ndarray]]
    reference: Callable[[Dict[str, np.ndarray], dict], Dict[str, np.ndarray]]
    flops: Callable[[dict], float]
    bytes: Callable[[dict], float]
    tol: Dict[str, tuple]  # output name -> (rtol, atol[, atol_is_relative_to_max_abs_ref]); "*" = default
    compute_dtype: str = "fp16"  # which compute ceiling applies
    large: Tuple[str, ...] = ()  # configs skipped unless --large
    outputs: Tuple[str, ...] = ("out",)

    def inputs(self, cfg_name: str, seed: int = 0) -> Dict[str, np.ndarray]:
        return self.make_inputs(self.configs[cfg_name], seed)

    def tolerance(self, out_name: str, ref=None) -> Tuple[float, float]:
        t = self.tol.get(out_name, self.tol["*"])
        rtol, atol = t[0], t[1]
        if len(t) > 2 and t[2] and ref is not None and np.size(ref):
            atol = atol * float(np.max(np.abs(ref)))
        return rtol, atol


REGISTRY: Dict[str, KernelSpec] = {}


def register(spec: KernelSpec) -> KernelSpec:
    assert "quick" in spec.configs, f"{spec.name} needs a 'quick' config"
    REGISTRY[spec.name] = spec
    return spec


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ==========================================================================
# Inference (fp16)
# ==========================================================================

EPS = 1e-5


def rmsnorm_ref(x, w, eps=EPS):
    x = x.astype(F32)
    r = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * r * w.astype(F32)


register(KernelSpec(
    name="rmsnorm", category="inference",
    description="y = x * rsqrt(mean(x^2) + eps) * w, fp16",
    configs={"quick": dict(T=4, D=256), "decode": dict(T=1, D=2048), "prefill": dict(T=2048, D=2048)},
    make_inputs=lambda c, s: {
        "x": _rng(s).standard_normal((c["T"], c["D"])).astype(F16),
        "w": (1 + 0.1 * _rng(s + 1).standard_normal(c["D"])).astype(F16),
    },
    reference=lambda i, c: {"out": rmsnorm_ref(i["x"], i["w"])},
    flops=lambda c: 4 * c["T"] * c["D"],
    bytes=lambda c: 2 * (2 * c["T"] * c["D"] + c["D"]),
    tol={"*": (1e-2, 1e-2)},
))


def softmax_ref(x):
    x = x.astype(F32)
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


register(KernelSpec(
    name="softmax", category="inference",
    description="row softmax, fp32",
    configs={"quick": dict(R=8, C=512), "decode": dict(R=32, C=4096), "prefill": dict(R=4096, C=4096)},
    make_inputs=lambda c, s: {"x": (2 * _rng(s).standard_normal((c["R"], c["C"]))).astype(F32)},
    reference=lambda i, c: {"out": softmax_ref(i["x"])},
    flops=lambda c: 5 * c["R"] * c["C"],
    bytes=lambda c: 4 * 2 * c["R"] * c["C"],
    tol={"*": (1e-4, 1e-6)},
    compute_dtype="fp32",
))


def silu_mul_ref(g, u):
    g = g.astype(F32)
    return g / (1 + np.exp(-g)) * u.astype(F32)


register(KernelSpec(
    name="silu_mul", category="inference",
    description="SwiGLU: silu(g) * u, fp16",
    configs={"quick": dict(T=4, F=512), "decode": dict(T=1, F=8192), "prefill": dict(T=2048, F=8192)},
    make_inputs=lambda c, s: {
        "g": (2 * _rng(s).standard_normal((c["T"], c["F"]))).astype(F16),
        "u": _rng(s + 1).standard_normal((c["T"], c["F"])).astype(F16),
    },
    reference=lambda i, c: {"out": silu_mul_ref(i["g"], i["u"])},
    flops=lambda c: 5 * c["T"] * c["F"],
    bytes=lambda c: 2 * 3 * c["T"] * c["F"],
    tol={"*": (1e-2, 1e-2)},
))


def _gemv_inputs(c, s):
    r = _rng(s)
    return {
        "W": (r.standard_normal((c["N"], c["K"])) / np.sqrt(c["K"])).astype(F16),
        "x": r.standard_normal(c["K"]).astype(F16),
    }


register(KernelSpec(
    name="gemv", category="inference",
    description="y = W @ x (batch-1 decode linear layer), fp16",
    configs={
        "quick": dict(N=256, K=512),
        "up": dict(N=8192, K=2048),
        "down": dict(N=2048, K=8192),
        "lm_head": dict(N=128256, K=2048),
    },
    make_inputs=_gemv_inputs,
    reference=lambda i, c: {"out": i["W"].astype(F32) @ i["x"].astype(F32)},
    flops=lambda c: 2 * c["N"] * c["K"],
    bytes=lambda c: 2 * (c["N"] * c["K"] + c["K"] + c["N"]),
    tol={"*": (2e-2, 2e-2)},
    large=("lm_head",),
))


def _gemm_inputs(c, s):
    r = _rng(s)
    return {
        "x": r.standard_normal((c["M"], c["K"])).astype(F16),
        "W": (r.standard_normal((c["N"], c["K"])) / np.sqrt(c["K"])).astype(F16),
    }


register(KernelSpec(
    name="gemm", category="inference",
    description="y = x @ W^T (prefill linear layer), fp16",
    configs={"quick": dict(M=32, N=256, K=256), "prefill": dict(M=512, N=8192, K=2048)},
    make_inputs=_gemm_inputs,
    reference=lambda i, c: {"out": i["x"].astype(F32) @ i["W"].astype(F32).T},
    flops=lambda c: 2 * c["M"] * c["N"] * c["K"],
    bytes=lambda c: 2 * (c["M"] * c["K"] + c["N"] * c["K"] + c["M"] * c["N"]),
    tol={"*": (2e-2, 2e-2)},
))


# ---- q4_gemv: MLX affine 4-bit format ------------------------------------
# wq: uint32 [N, K/8]; element k of a row lives in word k//8 at bits 4*(k%8)
# (low nibble first). scales, biases: fp16 [N, K/GS]. w = q * scale + bias.

Q4_GROUP = 64


def q4_pack(q: np.ndarray) -> np.ndarray:
    """q: uint8 [N, K] in 0..15 -> uint32 [N, K/8], low nibble = lowest k."""
    N, K = q.shape
    q = q.astype(np.uint32).reshape(N, K // 8, 8)
    shifts = (4 * np.arange(8, dtype=np.uint32))[None, None, :]
    return np.bitwise_or.reduce(q << shifts, axis=-1).astype(np.uint32)


def q4_unpack(wq: np.ndarray) -> np.ndarray:
    N, K8 = wq.shape
    shifts = (4 * np.arange(8, dtype=np.uint32))[None, None, :]
    return ((wq[:, :, None] >> shifts) & 0xF).reshape(N, K8 * 8).astype(np.uint8)


def q4_dequant(wq, scales, biases, group=Q4_GROUP) -> np.ndarray:
    q = q4_unpack(wq).astype(F32)
    N, K = q.shape
    s = np.repeat(scales.astype(F32), group, axis=1)
    b = np.repeat(biases.astype(F32), group, axis=1)
    return q * s + b


def _q4_inputs(c, s):
    r = _rng(s)
    N, K = c["N"], c["K"]
    q = r.integers(0, 16, size=(N, K), dtype=np.uint8)
    scales = (r.uniform(0.5, 1.0, size=(N, K // Q4_GROUP)) / (4 * np.sqrt(K))).astype(F16)
    biases = (-7.5 * scales.astype(F32) + 0.1 * scales.astype(F32) * r.standard_normal(scales.shape)).astype(F16)
    return {
        "wq": q4_pack(q),
        "scales": scales,
        "biases": biases,
        "x": r.standard_normal(K).astype(F16),
    }


register(KernelSpec(
    name="q4_gemv", category="inference",
    description="y = dequant(Wq) @ x, MLX affine 4-bit (group 64), fp16 activations",
    configs={
        "quick": dict(N=256, K=512),
        "up": dict(N=8192, K=2048),
        "down": dict(N=2048, K=8192),
        "lm_head": dict(N=128256, K=2048),
    },
    make_inputs=_q4_inputs,
    reference=lambda i, c: {"out": q4_dequant(i["wq"], i["scales"], i["biases"]) @ i["x"].astype(F32)},
    flops=lambda c: 2 * c["N"] * c["K"],
    bytes=lambda c: c["N"] * c["K"] // 2 + 2 * 2 * c["N"] * (c["K"] // Q4_GROUP) + 2 * (c["K"] + c["N"]),
    tol={"*": (2e-2, 2e-2)},
    large=("lm_head",),
))


# ---- attention_decode -----------------------------------------------------

def attn_decode_ref(q, k, v):
    q, k, v = (a.astype(F32) for a in (q, k, v))
    Hq, D = q.shape
    Hkv = k.shape[0]
    g = Hq // Hkv
    kk = np.repeat(k, g, axis=0)  # [Hq, S, D]
    vv = np.repeat(v, g, axis=0)
    s = np.einsum("hd,hsd->hs", q, kk) / np.sqrt(D)
    p = softmax_ref(s)
    return np.einsum("hs,hsd->hd", p, vv)


def _attn_inputs(c, s):
    r = _rng(s)
    return {
        "q": r.standard_normal((c["Hq"], c["Dh"])).astype(F16),
        "k": r.standard_normal((c["Hkv"], c["S"], c["Dh"])).astype(F16),
        "v": r.standard_normal((c["Hkv"], c["S"], c["Dh"])).astype(F16),
    }


_ATT = dict(Hq=32, Hkv=8, Dh=64)
register(KernelSpec(
    name="attention_decode", category="inference",
    description="one-token GQA attention over a KV cache (32 q-heads, 8 kv-heads, d=64), fp16",
    configs={"quick": dict(_ATT, S=64), "S1024": dict(_ATT, S=1024), "S8192": dict(_ATT, S=8192)},
    make_inputs=_attn_inputs,
    reference=lambda i, c: {"out": attn_decode_ref(i["q"], i["k"], i["v"])},
    flops=lambda c: 4 * c["Hq"] * c["S"] * c["Dh"],
    bytes=lambda c: 2 * (2 * c["Hkv"] * c["S"] * c["Dh"] + 2 * c["Hq"] * c["Dh"]),
    tol={"*": (2e-2, 2e-2)},
))


# ==========================================================================
# Training (fp32)
# ==========================================================================

def softmax_bwd_ref(y, dy):
    y, dy = y.astype(F32), dy.astype(F32)
    return y * (dy - np.sum(dy * y, axis=-1, keepdims=True))


def _softmax_bwd_inputs(c, s):
    r = _rng(s)
    y = softmax_ref(2 * r.standard_normal((c["R"], c["C"])).astype(F32))
    return {"y": y.astype(F32), "dy": r.standard_normal((c["R"], c["C"])).astype(F32)}


register(KernelSpec(
    name="softmax_bwd", category="training",
    description="dx = y * (dy - sum(dy*y)), fp32",
    configs={"quick": dict(R=8, C=512), "train": dict(R=4096, C=4096)},
    make_inputs=_softmax_bwd_inputs,
    reference=lambda i, c: {"dx": softmax_bwd_ref(i["y"], i["dy"])},
    flops=lambda c: 4 * c["R"] * c["C"],
    bytes=lambda c: 4 * 3 * c["R"] * c["C"],
    tol={"*": (1e-4, 1e-6)},
    compute_dtype="fp32",
    outputs=("dx",),
))


def rmsnorm_bwd_ref(x, w, dy, eps=EPS):
    x, w, dy = x.astype(F32), w.astype(F32), dy.astype(F32)
    D = x.shape[-1]
    r = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    xhat = x * r
    dw = np.sum(dy * xhat, axis=0)
    g = dy * w
    dx = r * (g - xhat * np.sum(g * xhat, axis=-1, keepdims=True) / D)
    return {"dx": dx, "dw": dw}


register(KernelSpec(
    name="rmsnorm_bwd", category="training",
    description="RMSNorm backward: x, w, dy -> dx, dw, fp32",
    configs={"quick": dict(T=16, D=256), "train": dict(T=4096, D=2048)},
    make_inputs=lambda c, s: {
        "x": _rng(s).standard_normal((c["T"], c["D"])).astype(F32),
        "w": (1 + 0.1 * _rng(s + 1).standard_normal(c["D"])).astype(F32),
        "dy": _rng(s + 2).standard_normal((c["T"], c["D"])).astype(F32),
    },
    reference=lambda i, c: rmsnorm_bwd_ref(i["x"], i["w"], i["dy"]),
    flops=lambda c: 10 * c["T"] * c["D"],
    bytes=lambda c: 4 * (3 * c["T"] * c["D"] + 2 * c["D"]),
    tol={"*": (1e-3, 1e-4)},
    compute_dtype="fp32",
    outputs=("dx", "dw"),
))


def cross_entropy_ref(logits, targets):
    logits = logits.astype(F32)
    T = logits.shape[0]
    m = logits.max(-1, keepdims=True)
    e = np.exp(logits - m)
    se = e.sum(-1, keepdims=True)
    lse = (np.log(se) + m)[:, 0]
    loss = np.mean(lse - logits[np.arange(T), targets])
    p = e / se
    p[np.arange(T), targets] -= 1.0
    return {"loss": np.array(loss, dtype=F32), "dlogits": (p / T).astype(F32)}


register(KernelSpec(
    name="cross_entropy", category="training",
    description="fused CE forward+backward: logits, targets -> mean loss, dlogits, fp32",
    configs={"quick": dict(T=8, V=1000), "V32k": dict(T=512, V=32000), "V128k": dict(T=512, V=128256)},
    make_inputs=lambda c, s: {
        "logits": (2 * _rng(s).standard_normal((c["T"], c["V"]))).astype(F32),
        "targets": _rng(s + 1).integers(0, c["V"], size=c["T"]).astype(np.int32),
    },
    reference=lambda i, c: cross_entropy_ref(i["logits"], i["targets"]),
    flops=lambda c: 6 * c["T"] * c["V"],
    bytes=lambda c: 4 * (2 * c["T"] * c["V"] + c["T"] + 1),
    tol={"*": (1e-4, 1e-5), "dlogits": (1e-3, 1e-9)},
    compute_dtype="fp32",
    large=("V128k",),
    outputs=("loss", "dlogits"),
))


ADAM = dict(lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.01, step=10)


def adamw_ref(p, g, m, v, lr, beta1, beta2, eps, wd, step):
    p, g, m, v = (a.astype(np.float64) for a in (p, g, m, v))
    p = p - lr * wd * p
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    mhat = m / (1 - beta1**step)
    vhat = v / (1 - beta2**step)
    p = p - lr * mhat / (np.sqrt(vhat) + eps)
    return {"p": p.astype(F32), "m": m.astype(F32), "v": v.astype(F32)}


def adamw_scalars(h=ADAM) -> np.ndarray:
    """Hyperparameters as passed to kernels: lr, b1, b2, eps, wd, bc1, bc2."""
    return np.array([h["lr"], h["beta1"], h["beta2"], h["eps"], h["wd"],
                     1 - h["beta1"] ** h["step"], 1 - h["beta2"] ** h["step"]], dtype=F32)


def _adamw_inputs(c, s):
    r = _rng(s)
    N = c["N"]
    return {
        "p": r.standard_normal(N).astype(F32),
        "g": (0.01 * r.standard_normal(N)).astype(F32),
        "m": (0.001 * r.standard_normal(N)).astype(F32),
        "v": (1e-5 * r.random(N)).astype(F32),
    }


register(KernelSpec(
    name="adamw_step", category="training",
    description="AdamW step with bias correction (PyTorch formula), fp32",
    configs={"quick": dict(N=4096), "16M": dict(N=16 * 2**20)},
    make_inputs=_adamw_inputs,
    reference=lambda i, c: adamw_ref(i["p"], i["g"], i["m"], i["v"], **ADAM),
    flops=lambda c: 15 * c["N"],
    bytes=lambda c: 4 * 7 * c["N"],
    tol={"*": (1e-5, 1e-7)},
    compute_dtype="fp32",
    outputs=("p", "m", "v"),
))


register(KernelSpec(
    name="linear_bwd", category="training",
    description="dx = dy @ W, dW = dy^T @ x, fp32",
    configs={"quick": dict(M=32, N=64, K=128), "train": dict(M=512, N=2048, K=2048)},
    make_inputs=lambda c, s: {
        "x": _rng(s).standard_normal((c["M"], c["K"])).astype(F32),
        "W": (_rng(s + 1).standard_normal((c["N"], c["K"])) / np.sqrt(c["K"])).astype(F32),
        "dy": _rng(s + 2).standard_normal((c["M"], c["N"])).astype(F32),
    },
    reference=lambda i, c: {"dx": i["dy"] @ i["W"], "dW": i["dy"].T @ i["x"]},
    flops=lambda c: 4 * c["M"] * c["N"] * c["K"],
    bytes=lambda c: 4 * (2 * c["M"] * c["K"] + 2 * c["N"] * c["K"] + c["M"] * c["N"]),
    tol={"*": (2e-3, 2e-3)},
    compute_dtype="fp32",
    outputs=("dx", "dW"),
))


def linear_cross_entropy_ref(h, W, targets):
    h, W = h.astype(F32), W.astype(F32)
    ce = cross_entropy_ref(h @ W.T, targets)
    dl = ce["dlogits"]
    return {"loss": ce["loss"], "dh": dl @ W, "dW": dl.T @ h}


register(KernelSpec(
    name="linear_cross_entropy", category="training",
    description="LM head + CE, fwd+bwd: h[T,D], W[V,D], targets -> mean loss, dh, dW, fp32",
    configs={"quick": dict(T=64, D=64, V=1000), "V32k": dict(T=2048, D=2048, V=32000),
             "T8k_V32k": dict(T=8192, D=2048, V=32000), "V128k": dict(T=2048, D=2048, V=128256)},
    make_inputs=lambda c, s: {
        "h": _rng(s).standard_normal((c["T"], c["D"])).astype(F32),
        "W": (_rng(s + 1).standard_normal((c["V"], c["D"])) / np.sqrt(c["D"])).astype(F32),
        "targets": _rng(s + 2).integers(0, c["V"], size=c["T"]).astype(np.int32),
    },
    reference=lambda i, c: linear_cross_entropy_ref(i["h"], i["W"], i["targets"]),
    flops=lambda c: 6 * c["T"] * c["D"] * c["V"] + 6 * c["T"] * c["V"],
    bytes=lambda c: 4 * (2 * c["T"] * c["D"] + 2 * c["V"] * c["D"] + c["T"] + 1),
    # gradients are ~1e-5; atol is relative to the largest reference value (third field)
    tol={"*": (1e-3, 1e-4, True), "loss": (1e-4, 1e-5)},
    compute_dtype="fp32",
    large=("T8k_V32k", "V128k"),
    outputs=("loss", "dh", "dW"),
))


KERNEL_ORDER = list(REGISTRY)

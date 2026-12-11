"""Model FLOPs per training step and MFU (model FLOPs utilization) for train_step rows.

MFU = model FLOPs per step / step time / measured peak FLOP/s.

"Model FLOPs" are the matmul FLOPs the step needs mathematically: forward plus
backward, causal attention counted at half of T^2. Recompute from gradient
checkpointing is NOT counted (that would be hardware FLOPs utilization, HFU), so
checkpointing lowers MFU by the time it costs. Norms, softmax, RoPE and the
optimizer are not counted: they are small next to the matmuls at this size.

Full fine-tune: forward 2 FLOPs per weight per token, backward 4 (activation and
weight gradients), so 6 * weights * T, plus attention 2 * T^2 * H * d per layer
forward (QK^T and PV, causal) and twice that backward.

LoRA (as built by arena/train_step.py: adapters on the last `lora_layers`
layers, everything else frozen): layers below the first adapter run forward
only; adapted layers run forward plus the activation-gradient half of the
backward (4 per weight per token); the frozen tied head runs forward plus dh
(4 per weight per token). Adapter FLOPs are negligible and not counted.
"""

from __future__ import annotations

import json
from pathlib import Path


def layer_weights(cfg: dict) -> int:
    D, H, Hkv, d, F = (cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"],
                       cfg["head_dim"], cfg["intermediate_size"])
    attn = D * H * d + 2 * D * Hkv * d + H * d * D  # q, k, v, o projections
    mlp = 3 * D * F  # gate, up, down
    return attn + mlp


def step_flops(mode: str, T: int, B: int = 1, cfg: dict | None = None, lora_layers: int = 16) -> float:
    if cfg is None:
        from arena.train_step import QWEN3_0_6B as cfg
    L, H, d, V, D = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["head_dim"], cfg["vocab_size"], cfg["hidden_size"]
    Pl, head = layer_weights(cfg), V * D
    attn_fwd = 2.0 * T * T * H * d  # per layer: QK^T + PV, causal half
    if mode == "full":
        per_seq = 6.0 * T * (L * Pl + head) + 3 * attn_fwd * L
    elif mode == "lora":
        frozen = L - lora_layers
        per_seq = (2.0 * T * Pl + attn_fwd) * frozen + (4.0 * T * Pl + 3 * attn_fwd) * lora_layers + 4.0 * T * head
    else:
        raise ValueError(mode)
    return B * per_seq


def measured_peak_tflops(dtype: str = "bfloat16") -> tuple[float, str]:
    """Latest measured matmul peak for this dtype from results/*.json or results/ceilings*.json.
    bf16 falls back to the fp16 measurement (same matmul units) if bf16 wasn't measured."""
    root = Path(__file__).resolve().parent.parent / "results"
    key = {"bfloat16": "peak_tflops_bf16", "float16": "peak_tflops_fp16", "float32": "peak_tflops_fp32"}[dtype]
    best = None
    for p in sorted(root.glob("*.json")):
        try:
            c = json.loads(p.read_text()).get("ceilings") or {}
        except Exception:
            continue
        for k in ([key] + (["peak_tflops_fp16"] if dtype == "bfloat16" else [])):
            if k in c:
                best = (float(c[k]), f"{p.name}:{k}")
                break
    if best is None:
        raise FileNotFoundError("no measured ceilings in results/")
    return best


def mfu(row: dict, peak_tflops: float | None = None) -> float | None:
    if not row.get("step_s_median") or row.get("mode") not in ("full", "lora"):
        return None
    if peak_tflops is None:
        peak_tflops = measured_peak_tflops(row.get("dtype", "bfloat16"))[0]
    return step_flops(row["mode"], row["seq"], row.get("batch", 1)) / row["step_s_median"] / (peak_tflops * 1e12)

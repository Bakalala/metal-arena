# Bigger models on a 16 GB Mac: plan

Status: Milestone A in progress (first measured results below). The budget tables are paper arithmetic; measured rows are marked.
Ground rules unchanged: measured numbers only, median of 3, honest failures, real-footprint + swap reported.

## Prerequisite: roofline baseline
Measure this machine's peak matmul FLOP/s (fp32/bf16/fp16) and peak memory bandwidth.
Report every training run as MFU and every decode run as % of peak bandwidth.

## Milestone A: full fine-tune of 1.5B, then 3B, in RAM
Goal: "full-parameter fine-tune of a 3B model on a 16 GB Mac", with no SSD involved.

Paper budget (bf16 weights):
| model | weights | 8-bit Adam (2 states) | grads |
|---|---|---|---|
| 1.5B | ~3 GB | ~3 GB | ~0 if fused |
| 3B | ~6 GB | ~6 GB | ~0 if fused |

Levers, in order:
1. 8-bit Adam (blockwise quantized states); compare Adafactor and Adam-mini.
2. Fused per-layer update during backward (LOMO-style), so the full gradient is never stored.
   Gradient clipping needs a two-pass or per-layer variant.
3. Activation checkpointing plus the existing CCE loss and buffer-cache-off settings.
4. Check: with an equal token budget, the loss curve matches a reference run (to within noise).

Deliverable: max context length that fits per model size, stock vs ours, with MFU.

### Measured so far (2026-12-11, [`big-ft.jsonl`](../results/train/big-ft.jsonl))

Setup: [`arena/big_ft.py`](../arena/big_ft.py), a layer-wise backward that updates each layer as soon as its gradients exist (only each layer's input is saved). Also our attention, cce_dev and the MLX buffer cache off. One run per row, 3 timed steps. MFU counts model FLOPs only (no recompute), on the measured bf16 peak of 3.65 TFLOP/s.

| model, optimizer state | tokens | tok/s | MFU | MLX peak | real footprint | swapped |
|---|---|---|---|---|---|---|
| 0.6B, bf16 Adam | 2,048 | 461 | 54% | 4.78 GiB | 5.10 GiB | 0 |
| 0.6B, 8-bit Adam | 2,048 | 378 | 44% | 3.74 GiB | 4.04 GiB | 189 MiB |
| 1.7B, 8-bit Adam | 1,024 | 115 | 34% | 9.51 GiB | 9.84 GiB | 325 MiB |
| **1.7B, 8-bit Adam** | **2,048** | 146 | 44% | 9.52 GiB | 9.85 GiB | **0** |
| **1.7B, 8-bit Adam** | **4,096** | 163 | 52% | 9.52 GiB | 9.85 GiB | **0** |
| 1.7B, 8-bit Adam | 8,192 | 156 | 56% | 9.75 GiB | 10.02 GiB | 2.0 GB |
| 1.7B, 8-bit Adam | 16,384 | 130 | 57% | 11.51 GiB | 11.85 GiB | 5.0 GB |
| 1.7B, bf16 Adam | 1,024 | Metal out of memory | | | | |

- **A full-parameter fine-tune of a 1.7B model (Qwen3-1.7B shapes) runs on a 16 GB M4**, swap-free at 2k and 4k tokens.
- **8-bit Adam is what makes it fit.** The same loop with bf16 Adam state runs out of memory at 1k tokens. Stock mlx-lm stores every gradient at once on top of that, so it needs strictly more.
- **Memory is mostly fixed:** 6.61 GiB static (weights plus 3.41 GiB of 8-bit Adam state), and the peak is flat from 1k to 4k. The ~2.9 GiB above static is mostly the embedding update (extra copies of the 151,936 × 2,048 table) and the tied head gradient held through the layer loop (0.62 GB), by arithmetic. Trimming them is the next step toward 8k+.
- **8-bit Adam's cost:** the update adds about 1 s per step at 0.6B (5.42 vs 4.44 s; −18% tok/s at 2k). It's plain MLX ops, so a fused Metal kernel is the obvious fix.
- **Loss:** 4 steps on random tokens give the same loss with bf16 and 8-bit states (12.434 → 12.165 for both). That says nothing about longer training, so a real loss-curve comparison is still to do.
- The 1k swap (325 MiB) at the same footprint as the clean 2k/4k runs looks environmental; the machine held 3.5 GB of swap from earlier runs.

## Milestone B: full fine-tune of 7B streamed from an EXTERNAL SSD (demo)
Hard rule: all write traffic goes to an external Thunderbolt/USB4 NVMe. The internal SSD is never used
for weights, optimizer state or swap. Refuse to start if the target path is on the internal disk.

Design (ZeRO-Infinity-style, adapted to unified memory):
- Weights (bf16, ~14 GB) and 8-bit Adam states (~14 GB) live on the external SSD, sharded per layer.
- Forward: stream layer i in, compute, evict; checkpoint the layer inputs only.
- Backward: stream layer i in again, recompute, take grads, do the fused Adam update, and write layer i + its states back.
- Double-buffer: prefetch layer i+1 while computing layer i (async reads overlap the GPU).
- Large token batches per step (gradient accumulation inside the layer loop), so compute dominates I/O.
  Paper estimate: ~42 GFLOP/token puts a 16k-token step in the minutes range, while ~30–40 GB of I/O at
  external-NVMe speed takes tens of seconds. Measure this before believing it.

Measure and report:
- Step time, split into compute, read stall and write stall.
- Bytes read/written per step, and projected TB written per day (wear).
- Real footprint and swap (must stay at 0).
- MFU, and the loss on a small fine-tune versus 0.5B/1.5B baselines.

Risks: external drive throughput (the enclosure matters), APFS caching inflating results (use F_NOCACHE),
weights getting corrupted by an interrupted write-back (write to temp, then rename per layer).

## Side tracks (cheap)
- 7B QLoRA context-length push using our memory work (MLX-LM supports this already, so compare against it).
- 7B 4-bit decode vs bandwidth roofline.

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
- **Memory before the trim:** 6.61 GiB static (weights plus 3.41 GiB of 8-bit Adam state), with the peak ~2.9 GiB above it even at 1k tokens. What that was is measured in the next section.
- **8-bit Adam's cost before the kernel:** the update added about 1 s per step at 0.6B (5.42 vs 4.44 s; −18% tok/s at 2k).
- **Loss:** 4 steps on random tokens give the same loss with bf16 and 8-bit states (12.434 → 12.165 for both). That says nothing about longer training, so a real loss-curve comparison is running (fp32 vs bf16 vs 8-bit state, plus linear 8-bit as a negative control; [`scripts/loss_curve.py`](../scripts/loss_curve.py)).
- The 1k swap (325 MiB) at the same footprint as the clean 2k/4k runs looks environmental; the machine held 3.5 GB of swap from earlier runs.

### Memory trim and a fused 8-bit Adam kernel (2026-12-11)

**Where the ~2.9 GiB went** (1.7B, 2k tokens, measured per phase with `--mem-trace`; static 6.61 GiB):

| phase | peak in phase | what it was |
|---|---|---|
| forward | 6.96 GiB | |
| head | 7.54 GiB | the head gradient dW (0.58 GiB) |
| layer loop | 9.34 GiB | recompute + vjp and the Python 8-bit update in one graph (+1.86 GiB per layer: vjp alone +0.49, update about +0.33); dW held through the loop |
| embedding update | **9.52 GiB** | mostly the grad-norm sum: `square(g.astype(fp32)).sum()` made a 1.16 GiB fp32 copy of the 311M-element gradient; plus chunk outputs, `concatenate` and the summed gradient |

**Changes** (all tested to give the same updates; [`arena/adam8_metal.py`](../arena/adam8_metal.py), [`arena/big_ft.py`](../arena/big_ft.py)):
- **A fused Metal kernel for 8-bit Adam:** it decodes, steps and re-encodes in one pass per tensor, one simdgroup per 64-element block, with no fp32 temporaries. It is **bitwise equal** to the Python implementation in 24 step comparisons (bf16/fp16/fp32 weights, weight decay, linear and log codes, stochastic rounding, blocks of 32/64/128, padded blocks). Matching needed `precise::sqrt` and `precise::log`.
- **Big tensors update in place,** chunk by chunk, into the weight's own buffer. This needed an `mx.synchronize()` before each write: without it, every chunk silently copied the whole table (660 vs 98 MB extra).
- **The grad-norm sum runs in chunks** for tensors over 2^24 elements (only the reported norm can differ, in its last fp32 bits; with clipping on, the exact expression is kept).
- **The tied head gradient is no longer held:** right after the head, the embedding rows that the step's tokens don't touch are updated from dW. Only the touched rows of dW are kept, for the end. Weights and state are bitwise identical.
- **Opt-in for long sequences:**
  - `--layer-vjp split`: differentiate attention and MLP one after the other.
  - `--mlp-chunk N`: the MLP backward runs in token chunks. Bitwise equal; halves the 16k MLP peak.
  - `--save-every K`: keep 1 in K layer inputs and recompute the rest.

**Before / after** (one run of 3 timed steps per row unless noted; MFU on the 3.65 TFLOP/s bf16 peak; swap is the system-wide counter):

| model | tokens | options | before: tok/s · MFU · footprint · swap | after: tok/s · MFU · footprint · swap |
|---|---|---|---|---|
| 0.6B | 2,048 | | 378 · 44% · 4.04 GiB · 189 MiB | **493 · 58%** · 3.14 GiB · 0 |
| 1.7B | 2,048 | | 146 · 44% · 9.85 GiB · 0 | **203 · 61%** · 7.91 GiB · 0.63 GB (two later runs: 0) |
| 1.7B | 4,096 | | 163 · 52% · 9.85 GiB · 0 | **191 · 61%** · 8.18 GiB · 0 |
| 1.7B | 8,192 | | 156 · 56% · 10.02 GiB · 2.0 GB | **169 · 61%** · 9.23 GiB · 1.26 GB; repeat 9.26 GiB · **0** |
| 1.7B | 8,192 | long-seq options | | 135 · 49% · 8.20 GiB · 0.43 GB |
| 1.7B | 16,384 | default (before) / long-seq options (after) | 130 · 57% · 11.85 GiB · 5.0 GB | 104 · 46% · 9.03 GiB · 2.4 GB; repeat 106 · 46% · 2.9 GB |

"Long-seq options" are `--layer-vjp split --mlp-chunk 2048 --save-every 4`.

- **The kernel made 8-bit Adam cheaper than bf16 Adam was:** 0.6B at 2k is now 4.15 s per step (Python 8-bit path, same session: 5.50 s; bf16 Adam row above: 4.44 s).
- **The 1.7B runs 2k–8k at ~61% MFU,** with footprint down 1.7–1.9 GiB at 2k and 4k.
- **8k is swap-free on a repeat run** (the first run swapped 1.26 GB at the same footprint).
- **16k still swaps** (2.4 and 2.9 GB) even though its footprint (9.03 GiB) is below where 8k ran clean, so footprint alone doesn't explain the paging there. Not solved.
- The GPU backward isn't run-to-run reproducible (it wasn't before these changes either), so the GPU equivalence tests feed fixed gradients. Tests: [`tests/test_big_ft.py`](../tests/test_big_ft.py) (CPU) and [`tests/test_adam8_metal.py`](../tests/test_adam8_metal.py) (GPU); full suite 617 passed, 42 skipped.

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

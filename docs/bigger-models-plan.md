# Bigger models on a 16 GB Mac: plan

Status: Milestone A: **a full fine-tune of a 3B model (Qwen3 architecture, Qwen2.5-3B dimensions) runs in RAM on the 16 GB M4, swap-free at 1k, 2k and 4k tokens**, with 4-bit Muon momentum after memory trim round 2 (see "3B" below; 8-bit Muon and 8-bit Adam still don't fit). The budget tables are paper arithmetic; measured rows are marked.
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
- **Loss:** 4 steps on random tokens give the same loss with bf16 and 8-bit states (12.434 → 12.165 for both). That says nothing about longer training, The 1,000-step loss curves are in the optimizer section below.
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

### Memory trim, round 2: the transient above static (2026-12-12)

Before this, peak − static grew with model size: footprint − static was 1.06 GB at 0.6B / 2k and 1.69–1.74 GB at 1.7B / 4k (fused 8-bit Muon), and 3B with 4-bit Muon swapped before its first step. Goal: find where that came from and cut it without changing the math.

**How it was traced.** `--mem-trace` now prints each phase to stderr right away, with a wall-clock stamp, flushed, so a killed run still says how far it got. It also traces model build and the first (warmup) step. `--trace-layers` adds a mark after every layer's forward, backward, gradient-norm sum and each matrix's update. All numbers below are measured unless marked as arithmetic.

**The cause.** Within one `mx.eval`, MLX keeps every intermediate of the graph alive until the GPU command buffers that use it complete. So a phase's transient is about the sum of all its temporaries, not the largest one. Measured on the 3B MLP matrix (11008 × 2048 bf16, 45 MB), one Newton–Schulz step evaluated as one graph needed 667 MB above its inputs: 5 iterations' worth piled up. Evaluating each iteration on its own needed 160 MB and gave bitwise the same result. Three phases had transients like this (1.7B, 1k tokens, 4-bit Muon, static 4.52 GiB):

| phase (1.7B, 1k) | peak before | what it was | peak after |
|---|---|---|---|
| forward | 4.69 GiB | saved layer inputs (0.11 GiB) | 4.69 GiB |
| head | 5.28 GiB | the full tied head gradient dW [V, D] bf16 (0.58 GiB) | 4.70 GiB |
| embedding rows (pass 1) | 5.34 GiB | dW held + chunk temporaries | 4.80 GiB |
| layer loop: backward | 4.94 GiB | one layer's gradients (0.09 GiB) + recompute/vjp temporaries | 4.94 GiB (unchanged) |
| layer loop: Muon update | **5.36 GiB** | the whole layer's update as one graph: +0.76 GiB above the gradients (7 matrices' momentum, Newton–Schulz iterations, old + new weights) | 4.81 GiB |
| embedding (pass 2) | 4.53 GiB | | 4.53 GiB |
| **step peak** | **5.36 GiB (static + 0.84)** | | **4.94 GiB (static + 0.42)** |

The [V, D] head gradient is the same size at 1.7B and 3B (both have hidden 2048 and the 151,936 vocab). The Muon update graph grows with the layer's matrices, which is why the transient grew with model size.

**Cuts** (all on by default; the same updates as before, checked bitwise in tests):
1. **Muon updates one matrix at a time** (`Muon8bit.update_inplace`, used by the trainer for the Muon groups). Each weight is taken out of the module, its momentum step and Newton–Schulz run, and the old buffer is freed before the next matrix starts. Each gradient is released right after its own update. The group's gradient-norm sum is evaluated first, so it no longer holds the gradients. At 1.7B / 1k the layer-update peak went from 5.36 to 5.11 GiB.
2. **Newton–Schulz evaluated per iteration** (normalize, 5 iterations, weight update as separate compiled pieces). The ops are the same, so the result is bitwise equal. Layer-update peak: 5.11 → 4.81 GiB.
   - Done synchronously this cost 7–8% per step at 1.7B / 1k (27.6–27.7 vs 25.6–25.8 s), because the GPU idles while Python builds the next piece.
   - So the pieces are submitted with `mx.async_eval` and waited for one piece later (`--muon-pipeline 1`, the default). At most two pieces' temporaries are in flight. Per 3B layer (microbenchmark, all 7 matrices): one graph 1,006 ms and 700–856 MB; synchronous pieces 1,054–1,056 ms and 270–286 MB; pipelined 1,021–1,031 ms and 413–447 MB. `--muon-pipeline 0` keeps the least-memory synchronous mode.
3. **The tied head gradient by rows.** The head vjp now runs with W held constant, giving loss, dh and the final norm's gradient. dW is then computed one embedding-optimizer chunk (8,192 vocab rows) at a time, inside the embedding's pass-1 update, right before that chunk is updated (`cce_dev`'s new `dw_rows`; `LayerwiseTrainer(head_grad_rows=True)`, `--no-head-grad-rows` to turn it off). Each vocab row's dW is reduced over the tokens on its own, so the rows are bitwise those of the full dW. The full [V, D] dW (0.58 GiB) is never allocated. The gradient-norm sum uses the same row chunks and order, so the reported norm is unchanged too. Head 5.28 → 4.70 GiB, embedding rows 5.34 → 4.80 GiB.

Tests (`tests/test_muon8.py`, `tests/test_muon8_metal.py`, `tests/test_cce_dev.py`):
- `update_inplace` == `update` bitwise for int8 / int4 / fp32 momentum, with and without weight decay, pipeline 0 / 1 / 3. This holds on the CPU (Python path), on the GPU (fused kernel), and for the trainer's step on the CPU (weights, state, losses, grad norms).
- `dw_rows` slices concatenate to the vjp's dW bitwise (bf16 / fp32, acc and tile kernels, gradient filtering on).
- The embedding pass-1 update fed by `dw_rows` == fed the full dW, bitwise (fused and Python 8-bit Adam).
- A trainer smoke test on the GPU: same first loss, and training tracks the full-dW path. The GPU backward isn't reproducible run to run, so exact equality is tested on the pieces.

**Before / after** (interleaved in one session, one process per run, 3 timed steps each, median step; "off" = `--muon-inplace off --no-head-grad-rows`, the previous code paths; [`big-ft.jsonl`](../results/train/big-ft.jsonl)):

| model, tokens, optimizer | off: step (s) · MLX peak · footprint | on: step (s) · MLX peak · footprint | change |
|---|---|---|---|
| 0.6B, 2,048, 4-bit Muon | 7.68 · 2.40 GiB · 2.67 GiB | 7.84 · 2.06 GiB · 2.32 GiB | peak −0.34 GiB, footprint −0.35 GiB, +2.1% time (1 pair) |
| 1.7B, 1,024, 4-bit Muon | 25.78, 25.74 · 5.36 GiB · 5.73 GiB | 26.22, 26.18 · **4.94 GiB** · **5.21 GiB** | peak −0.42 GiB, footprint −0.52 GiB, **+1.7% time** |
| 1.7B, 4,096, 4-bit Muon | 41.75, 41.63 · 5.80 GiB · 6.09–6.14 GiB | 41.98 · 5.80 GiB · 6.08 GiB | −0.01 GiB, +0.6% time (one "on" run; a second was killed, below) |
| 1.7B, 4,096, 8-bit Muon | 41.74 · 6.50 GiB · 6.79 GiB | 42.28 · 6.49 GiB · 6.78 GiB | −0.01 GiB, +1.3% time (1 pair) |

- **At 1k–2k the transient halved** (+0.84 → +0.42 GiB over static at 1.7B / 1k; +0.76 → +0.42 at 0.6B / 2k).
- **At 4k nothing changed, because the layer backward is the largest phase there.** Its peak (5.80 GiB at 1.7B) is one layer's recompute + vjp temporaries + gradients + the saved inputs, which these cuts don't touch. The existing `--layer-vjp split`, `--mlp-chunk` and `--save-every` do.
- **Speed: +0.6 to +2.1% per step** with the pipelined update. Synchronous pieces (`--muon-pipeline 0`): 27.61 s at 1.7B / 1k (+7%). The head-by-rows change cost nothing measurable: 27.65 / 27.66 s with it vs 27.71 / 27.58 s without, both synchronous, same session.
- One "on" run at 1.7B / 4k was killed by the swap watchdog. System swap jumped 1,732 → 2,269 MB within one second during a timed step, while the process footprint was about 6 GiB. The identical run before it was clean. This is recorded in the jsonl and probably background paging; not confirmed. One 8-bit "on" run swapped 210 MB at a footprint below the "off" run's.
- **What's left above static** (after the cuts, MLX peak − static): 0.42 GiB at 0.6B / 2k and 1.7B / 1k, 1.28 GiB at 1.7B / 4k, 0.57 GiB at 3B / 1k, 0.95 GiB at 3B / 2k. That is the saved layer inputs plus the layer backward. Measured per layer at 3B shapes (2-layer model, small vocab): the backward needs +0.41 / +0.66 / +1.15 GiB over its inputs at 1k / 2k / 4k. With `--layer-vjp split` that is +0.32 / +0.50 / +0.88, and with `--mlp-chunk 1024` added, +0.48 at 4k. Footprint − MLX peak is 0.26–0.34 GiB (runtime, kernels).

### Optimizer state: loss curves, and 8-bit Muon (2026-12-11/12)

Does 8-bit optimizer state change how training goes? And is Muon a better optimizer to quantize? Muon keeps one momentum and no second moment, the state the literature finds risky to quantize.

**Setup** ([`scripts/loss_curve.py`](../scripts/loss_curve.py), [`loss-curve-0.6b.jsonl`](../results/train/loss-curve-0.6b.jsonl)):
- Model and data: Qwen3-0.6B shapes from the same random init, trained on the same bytes of the Python standard library's source, in the same order. Batch 2 × 1,024 tokens, 1,000 steps, learning rate 3e-4 for every run, no schedule.
- Held-out loss: 16 windows taken right after the training bytes, every 50 steps.
- Muon: [`arena/muon8.py`](../arena/muon8.py) for the decoder layers, with the update scaled as in Moonlight so it shares Adam's learning rate. The embedding stays on 8-bit Adam.
- One run per optimizer.

![held-out loss vs step](img/loss-curves-0.6b.png)

| held-out loss at step | fp32 Adam | bf16 Adam | 8-bit Adam (log) | 8-bit Adam (linear) | fp32 Muon | 8-bit Muon (linear) |
|---|---|---|---|---|---|---|
| 100 | 3.296 | 3.294 | 3.302 | 3.212 | 2.899 | 2.894 |
| 300 | 3.106 | 3.116 | 3.028 | 3.082 | 2.642 | 2.654 |
| 500 | 2.639 | 2.649 | 2.665 | | 2.083 | 2.083 |
| 800 | 2.403 | 2.405 | 2.369 | | 1.711 | 1.693 |
| 1000 | 1.914 | 1.952 | 1.887 | | 1.160 | 1.164 |
| wall time | 75 min | 75 min | 75 min | 21 min (300 steps) | 128 min | 147 min |

- **8-bit state changed nothing measurable,** for Adam or for Muon. The fp32, bf16 and 8-bit curves of each optimizer stay within ±0.08 of each other with no consistent order. Linear 8-bit Adam, run as a control expected to do worse, did not do worse over its 300 steps.
- **Muon reached a much lower loss per step:** 1.16 against 1.89–1.95 at step 1000, and it led from step 50 on.
- **Muon also won at matched wall time,** though by less: 8-bit Muon at step 500 (74 min) was at 2.08, while 8-bit Adam at step 950 (71 min) was at 2.39. The step-1000 points are left out of this comparison because both families drop there: the last training files sit next to the held-out bytes.
- **A higher learning rate did not help Adam.** To check that 3e-4 wasn't simply too low for Adam, 8-bit Adam was rerun at 1e-3 and 3e-3 with everything else the same ([`loss-curve-0.6b-lr.jsonl`](../results/train/loss-curve-0.6b-lr.jsonl), one run each):

  | 8-bit Adam, held-out at step | lr 3e-4 | lr 1e-3 | lr 3e-3 | 8-bit Muon, lr 3e-4 |
  |---|---|---|---|---|
  | 100 | 3.302 | 3.471 | 3.582 | 2.894 |
  | 500 | 2.665 | 2.919 | 3.491 | 2.083 |
  | 950 | 2.390 | 2.651 | 3.372 | 1.757 |
  | 1000 | 1.887 | 2.260 | 3.276 | 1.164 |

  3e-4 was the best of the three for Adam, so Muon's lead isn't an artifact of a too-low Adam rate in this range. Rates below 3e-4, a warmup or a decay schedule were not tried, for either optimizer.
- **Caveats:**
  - One run each, no learning-rate schedule, Muon's rate not swept, and training from scratch rather than fine-tuning a pretrained model.
  - The GPU backward isn't run-to-run reproducible, and that matters early: two identical runs gave held-out 8.48 and 8.58 after step 1 (a third run of linear 8-bit gave 8.26). Late-run noise hasn't been measured.
  - So "Muon is better" holds here for this setup; it is not yet a general claim.

**Speed and memory** (`--opt muon8`; one run of 3 timed steps per row, the 0.6B rows in the same session; [`big-ft.jsonl`](../results/train/big-ft.jsonl)):

| model, tokens | optimizer | tok/s | step | optimizer state | real footprint | swapped |
|---|---|---|---|---|---|---|
| 0.6B, 2,048 | 8-bit Adam | 489 | 4.18 s | 1.18 GiB | 3.14 GiB | 0 |
| 0.6B, 2,048 | 8-bit Muon | 232 | 8.83 s | 0.74 GiB | 3.23 GiB | 0 |
| 1.7B, 4,096 | 8-bit Adam (row above) | 191 | 21.4 s | 3.41 GiB | 8.18 GiB | 0 |
| 1.7B, 4,096 | 8-bit Muon | 90 | 45.5 s | 2.01 GiB | 7.27 GiB | 0 |
| 1.7B, 8,192 | 8-bit Muon | 113 | 72.5 s | 2.01 GiB | 7.89 GiB | 0.81 GB |

- **Muon's state is 1.4 GiB smaller at 1.7B,** and the footprint about 0.9 GiB lower at 4k.
- **The cost is the orthogonalization:** +4.7 s per step at 0.6B and +24 s at 1.7B. By arithmetic, Newton–Schulz is ~1.1e13 and ~6.7e13 FLOPs per step, about 3.5 s and 22 s at the measured matmul peak.
  - That cost doesn't grow with tokens, so its share falls with longer sequences or bigger batches (1.7B: 2.1× slower at 4k, 1.5× at 8k).
  - The 8-bit momentum's plain-MLX decode and encode add the rest: 8-bit Muon took 147 min against 128 min for fp32 Muon on the same curve. The fused kernel below takes most of that back.
- The 0.81 GB swapped at 8k came at a footprint below the swap-free 8-bit Adam 8k run, so it is probably background paging; not confirmed.

**Fused 8-bit momentum kernel** ([`arena/muon8_metal.py`](../arena/muon8_metal.py), 2026-12-12):
- What it does: one Metal pass per weight matrix replaces the plain-MLX decode → momentum → Nesterov blend → re-encode. It reads the gradient and the int8 codes + block scales and writes the new codes + scales and the Newton–Schulz input. It uses one simdgroup per 64-element block, as the 8-bit Adam kernel does, and supports both the linear and the log code. Newton–Schulz is unchanged.
- How it's used: `Muon8bit(fused=None)` turns it on for the int8 formats when the GPU is the default device. `fused=True/False` overrides that, and the CLI flag is `--muon-fused auto|on|off`. The Python path stays as the reference.
- Correctness: it is **bitwise equal** to the Python path. This holds for u, codes and scales over 4 steps, on sizes not divisible by 64, bf16/fp16/fp32 gradients, Nesterov on and off, and both codes. It also holds for weights and all state over 10 optimizer steps, and for the trainer's `muon_factory` optimizers on a tiny model with fixed gradients. Tests: [`tests/test_muon8_metal.py`](../tests/test_muon8_metal.py), 88 tests. As a check, replacing one multiply-add with an `fma` fails 56 of the 60 kernel tests. Full suite: 719 passed, 42 skipped.
- Speed and memory: kernel off vs on, interleaved off/on/off/on in one session, one process per run, 3 timed steps per run; [`big-ft.jsonl`](../results/train/big-ft.jsonl):

  | model, tokens | momentum | step times (s) | median step | tok/s | MFU | MLX peak | footprint | swapped |
  |---|---|---|---|---|---|---|---|---|
  | 0.6B, 2,048 | Python | 8.60, 8.68, 8.59 | 8.60 s | 238 | 27.9% | 2.92 GiB | 3.20 GiB | 0 |
  | 0.6B, 2,048 | **fused** | 7.39, 7.40, 7.49 | **7.40 s** | 277 | 32.4% | 2.57 GiB | 2.84 GiB | 0 |
  | 0.6B, 2,048 | Python | 8.62, 8.64, 8.78 | 8.64 s | 237 | 27.8% | 2.92 GiB | 3.20 GiB | 0 |
  | 0.6B, 2,048 | **fused** | 7.68, 7.75, 7.79 | **7.75 s** | 264 | 31.0% | 2.57 GiB | 2.84 GiB | 0 |
  | 1.7B, 4,096 | Python | 45.30, 45.52, 45.41 | 45.4 s | 90 | 29.0% | 6.89 GiB | 7.18 GiB | 0 |
  | 1.7B, 4,096 | **fused** | 41.59, 41.77, 41.94 | **41.8 s** | 98 | 31.5% | 6.50 GiB | 6.83 GiB | 191 MB |
  | 1.7B, 4,096 | Python | 45.21, 45.34, 45.20 | 45.2 s | 91 | 29.1% | 6.89 GiB | 7.20 GiB | 0 |
  | 1.7B, 4,096 | **fused** | 41.61, 41.79, 41.63 | **41.6 s** | 98 | 31.6% | 6.50 GiB | 6.79 GiB | 405 MB |

- **Faster by 0.9–1.2 s per step at 0.6B (−10 to −14%) and 3.4–3.8 s at 1.7B (−8%).** The ranges come from pairing each Python run with each fused run of the same size. The fused runs also use 0.35–0.39 GiB less MLX peak and 0.35–0.41 GiB less footprint, consistent with the fp32 decoded momentum and the encode temporaries no longer being materialized (not traced).
  - By arithmetic, the curve's 147 − 128 min gap is ~1.1 s per step (at batch 2 × 1,024, a different shape from these rows), about what the kernel saved here at 0.6B. Not measured: fp32 Muon was not rerun in this session, and the 1,000-step curve was not rerun with the kernel.
- **Both fused 1.7B runs swapped (191 and 405 MB)**, though their footprint was ~0.4 GiB lower than the swap-free Python runs. System swap was already 4.3 GB in use before the A/B and 5.75 GB after, so this is probably background paging; not confirmed. The fused runs' step times stayed within 0.35 s of each other.
- 8-bit Muon is still slower per step than 8-bit Adam (4.18 s at 0.6B, 21.4 s at 1.7B / 4k in the table above). Most of the rest is Newton–Schulz.

**4-bit Muon momentum** (`state_format="int4_linear"`, `--opt muon4`; [`arena/muon8.py`](../arena/muon8.py), [`arena/muon8_metal.py`](../arena/muon8_metal.py), 2026-12-12). Built to make room for 3B.
- Format:
  - Signed linear codes s·k/7 with k in −7..7, stored as sign-magnitude nibbles, two per byte (element 2i in the low nibble). An all-zero byte decodes to two zeros, so zero-initialized state is m = 0.
  - One fp32 absmax scale per block of **128**. At 4 bits the scale is a bigger share than at 8: 0.0625 B/param at block 64 (+12.5% on the 0.5 B/param of codes) vs 0.031 at 128 (+6.25%), which is 87 MB at 3B. On synthetic Gaussian momentum, one encode's relative error was 10.7% at block 64 and 11.7% at 128. 128 is also the block 4-bit Adam uses for its first moment (Li et al. 2023, arXiv 2309.01507).
  - State: **0.53 B/param** (8-bit: 1.06).
  - `int4_log` (log-spaced levels, same layout) is also there. Of D = 10, 30, 100 and 1000, D = 10 tracked fp32 momentum best on synthetic gradients, and still no better than linear, so it was not run on the curve.
- The error is not small at 4 bits. Re-encoding the EMA every step accumulates rounding noise, about √(1/(1−μ²)) ≈ 3.2× one encode at μ = 0.95. In the unit test (20 steps of Gaussian gradients) the stored momentum ends 31–33% (relative norm) off the fp32 momentum, with cosine 0.95. 8-bit linear ends 1.6–1.7% off. Stochastic rounding was worse (56% on synthetic data), so encoding stays round-to-nearest.
- Kernel: the same single Metal pass as the 8-bit one (decode → EMA → Nesterov blend → re-encode). Each lane owns whole bytes, i.e. element pairs, so there are no partial-byte writes. It is **bitwise equal** to the Python path for u, codes and scales. Tested over 4 steps on odd sizes (including an odd element count), bf16/fp16/fp32, Nesterov on and off, linear and log codes, and blocks 64/128/256/512. It also matches for weights and all state over 10 optimizer steps, and for the trainer with fixed gradients. The existing 8-bit tests are unchanged and pass.
- Tests: [`tests/test_muon8.py`](../tests/test_muon8.py) (CPU) covers state bytes per param, the pack/unpack round trip, the one-encode bound |err| ≤ blockmax/14, a tracking bound vs fp32 momentum (the accumulated per-step bound plus norm and cosine checks), state arithmetic = allocated bytes, and training. [`tests/test_muon8_metal.py`](../tests/test_muon8_metal.py) has 102 new GPU tests.

**Loss curve, 4-bit vs 8-bit vs fp32 Muon.** Same setup as the curves above: 0.6B, batch 2 × 1,024, 1,000 steps, lr 3e-4, held-out every 50 steps ([`loss-curve-0.6b-muon4.jsonl`](../results/train/loss-curve-0.6b-muon4.jsonl)). One run each; the 4-bit run used the fused kernel. The chart above includes it.

| held-out loss at step | fp32 Muon | 8-bit Muon | **4-bit Muon** | 4-bit − 8-bit | 8-bit Adam (log) |
|---|---|---|---|---|---|
| 100 | 2.899 | 2.894 | 3.014 | +0.120 | 3.302 |
| 300 | 2.642 | 2.654 | 2.811 | +0.157 | 3.028 |
| 500 | 2.083 | 2.083 | 2.200 | +0.117 | 2.665 |
| 800 | 1.711 | 1.693 | 1.820 | +0.127 | 2.369 |
| 950 | 1.788 | 1.757 | 1.887 | +0.130 | 2.390 |
| 1000 | 1.160 | 1.164 | **1.277** | +0.113 | 1.887 |
| wall time | 128 min | 147 min (Python momentum) | 126 min (fused) | | 75 min |

- **4-bit momentum costs about 0.1 nats here, unlike 8-bit.**
  - 4-bit Muon is above 8-bit Muon at all 20 eval points: +0.015 to +0.157, mean +0.10, and +0.11 to +0.14 over the last 300 steps.
  - fp32 and 8-bit Muon stayed within −0.025 to +0.052 of each other.
  - One run each. Run-to-run noise measured so far is 0.1–0.3 at step 1 (the eval points are correlated, so this isn't 20 independent samples). Late-run noise is unmeasured. So the gap is probably real but not pinned down; a second 4-bit run and a second 8-bit run would settle it.
- **4-bit Muon still beats Adam by a wide margin:** 1.28 vs 1.89 held-out at step 1000, and it leads Adam at every eval point.
- Wall time: 126 min, about the same as fp32 Muon (128). The 8-bit curve's 147 min predates its fused kernel.

### 3B (2026-12-12): fits with 4-bit Muon after memory trim round 2

**The model.** Qwen3 has no 3B size, so `--config 3b` is **"3B (Qwen3 architecture, Qwen2.5-3B dimensions)"**: the Qwen3 block that big_ft already trains (q/k RMSNorm, no qkv bias), with Qwen2.5-3B's sizes (hidden 2048, 36 layers, MLP 11008, 16 query heads, 2 KV heads, head dim 128, vocab 151,936, tied embeddings). Random init, as for the 1.7B rows.
- Parameters, counted from the shapes: **3,085,855,744**. That is 36 layers × 77,074,688, plus the 311,164,928-parameter tied embedding, plus the final norm.

**Memory by arithmetic** (not measured; [`memory_arithmetic`](../arena/big_ft.py) and `muon_state_arithmetic`, which a unit test checks against the allocated optimizer state on a tiny model). The same arithmetic for 1.7B matches the measured `static_bytes` to within 0.1 MB (7.098 GB with 8-bit Adam, 5.601 GB with 8-bit Muon).

| piece | 1.7B | 3B |
|---|---|---|
| weights, bf16 | 3.44 GB | 6.17 GB |
| 8-bit Adam state (2 × 1 B/param + 4 B per 64-block) | 3.66 GB | 6.56 GB |
| **static, 8-bit Adam** | 7.10 GB (measured 7.10) | **12.73 GB** |
| 8-bit Muon state: matrices (1 B/param + 4 B per 64-block) | 1.50 GB | 2.95 GB |
| 8-bit Muon state: embedding (stays on 8-bit Adam) | 0.66 GB | 0.66 GB |
| **static, 8-bit Muon** | 5.60 GB (measured 5.60) | **9.78 GB** |
| 4-bit Muon state: matrices (0.5 B/param + 4 B per 128-block) | 0.75 GB | 1.47 GB |
| **static, 4-bit Muon** (embedding still 8-bit Adam, 0.66 GB) | 4.85 GB | **8.31 GB** |
| saved layer inputs at 1k / 8k tokens | 0.12 / 0.94 GB | 0.15 / 1.21 GB |
| one layer's gradients | 0.10 GB | 0.15 GB |

For scale:
- MLX reports a recommended Metal working set of 12.71 GB on this 16 GB M4.
- The largest real footprint in these notes that ran swap-free was 9.91 GB (1.7B, 8-bit Adam, 8k, on a repeat run; the first run at that footprint swapped 1.26 GB).
- So by arithmetic, 8-bit Adam's static state alone is already over the working set. 8-bit Muon's static state is 9.78 GB before any activations, recompute temporaries or runtime.

**Measured** (one attempt; [`big-ft.jsonl`](../results/train/big-ft.jsonl); `--loss cce_dev --attn ours --cache-limit-mb 0 --steps 3 --warmup 1`, fused kernels on). A watchdog polled `sysctl vm.swapusage` every second and killed the run if used swap grew by more than 1 GB or passed 3 GB:

| optimizer | tokens | result | system swap used |
|---|---|---|---|
| 8-bit Muon | 1,024 | **does not fit:** killed 93 s after launch, before any step finished | 1,451 → 2,815 MB (+1.36 GB) |
| 8-bit Muon | 2,048–8,192 | not attempted (1k already swapped) | |
| 8-bit Adam | 1,024 | not attempted (12.73 GB static by arithmetic, more than Muon's, which already swapped) | |

- **With 8-bit Muon and the code of that day, a 3B full fine-tune did not fit in RAM on this 16 GB Mac.** Even 8-bit Muon at the shortest length pushed 1.36 GB to swap before its first step finished. No step finished, so there is no tok/s, MFU, MLX peak or footprint for 3B.
- Some of that swap was other apps being paged out to make room: the Claude, ChatGPT and OneDrive apps were open, and their resident memory dropped after the run. It still wears the internal SSD, so by the rule here it counts as not fitting. The run was not repeated.
- **For the record, the arithmetic was right about the totals:** 9.78 GB static for Muon, against a practical swap-free ceiling of about 10 GB in these runs. Activations at 1k are small (about 0.3 GB by arithmetic). The problem is the static state.
- Ideas, none of them tested:
  - One retry at 1k after a reboot, with other apps quit. This would show whether the ~1 GB of room that the apps take is the whole gap.
  - Less optimizer state: 4-bit Muon momentum (−1.5 GB by arithmetic; tried below, still swaps), or the embedding's Adam state in 4-bit.
  - Streaming state from an external SSD, using Milestone B's machinery.
  - The long-sequence options (`--layer-vjp split`, `--mlp-chunk`, `--save-every`) only trim activation peaks, which are small at 1k, so they were not tried.
- **Milestone A's 3B goal was open at this point.** It was met after memory trim round 2 (below).

**Retry with 4-bit Muon momentum, before memory trim round 2** (2026-12-12; `--opt muon4`, same flags; [`big-ft.jsonl`](../results/train/big-ft.jsonl)).
- Setup:
  - ChatGPT and OneDrive were quit first (Claude stayed open).
  - Static weights + optimizer state by arithmetic: **8.31 GB**, 1.47 GB less than with 8-bit Muon.
  - The watchdog was tightened: it polls `sysctl vm.swapusage` every 0.5 s and kills the run if used swap grows by more than 0.5 GB.

| optimizer | tokens | result | system swap used | step times / MFU / footprint |
|---|---|---|---|---|
| 4-bit Muon | 1,024 | **does not fit:** killed 14 s after launch, before any step finished | 1,316 → 1,918 MB (+602 MB) | none (no step finished) |
| 4-bit Muon | 2,048–8,192 | not attempted (1k already swapped) | | |

- **3B still doesn't fit with 4-bit momentum.** Swap grew 0.6 GB within 14 s of launch, before any step finished (which phase was not recorded). Not repeated, per the internal-SSD rule.
- After the kill, `vm_stat` showed 9.4 GB of free pages, with Claude, WindowServer and the system holding the rest. That is taken after the swap-out, so it's an upper bound on what was free during the run.
- Extrapolating from the measured runs (arithmetic, not measured): runtime and activations added 1.06 GB over static at 0.6B / 2k and 1.69–1.74 GB at 1.7B / 4k (footprint − static, fused 8-bit Muon rows). So 3B at 1k needs roughly 8.31 + 1.1–1.7 ≈ 9.4–10.0 GB, about what is free with the desktop running.
- What is left, none of it tested:
  - The embedding's 0.66 GB of 8-bit Adam state: a factored second moment (Adafactor-style) would save ~0.33 GB by arithmetic, and 4-bit m with factored v ~0.5 GB. The embedding update path (split-embed row updates, in-place chunks) makes this more than a drop-in change.
  - A run after a reboot with nothing else open.
  - Streaming from an external SSD (Milestone B).

**Retry after memory trim round 2** (2026-12-12; `--opt muon4`, the same flags plus the long-sequence options at 4k; all trim changes on by default; [`big-ft.jsonl`](../results/train/big-ft.jsonl)).
- Setup: only Finder and Claude open (TokenTracker quit). The same watchdog (0.5 s polls, kill at +0.5 GB of used swap). Each run used `--mem-trace`, whose phase lines print with wall-clock stamps, so a killed run would have shown its phase.
- Prediction before running (arithmetic plus measured transients, not a measurement): static 7.74 GiB, plus saved inputs, plus the per-layer backward measured at 3B shapes. That gave about 8.29 GiB MLX peak at 1k and 8.68 at 2k. At 4k it gave 9.45 GiB with default options (about 10.4 GB footprint, so not run) and about 8.4–8.6 GiB with `--layer-vjp split --mlp-chunk 1024 --save-every 4`.

| tokens | options | result | step times (s) | median step | tok/s | MFU | MLX peak | footprint | swap |
|---|---|---|---|---|---|---|---|---|---|
| 1,024 | | **fits** | 48.55, 48.55, 48.56 | 48.55 s | 21 | 11.0% | 8.31 GiB | 8.62 GiB (9.26 GB) | 0 |
| 2,048 | | **fits** | 56.61, 56.56, 56.57 | 56.57 s | 36 | 19.3% | 8.69 GiB | 8.95 GiB (9.61 GB) | 0 |
| 4,096 | split vjp, MLP chunk 1024, save every 4 | **fits** (3 runs) | run medians 82.63, 82.62, 82.51 | **82.62 s** | **49.6** | **27.6%** | 8.44 GiB | 8.75–8.77 GiB (9.40–9.42 GB) | 0 |

- **A full-parameter fine-tune of a 3B model now runs on the 16 GB M4 without swapping**, from 1k to 4k tokens per step, with 4-bit Muon momentum and the embedding on 8-bit Adam.
  - Used swap never grew during any of the five runs (the watchdog's maximum equalled its starting value), and `vm_stat` swap-outs stayed at 0 over the timed steps.
  - The 1k and 2k rows are one run each. The 4k row is the median of 3 runs: per-step times 82.51–82.76 s, MLX peak identical in all three.
- **The prediction held:** 8.31 vs 8.29 GiB predicted at 1k, 8.69 vs 8.68 at 2k, 8.44 at 4k inside the 8.4–8.6 predicted.
- **First step** (traced at 1k): build peaks at 6.91 GiB (the fp32 embedding init, 5.75 GiB of weights by then), and the first step's layer loop at 8.14 GiB. The optimizer state is allocated during that step.
- **Throughput:** 49.6 tok/s at 4k (27.6% MFU), against 21 tok/s at 1k. The orthogonalization doesn't depend on tokens: 1.28e14 FLOPs per step by arithmetic, 35 s at the measured bf16 peak. So the longest length is the fastest, as at 1.7B. MFU counts model FLOPs only, without Newton–Schulz or the 4k run's extra recompute (`--save-every 4`, split vjp).
- **Why the earlier attempt swapped** (inferred, not measured):
  - The old code had a transient of about 0.8 GiB at 1.7B / 1k, and its biggest part (the layer update) grows with the layer's matrices (1.5× at 3B).
  - The killed run's 14 s mark falls, by this trace's timings, in the first layers of the first backward (build ends at 3.8 s, the layer loop starts at 6.7 s).
  - The old run didn't record its phase, so this is inferred from timing only.
- Not tried: 8k (predicted footprint about 10 GB even with the long-sequence options), 8-bit Muon at 3B (static 9.78 GB by arithmetic), and a lower-memory embedding state (not needed for these lengths). There's no loss curve at 3B; these are speed and memory runs on random tokens.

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

### Milestone B: code status (correctness only, no speed numbers yet)
The external drive (Samsung T9, exFAT) is currently linked at USB 2.0, so nothing here is a speed result.
- `arena/stream_ft.py`: `StreamStore` (per-layer shard files) + `StreamTrainer` (LayerwiseTrainer's step
  with the decoder layers streamed). Every store path goes through `require_external_disk`; there is no
  CLI bypass. Unit tests use a Python-only override confined to the temp directory and capped at 16 MiB.
- Per layer: `layerNNN.w` (weights, model dtype) and `layerNNN.o` (optimizer state: 8-bit Adam codes +
  fp32 scales, or Muon8bit's 8-bit or 4-bit momentum). Embedding, final norm (and an untied head) stay in
  RAM and are written each step. Forward reads layer i, computes, drops it (layer inputs kept); backward
  rereads layer i + its state, recomputes, updates and writes both back. The last layer's weights are
  kept from the forward, so a step reads 2L − 1 weight shards and L state shards, and writes 2L + 4
  shards (2L + 6 untied) plus a manifest.
- Crash safety: A/B slots per step plus a manifest per slot, so a step either commits or leaves the
  previous step intact. Each file is written to a temp file, synced, then renamed. The old
  uncommitted file is unlinked first, because exFAT does not promise atomic rename-over. Default
  sync is F_FULLFSYNC (also `fsync` and `none`). CRC32 per shard is checked against the manifest.
  F_NOCACHE is set on every read and write descriptor.
- Overlap: one reader thread works ahead along the step's read schedule (default 2 files, i.e. one
  layer's weights + state). One writer thread takes write-backs, with up to 2 layers queued
  (`--max-pending-writes`).
- **Gradient accumulation inside the layer loop** (`--accum K`, `StreamTrainer(accum=K)`): the batch is
  split into K micro-batches. Each layer is read once per step and run on all K; the backward sums the
  K gradients in fp32 (`--accum-dtype`), scales by 1/K, then updates and writes the layer once. A step's
  I/O is the same for any K (tested), the tokens per step are K times larger, and the per-layer
  temporaries stay at one micro-batch's size. The saved layer inputs grow with the tokens, and K > 1
  holds one layer's fp32 gradient sum plus the head's ([V, D]) and the step's embedding rows. `--accum 1`
  is exactly the old step.
- **Direct reads into MLX memory**: once the store object knows a shard's layout (it wrote it, or read
  it once), the main thread allocates one `mx.empty` array per tensor and the reader thread fills those
  buffers through their numpy views with one scatter `preadv`. The reader makes no MLX calls; there is no
  numpy → MLX copy and no extra buffer. The data CRC is computed over the same buffers. Only the first
  read of each shard after a store is opened uses the old copy path (the forward of the first resumed
  step), and `--no-direct-read` forces it. `files_read_direct` counts the direct reads.
- **Store lock**: an open store holds an exclusive `flock` on `<store>/store.lock`, with the holder's pid in
  it. A second trainer, in this or another process, gets `StoreLocked`. Checked on the T9 (exFAT): a second
  process gets EWOULDBLOCK. The kernel drops the lock when the process exits, so a crash leaves no stale
  lock. `lock=False` opens a store read-only for inspection.
- **Muon 4-bit** (`--opt muon4`): the state is a tree of arrays (packed uint8 codes + fp32 scales), so it
  streams like any other optimizer state. It is bitwise equal to the in-RAM trainer (tied and untied).
- **Per step** (stderr line + JSON): step time split into compute, read stall, write stall and host
  copies; worker busy and fsync time; bytes and files read and written; tokens; model FLOPs; **MFU**
  (`arena/mfu.py`: against the measured bf16 peak, 3.65 TFLOP/s; meaningless with `--cpu`); read and
  write MB/s; and **projected TB written per day** at that step time.
- `--config 7b`: Qwen3 architecture with Qwen2.5-7B's dimensions, defined in `stream_ft.py` (see below).
  `--arith` prints the arithmetic tables below for any config, with no store and no GPU.
- `tests/test_stream_ft.py` (CPU, TINY, 36 tests):
  - **Bitwise** equal to the in-RAM LayerwiseTrainer (weights, optimizer state, loss, grad norm) over 3 steps
    for: tied/untied, 8-bit Adam (incl. stochastic rounding), fp32 Adam, Muon 8-bit, Muon 4-bit (tied and
    untied), split vjp + MLP chunking + clipping, prefetch 0/2/5, and direct vs copy reads.
  - Accumulation, **bitwise**: `accum=2` over two copies of a batch equals one in-RAM step on that batch.
    Each micro-batch's gradient is exactly g, and g + g and the ½ scale are exact in fp32, so a missing,
    doubled or mis-paired micro-batch, a wrong scale or a wrong embedding row would show as a bit
    difference. Covered: tied 8-bit Adam with the split embedding update, untied 8-bit Adam, untied fp32
    Adam with split vjp + MLP chunks + clipping, Muon 8-bit, Muon 4-bit.
  - Accumulation, **tolerance**: `accum=K` over K different micro-batches equals one in-RAM step on the whole
    batch (same mean loss over all tokens) up to fp32 rounding, since the sums run in a different order.
    Covered: SGD at K = 2 and 4, including tied without the split embedding, where weights are within 1e-5
    relative, so this compares the gradients. Also fp32 Adam with eps = 1e-4 at K = 2 and 3 (split vjp),
    where weights are within 0.1% of one step (lr). At Adam's default eps = 1e-8, a rounding-size gradient
    difference at g ≈ 0 moves a few weights by ~5% of a step, which is expected Adam behaviour rather
    than a bug.
  - Also covered: the same files and bytes per step for accum 1 and 4; the store lock (same process,
    another process, released on close, read-only refuses writes); a direct-read round trip for every
    dtype (incl. 0-d, empty, bool) and corruption detected on that path; refusal of internal paths; an
    interrupted write (the committed step stays byte-identical and the retry gives the same result);
    leftovers from a killed writer; a torn manifest (falls back one step); a corrupted shard; resume;
    the 7B parameter count; the arithmetic's bytes per step against a real TINY step (read bytes
    exact); and the bench script's link-speed parsing. One tiny test runs on the T9 when it is mounted.
- Full suite on the CPU (Metal-kernel tests skipped, because another job was timing the GPU): 286 passed,
  502 skipped. The earlier 906 passed / 42 skipped included the GPU tests, which were not run this time.
- On the T9 so far: only TINY through the CLI on the CPU (init, 2 steps with `--accum 2 --opt muon4`, then 1
  resumed step: 463,685 bytes written per step). The 0.6B smoke run was skipped because another GPU job
  was running.

### Milestone B: 7B config and arithmetic (NOT measured)
**7B = Qwen3 architecture with Qwen2.5-7B's dimensions**, checked against
`huggingface.co/Qwen/Qwen2.5-7B/raw/main/config.json` on 2026-12-12: hidden 3584, 28 layers,
intermediate 18944, 28 heads (head_dim 128), 4 KV heads, vocab 152064, **untied** embeddings, rope_theta
1e6. Like the 3B, it uses the Qwen3 block (q/k norms, no qkv bias) and random init only.
**7,615,494,656 parameters from the shapes**: 28 × 233,053,440 per layer, plus embedding and lm_head of
544,997,376 each. Qwen2.5-7B is 7.61 B. For comparison, Qwen3-8B's config (36 layers, hidden 4096,
intermediate 12288, 32/8 heads, untied) was also checked; it is not used here.

All of the following is **arithmetic from the shapes** (`python -m arena.stream_ft --arith --config 7b`).
The shard bytes are exact for the store format (headers and alignment included). The embedding and head
always use 8-bit Adam, as in `muon_factory`.

| optimizer | layer weights + state, per layer (GB) | resident: embed + head + norm, weights + state (GB) | read / step (GB) | written / step (GB) |
|---|---|---|---|---|
| 8-bit Adam | 0.466 + 0.495 | 4.50 | 39.5 | 31.4 |
| 8-bit Muon | 0.466 + 0.248 | 4.50 | 32.6 | 24.5 |
| 4-bit Muon | 0.466 + 0.124 | 4.50 | 29.1 | 21.0 |

**RAM resident set while streaming (GB, arithmetic)**. The sum is: resident groups, plus 3 layers (weights +
state) in flight (computing, read-ahead, one queued write-back; the defaults allow up to 4, so use
`--max-pending-writes 1` at 7B), plus activations, plus gradient sums. Activations are the saved layer
inputs (L × tokens × D × 2 B), plus one 2k-token micro-batch's bf16 logits and ~9 [n, F] MLP-vjp
temporaries. Gradient sums apply only for accum > 1: one layer plus the [V, D] head, in fp32 (3.11 GB;
half with `--accum-dtype bfloat16`). Not counted: the MLX cache, compiled kernels, attention
temporaries, Python, the OS.

| optimizer | 2k tokens (accum 1) | 4k (accum 2) | 8k (accum 4) | 16k (accum 8) |
|---|---|---|---|---|
| 8-bit Adam | 9.1 | 12.6 | 13.5 | 15.1 |
| 8-bit Muon | 8.4 | 11.9 | 12.7 | 14.4 |
| 4-bit Muon | 8.0 | 11.5 | 12.3 | 14.0 |
| of which activations | 1.73 | 2.14 | 2.97 | 4.61 |

On paper this is tight on a 16 GB machine beyond 2k tokens. The two biggest levers are streaming the
embedding and head too (−4.5 GB resident, +4.5 GB read per step) and bf16 gradient sums (−1.6 GB).

**Step-time bounds and wear (s; arithmetic)**. I/O time = (read + written) / bandwidth; the link is one
device, so reads and writes share it. Compute = model FLOPs / (3.65 TFLOP/s measured bf16 peak × MFU).
The "overlap" bound is max(I/O, compute at 30% MFU), roughly where the in-RAM 3B ran (27.6% at 4k). The
"serial" bound is their sum. TB/day = bytes written per step × steps per day at the overlap bound, i.e.
the most wear, from running non-stop. The bandwidths are assumptions: 34 MB/s is the T9's measured write
rate at USB 2.0; 1 and 2 GB/s are round numbers for 10 and 20 Gb/s USB, not measurements.

| optimizer, tokens | compute @100% / @30% MFU | 34 MB/s: I/O; overlap–serial; TB/day | 1 GB/s: I/O; overlap–serial; TB/day | 2 GB/s: I/O; overlap–serial; TB/day |
|---|---|---|---|---|
| 8-bit Adam, 2k | 25 / 82 | 2086; 2086–2168; 1.3 | 71; 82–153; 33.2 | 35; 82–117; 33.2 |
| 8-bit Adam, 4k | 50 / 168 | 2086; 2086–2254; 1.3 | 71; 168–239; 16.2 | 35; 168–204; 16.2 |
| 8-bit Adam, 8k | 106 / 355 | 2086; 2086–2440; 1.3 | 71; 355–425; 7.7 | 35; 355–390; 7.7 |
| 8-bit Adam, 16k | 235 / 783 | 2086; 2086–2869; 1.3 | 71; 783–854; 3.5 | 35; 783–818; 3.5 |
| 8-bit Muon, 2k | 25 / 82 | 1678; 1678–1760; 1.3 | 57; 82–139; 25.9 | 29; 82–110; 25.9 |
| 8-bit Muon, 16k | 235 / 783 | 1678; 1678–2461; 1.3 | 57; 783–840; 2.7 | 29; 783–812; 2.7 |
| 4-bit Muon, 2k | 25 / 82 | 1474; 1474–1556; 1.2 | 50; 82–132; 22.2 | 25; 82–107; 22.2 |
| 4-bit Muon, 4k | 50 / 168 | 1474; 1474–1642; 1.2 | 50; 168–218; 10.8 | 25; 168–193; 10.8 |
| 4-bit Muon, 8k | 106 / 355 | 1474; 1474–1829; 1.2 | 50; 355–405; 5.1 | 25; 355–380; 5.1 |
| 4-bit Muon, 16k | 235 / 783 | 1474; 1474–2257; 1.2 | 50; 783–833; 2.3 | 25; 783–808; 2.3 |

What the arithmetic says:
- At USB 2.0 a 7B step is ~25–35 minutes of pure I/O whatever the token count. That is why the speed
  phase waits for the cable.
- At 1–2 GB/s, I/O is hidden behind compute from 2k–4k tokens per step, if compute reaches ~30% MFU. That
  is the point of accumulation: I/O per step is fixed, while compute grows with the tokens.
- Wear is the real constraint. A 2k-token step that is I/O-bound at 1 GB/s writes ~22–33 TB/day of
  continuous running. At 16k tokens it falls to 2–3.5 TB/day.
- Compare these with the T9's rated endurance (TBW) before long runs; the rating was not checked here.
  The projection uses the fastest possible step, so measured steps can only lower it, and the per-step
  stderr line prints the measured value.

### Milestone B: how to run the speed phase (after the cable swap)
1. Connect the T9 with a 10/20 Gb/s USB-C cable to a port that supports it. System Information > USB >
   PSSD T9 should show "Link Speed: 10 Gb/s" or "20 Gb/s".
2. Stop other GPU and heavy-memory jobs.
3. Check the drive: `.venv/bin/python scripts/ssd_bandwidth.py /Volumes/T9/metal-arena 4`, then put the
   result in `results/ssd-t9.txt`.
4. `.venv/bin/python scripts/stream_bench.py --dry-run` checks the link, the external disk and the free
   space, and prints every command. Nothing is run.
5. `.venv/bin/python scripts/stream_bench.py` (default 4-bit Muon; `--opt adam8|muon8`; `--configs`,
   `--tokens`, `--extra "--max-pending-writes 1"`):
   - It runs 0.6B → 1.7B → 3B → 7B at 2k/4k/8k/16k tokens per step (seq 2048, accum 1/2/4/8). Each cell
     is 3 full runs (fresh process, 1 warm-up + 2 timed steps) and reports the median.
   - A swap watchdog kills a run if swap-outs grow by more than 0.5 GB, records it, and skips that
     config's larger token counts.
   - It refuses to run if the T9's Link Speed is below 5 Gb/s.
   - It writes every run and a median-of-3 line per cell to `results/train/stream-ft.jsonl`.
   - Stores go to `/Volumes/T9/metal-arena/stream-bench/<config>-<opt>` and are deleted after each
     config unless you pass `--keep-stores`. The 7B store is 42 GB (4-bit Muon) to 63 GB (8-bit Adam)
     with both slots.
6. Then report MFU and step time split into compute and stalls, MB/s against the measured drive
   bandwidth, swap, and TB/day; compare the measured TB/day with the arithmetic above.

Not done yet:
- Speed measurements (they need the cable).
- Streaming the embedding/head and their state (−4.5 GB RAM at 7B).
- Learning shard layouts at store open, so the first resumed step also reads directly.
- save_every > 1 (fewer saved inputs at long contexts).
- A 7B loss run (small fine-tune versus the 0.6B/1.7B baselines).
- GPU-side bitwise checks of the streamed step. The tests are CPU-only, so the direct-read path and the
  fused Muon/Adam kernels together are untested on the GPU.

## Side tracks (cheap)
- 7B QLoRA context-length push using our memory work (MLX-LM supports this already, so compare against it).
- 7B 4-bit decode vs bandwidth roofline.

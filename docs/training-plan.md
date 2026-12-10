# Plan: make training on a Mac good

**Direction.** This project is about **training** on Apple Silicon. Inference on a Mac is already well served (MLX, llama.cpp), and the arena shows it running close to the hardware limit: the best framework per kernel reaches a median of 91% of roofline. Training is where the measured gaps are:

- RMSNorm backward in PyTorch eager reaches 8%; softmax backward in MLX reaches 38%.
- No framework exceeds 66% on cross-entropy.
- The naive LM-head loss needs 2.3–3.0 GiB at 8k tokens, where our fused version needs 0.37 GiB.

Very few people train on a Mac. We start with one 16 GB M4 and later move to several Macs.

The arena keeps measuring inference kernels, but we no longer build new ones.

## The target

**Full fine-tune of a ~0.5B-parameter model (e.g. Qwen3-0.6B) in MLX on a 16 GB M4.** At this size, memory is tight enough to matter. Against plain MLX, on the same data and hyperparameters, we report three numbers:

1. **tokens/sec**
2. **peak memory**
3. **the longest sequence (or biggest batch) that fits** without swapping

A loss curve shows the result is still correct.

## The rule: every change gets a row

Every change is measured before and after on the same numbers, in the same harness:
- [`arena/train_step.py`](../arena/train_step.py): mlx-lm's own training step, compiled as mlx-lm compiles it.
- [`arena/train_step_torch.py`](../arena/train_step_torch.py): PyTorch MPS + Hugging Face.

Both use a model with Qwen3-0.6B's shapes and random weights; time and memory don't depend on the values. Full tables, as medians over runs: [`results/train/summary.md`](../results/train/summary.md), generated from the JSON by [`scripts/train_report.py`](../scripts/train_report.py).

Changes are worked on in order of their **measured** share of the step. A kernel that becomes 2× faster but takes 3% of the step is not worth much. Once a kernel's share is small, we stop working on it.

## Measured baseline (Apple M4, 16 GB, mlx 0.32.5, mlx-lm 0.32.2, batch 1, bf16)

Medians of 3 runs unless marked.

**Longest sequence that fits, and speed there:**

| setup | full fine-tune | LoRA (rank 8, last 16 layers) |
|---|---|---|
| mlx-lm, stock (compiled) | 2,048 tokens: 650 tok/s, 8.28 GiB; **4,096: out of memory** | 4,096: 803 tok/s, 8.87 GiB; **8,192: out of memory** |
| + gradient checkpointing (`--grad-checkpoint`, exists) | 4,096: 437 tok/s, 6.54 GiB | 8,192 runs (503 tok/s, 6.77 GiB) but swapped in some runs |
| + checkpointing + chunked loss (open mlx-lm PR #1983) | 4,096: 422 tok/s, 7.33 GiB | 8,192: 478 tok/s, 5.32 GiB; 16,384 runs (321 tok/s, 6.43 GiB) but swapped in some runs |
| PyTorch MPS + HF Transformers | 1,024: 392 tok/s, 9.54 GiB; **2,048: out of memory** | 1,024: 643 tok/s, 6.05 GiB; 2,048: 38.6 GiB swapped, 58 tok/s (1 run) |

- **mlx-lm is 1.7–1.8× faster than PyTorch MPS** at the same lengths (e.g. LoRA at 512 tokens: 1,216 vs 702 tok/s), and fits longer sequences.
- **Speed falls with sequence length.** LoRA with checkpointing drops from 943 tok/s at 1,024 tokens to 503 at 8,192.

**Where a step's time goes** (one run; full fine-tune at 2,048 tokens; [`arena/train_breakdown.py`](../arena/train_breakdown.py); isolated parts sum to 3,133 ms vs 3,134 ms for the whole step):

| part | time | share |
|---|---|---|
| attention, 28 layers (fwd+bwd) | 1,527 ms | 49% |
| MLP, 28 layers | 965 ms | 31% |
| LM head + loss | 584 ms | 19% |
| optimizer (Adam) | 87 ms | 3% |

At 4,096 tokens (LoRA), attention alone is 4,019 ms against 1,242 ms for the MLP.

**How close each part already is to the hardware.** This is arithmetic on the measured times: FLOPs of each part's matmuls over the M4's measured bf16 matmul peak of 3.72 TFLOP/s. Full fine-tune, 2,048 tokens.

| part | FLOPs (fwd + bwd) | time at peak | measured | % of peak |
|---|---|---|---|---|
| MLP, 28 layers | 3.25 T | 873 ms | 1,007 ms | **87%** |
| LM head + loss | 1.91 T | 514 ms | 616 ms | **83%** |
| attention, 28 layers: projections + core | 2.16 T + 1.68 T | 582 + 453 ms | 1,566 ms | **55%** |

Inside attention, the core kernel alone takes 31.6 ms × 28 = 885 ms for work that would take 453 ms at peak. **The attention core is the only part of the step far from the hardware limit.** That's why it's the first kernel we work on, and why other fused kernels (MLP, RMSNorm, AdamW) are not worth it here.

**Inside attention** ([`arena/attn_probe.py`](../arena/attn_probe.py), 16 query / 8 KV heads, d=128, causal, 3 runs):
- MLX's `mx.fast.scaled_dot_product_attention` never stores the attention matrix (memory is flat) and skips the masked half.
- Its forward runs at 2.8–3.2 TFLOP/s (2k–8k tokens; the bf16 matmul peak is 3.72).
- Its backward runs at only 1.7–2.2 TFLOP/s, and takes ~80% of attention time.
- MLX's backward (mlx #4563) is not one fused kernel: it writes score blocks to memory and runs separate kernels over them.

**What did not help:**
- **Our fused linear + cross-entropy**, at these shapes. With a 152k vocabulary and a 1,024-wide model, each `[V, D]` buffer (297 MiB) is as large as the logits of ~1,000 tokens.
  - Our op adds `[V, D]`-sized buffers.
  - It runs the step uncompiled; compiling saves 10–26% here.
  - Inside `value_and_grad`, MLX keeps every chunk's logits alive through the graph.
  - Result: more memory and less speed than stock. The pure-MLX chunked loss from mlx-lm PR #1983 is the better route for memory, so we benchmark it rather than compete with it.
- **The chunked loss alone, without checkpointing**, barely helps: the layers' activations, not the logits, are what run out first.

## Impact table

One row per change, against stock mlx-lm on the same machine.

| change | kernel alone | training step (same-session A/B) | peak memory | longest sequence that fits |
|---|---|---|---|---|
| *(baseline: mlx-lm 0.32.2, stock)* | MLX attention backward at 1.7–2.2 TFLOP/s | full 2k: 650 tok/s; LoRA 4k: 803 tok/s | full 2k: 8.28 GiB | full 2,048 / LoRA 4,096 (8,192 / 16,384 with checkpointing + chunked loss) |
| 1a. our attention backward (first version) | 1.54× / 1.28× / 1.12× / 1.03× MLX at 1k / 2k / 4k / 8k | +5–7% at 1–2k, +3% at 4k, +1% at 8k | up to −0.48 GiB | unchanged |
| 1b. + our forward, single-pass atomic backward (**current default**) | 1.66× / 1.39× / 1.19× / 1.13× | **+7.5–9.4% at 1–2k, +4.7% at 4k, +1.9% at 8k** | 0 to −0.32 GiB | unchanged |
| 3. our cut cross-entropy (`--loss cce`) + grad checkpointing | head + loss memory 0.08 vs 2.32 GiB at 8k; 2.0–2.5× slower alone (untuned) | −6% to −25% (smaller at long lengths) | full 8k: 8.98 → 5.17 GiB; LoRA 16k: 11.89 → 4.49 GiB | **full 4,096 → 8,192; LoRA 8,192 → 16,384** |
| 4. our attention + our CCE + grad checkpointing | – | about +1–8% vs CCE alone | −0.2 to −0.4 GiB vs CCE alone | **full fine-tune 4,096 → 16,384** (6.02 GiB, no swap, short run); LoRA 16,384 at 4.09 GiB |
| 5. MLX buffer cache off (`--cache-limit-mb 0`) | – | −1% to −3% | real (OS) footprint −1.4 to −2.4 GiB; MLX's own peak unchanged | full 16,384 reliable: swapped 0 / 0 / 17 MiB vs 0 / 1,000 / 362 |

### 1. Our attention backward ([`arena/attention.py`](../arena/attention.py))

**What it is.** The forward pass stays MLX's own `mx.fast.scaled_dot_product_attention`. The backward is two Metal kernels in the FlashAttention-2 style:
- one computes dQ, and also derives the softmax statistics (logsumexp and rowsum(dO·O)) on the fly, the way a FlashAttention forward folds them into O;
- the other computes dK and dV.

Both use 8×8 simdgroup matrix multiplies, bf16 inputs and fp32 accumulators. Our bf16 gradients are at least as close to an fp32 reference as MLX's own backward (`tests/test_attention.py`).

**Kernel alone** (16 query / 8 KV heads, d=128, causal, fwd+bwd, median of 3; [`attn-ours-v2-run*.jsonl`](../results/train/)):

| T | MLX | ours | speed-up |
|---|---|---|---|
| 1,024 | 10.4 ms | 6.8 ms | 1.54× |
| 2,048 | 31.6 ms | 24.7 ms | 1.28× |
| 4,096 | 107.2 ms | 95.3 ms | 1.12× |
| 8,192 | 392.3 ms | 381.0 ms | 1.03× (one run of three was slower than MLX) |

The first version kept Q/dO and K/V rows in registers and was *slower* than MLX past 1,024 tokens (141.7 vs 107.6 ms at 4,096). A knob sweep showed those registers spilling. Re-reading the rows from memory instead cut 4,096 to 95 ms ([`attn-ours-knobs.jsonl`](../results/train/attn-ours-knobs.jsonl)).

**Whole training step, interleaved A/B** (the cleanest comparison). MLX and our attention alternate back to back in one session, 3 rounds ([`ab-attn-interleaved.jsonl`](../results/train/ab-attn-interleaved.jsonl)). "Speed (median)" is the ratio of the two medians.

| setup | MLX attention | our attention | speed, each round | speed (median) | peak memory |
|---|---|---|---|---|---|
| full 1,024 | 668 tok/s · 6.21 GiB | 714 tok/s · 5.78 GiB | +6.9%, +6.4%, +7.9% | **+6.9%** | -0.43 GiB |
| full 2,048 | 622 tok/s · 8.28 GiB | 653 tok/s · 7.90 GiB | +5.2%, +5.9%, +4.9% | **+5.0%** | -0.38 GiB |
| lora 1,024 | 1,084 tok/s · 3.85 GiB | 1,164 tok/s · 3.37 GiB | +6.3%, +7.7%, +6.8% | **+7.4%** | -0.48 GiB |
| lora 4,096 | 804 tok/s · 8.87 GiB | 830 tok/s · 8.60 GiB | +3.4%, +2.9%, +3.3% | **+3.3%** | -0.28 GiB |
| full 2,048 + grad ckpt | 524 tok/s · 5.92 GiB | 549 tok/s · 5.76 GiB | +5.1%, +4.1%, +4.9% | **+4.9%** | -0.16 GiB |
| lora 8,192 + grad ckpt + chunked loss | 479 tok/s · 5.32 GiB | 484 tok/s · 5.32 GiB | +1.0%, +1.0%, +1.0% | **+1.0%** | +0.00 GiB |

Every round gives the same sign and nearly the same size.

**Whole training step, full sweep** (`--attn ours`, medians of 3; the MLX column is the baseline above, run in an earlier session, so these deltas carry some session-to-session drift):

| setup | mode | T | MLX attention: tok/s, GiB (n) | our attention: tok/s, GiB (n) | speed | memory |
|---|---|---|---|---|---|---|
| stock step | full | 512 | 717, 5.30 (3) | 745, 5.26 (3) | +3.8% | -0.05 GiB |
| stock step | full | 1024 | 702, 6.21 (3) | 746, 5.78 (3) | +6.3% | -0.43 GiB |
| stock step | full | 2048 | 650, 8.28 (3) | 658, 7.90 (3) | +1.2% | -0.38 GiB |
| stock step | lora | 512 | 1,216, 2.50 (3) | 1,264, 2.34 (3) | +4.0% | -0.16 GiB |
| stock step | lora | 1024 | 1,111, 3.85 (3) | 1,183, 3.37 (3) | +6.5% | -0.48 GiB |
| stock step | lora | 2048 | 995, 5.50 (3) | 1,029, 5.13 (3) | +3.4% | -0.38 GiB |
| stock step | lora | 4096 | 803, 8.87 (3) | 830, 8.60 ⚠swap (3) | +3.4% | -0.28 GiB |
| grad checkpoint | full | 1024 | 575, 5.54 (3) | 622, 5.40 (3) | +8.1% | -0.15 GiB |
| grad checkpoint | full | 2048 | 524, 5.92 (3) | 556, 5.76 (3) | +6.0% | -0.16 GiB |
| grad checkpoint | full | 4096 | 437, 6.54 (3) | 451, 6.38 (3) | +3.3% | -0.17 GiB |
| grad checkpoint | full | 8192 | 325, 8.98 ⚠swap (3) | 330, 8.98 ⚠swap (3) | +1.4% | +0.00 GiB |
| grad checkpoint | lora | 1024 | 943, 2.64 (3) | 969, 2.36 (3) | +2.7% | -0.28 GiB |
| grad checkpoint | lora | 2048 | 837, 3.10 (3) | 873, 2.96 (3) | +4.3% | -0.14 GiB |
| grad checkpoint | lora | 4096 | 681, 4.26 (3) | 698, 4.26 (3) | +2.4% | +0.00 GiB |
| grad checkpoint | lora | 8192 | 503, 6.77 ⚠swap (3) | 508, 6.80 (3) | +0.9% | +0.03 GiB |
| grad checkpoint | lora | 16384 | 329, 11.89 ⚠swap (2) | 328, 11.89 ⚠swap (3) | -0.1% | +0.00 GiB |
| grad checkpoint + chunked loss | full | 1024 | 551, 5.54 ⚠swap (3) | 583, 5.44 (3) | +5.8% | -0.10 GiB |
| grad checkpoint + chunked loss | full | 2048 | 507, 6.23 (2) | 534, 6.07 (3) | +5.3% | -0.16 GiB |
| grad checkpoint + chunked loss | full | 4096 | 422, 7.33 (2) | 436, 7.48 (3) | +3.4% | +0.14 GiB |
| grad checkpoint + chunked loss | full | 8192 | 316, 10.04 ⚠swap (2) | 320, 10.04 ⚠swap (3) | +1.1% | +0.00 GiB |
| grad checkpoint + chunked loss | lora | 1024 | 852, 2.44 (3) | 899, 2.21 (3) | +5.5% | -0.24 GiB |
| grad checkpoint + chunked loss | lora | 2048 | 777, 2.60 (3) | 808, 2.60 (3) | +4.0% | +0.00 GiB |
| grad checkpoint + chunked loss | lora | 4096 | 635, 3.60 (3) | 652, 3.60 (3) | +2.7% | +0.00 GiB |
| grad checkpoint + chunked loss | lora | 8192 | 478, 5.32 (3) | 484, 5.32 (3) | +1.2% | +0.00 GiB |
| grad checkpoint + chunked loss | lora | 16384 | 321, 6.43 ⚠swap (3) | 319, 6.43 ⚠swap (3) | -0.6% | +0.00 GiB |

**Does the kernel's gain survive inside the step?** Yes, mostly. Per-part breakdown, MLX vs our attention, median of 3 ([`breakdown-attn-run*.jsonl`](../results/train/)):

| setup | part | MLX attention | ours | saved |
|---|---|---|---|---|
| full T=2048 | attn_x28 | 1,566 ms | 1,394 ms | +172 ms |
| full T=2048 | mlp_x28 | 1,007 ms | 1,006 ms | +1 ms |
| full T=2048 | body | 2,582 ms | 2,422 ms | +160 ms |
| full T=2048 | head_loss | 616 ms | 617 ms | -1 ms |
| full T=2048 | optimizer | 85 ms | 85 ms | +0 ms |
| full T=2048 | body peak extra | 3.84 GiB | 3.45 GiB | +0.39 GiB |
| lora T=4096 | attn_x28 | 4,034 ms | 3,770 ms | +263 ms |
| lora T=4096 | mlp_x28 | 1,272 ms | 1,282 ms | -10 ms |
| lora T=4096 | body | 4,178 ms | 4,066 ms | +112 ms |
| lora T=4096 | head_loss | 1,233 ms | 1,240 ms | -8 ms |
| lora T=4096 | optimizer | 2 ms | 2 ms | +0 ms |
| lora T=4096 | body peak extra | 5.81 GiB | 5.30 GiB | +0.51 GiB |

`attn_x28` and `mlp_x28` time all 28 layers alone; `body` is the real forward+backward through all layers (with LoRA, only the last 16 layers run a backward, so `attn_x28` overstates LoRA's attention).
- Full fine-tune at 2,048 tokens: the body saves 160 of the 172 ms attention saves on its own, about 5% of the step.
- So the +1.2% in the cross-session sweep for the stock full fine-tune at 2,048 was session drift: the interleaved A/B gives +5.0%.

**What it means:**
- **Speed** (interleaved A/B): +5–7% at 1–2k tokens, +3% at 4k, +1% at 8k. The gain fades with length because the kernel's own lead over MLX shrinks from 1.54× at 1k to 1.03× at 8k.
- **Memory.** Peak drops by up to 0.48 GiB at short lengths without checkpointing, and barely moves with it. It fits no new sequence length.
- **The LoRA setup gains less** because it trains only the last 16 layers: the first 12 never run an attention backward.

**Layout cost.** In mlx-lm, q, k, v and the output gradient reach attention transposed (`[B,T,H,d]` viewed as `[B,H,T,d]`). With that layout (`attn_probe.py --layout model`, median of 3, fwd+bwd):

| T | MLX | ours | speed-up |
|---|---|---|---|
| 1,024 | 11.0 ms | 7.5 ms | 1.47× |
| 2,048 | 33.5 ms | 27.1 ms | 1.23× |
| 4,096 | 113.6 ms | 103.5 ms | 1.10× |
| 8,192 | 414.9 ms | 404.5 ms | 1.03× |

Both get slower than with contiguous inputs; ours by 8–9 ms at 4,096 (95.3 → 103.5). `mx.fast.metal_kernel` copies non-contiguous inputs by default.

**Reading strided inputs directly** (`arena/attention_dev.py`, `strided=True`). MLX passes the real strides into the kernel when `ensure_row_contiguous=False`. Model layout, median of 3 ([`attn-strided-*-run*.jsonl`](../results/train/)):

| T | MLX | best, copy | best, strided | first default, copy | first default, strided |
|---|---|---|---|---|---|
| 1,024 | 11.1 ms | 6.8 ms | 6.3 ms | 7.6 ms | 7.5 ms |
| 2,048 | 33.5 ms | 24.6 ms | 23.8 ms | 27.3 ms | 27.6 ms |
| 4,096 | 114.0 ms | 94.3 ms | 92.2 ms | 103.8 ms | 106.9 ms |
| 8,192 | 416.4 ms | 364.0 ms | 366.3 ms | 407.2 ms | 418.4 ms |

- **Small gain:** 2–7% of attention time at 1–4k for the current default, which is under 1% of a training step.
- **Slower** with MLX's own forward (which still copies), and level at 8k.
- **Not merged:** the gain doesn't pay for a second kernel set with gather fallbacks. The code stays in `arena/attention_dev.py`.

**Variant sweep** (fwd+bwd, single run each, [`attn-variants-sweep.jsonl`](../results/train/attn-variants-sweep.jsonl)). In this sweep MLX took 107.0 ms at 4,096 tokens and 404.8 ms at 8,192; our default 98.0 and 393.2.
- **Fastest:** our own forward that writes the logsumexp (`fwd="own"`), plus a single backward kernel that adds dQ with fp32 atomics (`dq_mode="atomic"`), with K staged once in threadgroup memory (`dkv_kvtg=1`). It does 5 matmul-sized products instead of 7 and took **93.1 ms and 368.9 ms**, 1.15× and 1.10× MLX. With 8 simdgroups (`dkv_nsg=8`): 92.9 and 365.5 ms.
- **Atomics alone**, without our forward: level with the default (107.1 / 430.1 ms). The extra statistics pass eats what the atomics save.
- **Transposed staging** (`dq_tr`, `dkv_tr`): slower at every setting (up to 570 ms).
- **Trade-off:** dQ from atomic adds is not bitwise reproducible from run to run (it stays within one bf16 ulp of the reference).

**Best variant confirmed, 3 runs, same session** (fwd+bwd; [`attn-v3-*-run*.jsonl`](../results/train/)). All three ran a little slower in this session than in the earlier ones, so compare within a row:

| T | MLX | our default | best (`fwd=own,dq_mode=atomic,dkv_kvtg=1`) | best vs MLX |
|---|---|---|---|---|
| 1,024 | 10.6 ms | 6.9 ms | 6.4 ms | **1.66×** |
| 2,048 | 32.3 ms | 26.1 ms | 23.3 ms | **1.39×** |
| 4,096 | 110.3 ms | 102.0 ms | 92.6 ms | **1.19×** |
| 8,192 | 408.6 ms | 401.4 ms | 362.3 ms | **1.13×** |

**Fairness check: MLX's own tuning knob.** MLX's attention backward has a block size, `MLX_SDPA_VJP_BLOCK` (default 1,024). Sweeping it, fwd+bwd, single run each ([`mlx-sdpa-vjp-block.jsonl`](../results/train/mlx-sdpa-vjp-block.jsonl)):

| T | block 256 | 512 | 1,024 (default) | 2,048 | 4,096 | ours (default) | ours vs MLX's best block |
|---|---|---|---|---|---|---|---|
| 1,024 | **9.0** | 9.4 | 11.0 | 10.9 | 11.1 | 6.4 | 1.41× |
| 2,048 | 31.5 | **31.0** | 33.6 | 40.1 | 40.2 | 23.3 | 1.33× |
| 4,096 | 118.4 | **111.7** | 114.2 | 127.0 | 155.7 | 92.6 | 1.21× |
| 8,192 | 456.1 | 426.6 | **412.6** | 433.0 | 491.4 | 362.3 | 1.14× |

(ms; "ours" is the 3-run median from the confirmation above, from a different session.) Tuned MLX closes some of the gap at 1–2k, but ours still wins at every length. mlx-lm uses the default.

**Training step, 3-way interleaved A/B** (MLX, our first default, best variant; back to back in one session, 3 rounds; [`ab3-attn-interleaved.jsonl`](../results/train/ab3-attn-interleaved.jsonl)):

| setup | MLX attention | our default | best variant | best, each round |
|---|---|---|---|---|
| full 1,024 | 675 tok/s · 6.21 GiB | 726 (+7.5%) · 5.78 | 738 (**+9.4%**) · 5.89 | +6.1%, +10.2%, +8.2% |
| full 2,048 | 621 tok/s · 8.28 GiB | 656 (+5.7%) · 7.90 | 667 (**+7.5%**) · 8.12 | +7.5%, +7.6%, +7.9% |
| lora 4,096 | 804 tok/s · 8.87 GiB | 830 (+3.2%) · 8.60 | 842 (**+4.7%**) · 8.60 | +5.2%, +4.7%, +3.6% |
| full 4,096 + grad ckpt | 437 tok/s · 6.54 GiB | 451 (+3.1%) · 6.38 | 458 (**+4.7%**) · 6.38 | +4.0%, +5.0%, +4.7% |
| lora 8,192 + grad ckpt + chunked loss | 479 tok/s · 5.32 GiB | 484 (+1.0%) · 5.32 | 489 (**+1.9%**) · 5.32 | +1.8%, +2.1%, +1.9% |

The best variant wins in every configuration and every round, so it's now the default for bf16 and fp16. The old path stays one `set_config` call away for bitwise-reproducible dQ.

### 2. Memory: chunking the LM head + loss (in progress)

In a full fine-tune, mlx-lm PR #1983's chunked loss *raises* peak memory: 7.33 vs 6.54 GiB at 4,096 tokens with grad checkpointing, 10.04 vs 8.98 at 8,192. For LoRA it lowers it: 6.43 vs 11.89 GiB at 16,384.

To find out why, [`arena/head_mem.py`](../arena/head_mem.py) measures the head + loss alone, forward + backward, extra memory above inputs and weights. V = 151,936, D = 1,024, chunks of 512 ([`head-mem-run1.jsonl`](../results/train/head-mem-run1.jsonl), [`head-mem-seq-run1.jsonl`](../results/train/head-mem-seq-run1.jsonl)):

| T | head | naive (stock) | chunked (PR #1983 pattern) | sequential (mx.depends) |
|---|---|---|---|---|
| 2,048 | frozen | 0.58 GiB | 1.16 GiB | 2.31 GiB |
| 2,048 | trained | 1.16 GiB | 2.02 GiB | 3.33 GiB |
| 4,096 | frozen | 1.16 GiB | 2.25 GiB | 3.61 GiB |
| 4,096 | trained | 1.16 GiB | 3.56 GiB | 5.20 GiB |
| 8,192 | frozen | 2.32 GiB | 3.90 GiB | 5.92 GiB |
| 8,192 | trained | 2.32 GiB | 6.92 GiB | 9.24 GiB |

- **Stock is already lean.** MLX's fused cross-entropy keeps only the bf16 logits: 2.32 GiB at 8k, whether or not the head is trained.
- **Chunking makes it worse in isolation,** and much worse with a trained head (6.92 GiB at 8k). The growth matches the 16 per-chunk `[V, D]` weight gradients (297 MiB each) all being alive at once. MLX evaluates the lazy graph breadth-first (`MLX_BFS_MAX_WIDTH`, default 20) and batches many ops into one command buffer, so the chunks are not run one after another.
- **Forcing order with `mx.depends` did not help** ([`arena/seq_loss.py`](../arena/seq_loss.py), correct but 9.24 GiB at 8k). Every chunk's fp32 logits and softmax still coexist.

**Under MLX's scheduler settings** (T = 8,192, extra peak GiB, single run, [`head-mem-sched.jsonl`](../results/train/head-mem-sched.jsonl); "default" is from the table above):

| variant, head | default | `MLX_BFS_MAX_WIDTH=1` | `MLX_MAX_OPS_PER_BUFFER=8` | `MLX_MAX_MB_PER_BUFFER=256` |
|---|---|---|---|---|
| naive, frozen | 2.32 | 2.32 | 2.32 | 4.64 |
| naive, trained | 2.32 | 2.32 | 2.32 | 2.32 |
| chunked, frozen | 3.90 | 1.08 | 3.66 | 4.38 |
| chunked, trained | 6.92 | 4.84 | 6.92 | 7.78 |
| sequential, frozen | 5.92 | 4.93 | 5.92 | 7.37 |
| sequential, trained | 9.24 | 5.35 | 8.98 | 11.45 |

- **Graph width is what matters.** With `MLX_BFS_MAX_WIDTH=1` the chunked loss with a frozen head (LoRA) needs **1.08 GiB, under half of stock's 2.32**. Smaller command buffers don't help.
- **A trained head still doesn't benefit** (4.84 GiB): autodiff collects the 16 per-chunk head gradients before summing them. Fixing that needs a single in-place accumulator, which MLX's lazy graph doesn't express.
**In the real training step** ([`bfs-width.jsonl`](../results/train/bfs-width.jsonl), peak memory measured inside MLX):

| setup | `MLX_BFS_MAX_WIDTH=20` (default) | `MLX_BFS_MAX_WIDTH=1` | runs |
|---|---|---|---|
| LoRA 16,384 tokens, checkpointing + chunked loss | 320–321 tok/s · 6.43 GiB | 320–321 tok/s · **4.46 GiB** | 3 each, identical |
| full 8,192, checkpointing + chunked loss | 316 tok/s · 10.04 GiB | 317 tok/s · 9.58 GiB | 1 |
| full 8,192, checkpointing, stock loss | 325 tok/s · 8.98 GiB | 326 tok/s · 9.00 GiB | 1 |
| LoRA 4,096, stock | 803 tok/s · 8.87 GiB | 803 tok/s · 8.88 GiB | 1 |
| LoRA **32,768**, checkpointing + chunked loss | timed out earlier (> 600 s per sweep config) | 192 tok/s · 7.12 GiB, but **5.3 GB swapped** | 1 (2 steps) |

- **For LoRA with mlx-lm's chunked loss, one environment variable cuts peak memory by 1.97 GiB (−31%) at no speed cost.** It's worth reporting on mlx-lm PR #1983.
- It doesn't help a full fine-tune: the trained head's per-chunk gradients are the problem there. That's what our cut-cross-entropy kernel targets ([`arena/cce.py`](../arena/cce.py), being measured).
- LoRA at 32k now runs, but swaps heavily even though MLX's active peak is only 7.12 GiB. MLX's buffer cache, which keeps freed memory for reuse, is the next suspect (`mx.set_cache_limit`).
- These runs swapped 0.3–1.5 GiB whatever the setting. By this point in the night the machine held 2.7 GB of accumulated swap, so the swap figures here are environmental; the peak-memory column is the comparison.

### 3. Cut cross-entropy for MLX ([`arena/cce.py`](../arena/cce.py))

Metal kernels in the style of Apple's "Cut Your Losses in Large-Vocabulary Language Models" (Wijmans et al., 2024; their implementation is Triton for PyTorch). The [T, V] logits never exist:
- the forward computes each row's logsumexp tile by tile;
- the backward recomputes each logits tile and accumulates dh and the head gradient tile by tile, deterministically.

It works under `mx.compile`. Its bf16 gradients are at least as close to fp32 as MLX's own (`tests/test_cce.py`, 41 tests). In a real step, the loss matches stock (12.5568 vs 12.5576 on the first step; CCE keeps logits in fp32).

**Head + loss alone** (single run, untuned defaults, [`head-mem-cce-run1.jsonl`](../results/train/head-mem-cce-run1.jsonl)):

| T | head | stock: extra memory · time | CCE: extra memory · time |
|---|---|---|---|
| 2,048 | frozen | 0.58 GiB · 440 ms | **0.000 GiB** · 828 ms |
| 2,048 | trained | 0.58 GiB · 595 ms | **0.031 GiB** · 1,480 ms |
| 4,096 | frozen | 1.16 GiB · 822 ms | **0.055 GiB** · 1,635 ms |
| 4,096 | trained | 1.16 GiB · 1,187 ms | **0.047 GiB** · 2,897 ms |
| 8,192 | frozen | 2.32 GiB · 1,690 ms | **0.000 GiB** · 3,331 ms |
| 8,192 | trained | 2.32 GiB · 2,478 ms | **0.079 GiB** · 6,248 ms |

- **Memory:** essentially nothing beyond the gradients, against 2.32 GiB at 8k.
- **Speed:** 2.0–2.5× slower so far. CCE does 5 matmul-sized products where stock does 3, and the untuned kernels run at roughly 55–62% of peak against stock's 83% (arithmetic on these times).
- **Gradient filtering** (skipping vocabulary tiles whose probabilities are tiny) is implemented but can't help here: our benchmark model has random weights, so its softmax is nearly flat. On a trained model it should skip most tiles.

**Whole training step** (single run each, untuned defaults, MLX attention; [`cce-run1.json`](../results/train/cce-run1.json), [`cce-gradckpt-run1.json`](../results/train/cce-gradckpt-run1.json)). Stock columns are the 3-run medians above.

| setup | stock loss | our CCE | memory | speed |
|---|---|---|---|---|
| full 2,048 | 650 tok/s · 8.28 GiB | 486 tok/s · 7.31 GiB | −0.97 GiB | −25% |
| full 4,096 | out of memory | 424 tok/s · 10.25 GiB, swaps | runs | – |
| LoRA 4,096 | 803 tok/s · 8.87 GiB | 688 tok/s · 6.95 GiB | −1.92 GiB | −14% |
| LoRA 8,192 | out of memory | 529 tok/s · 11.36 GiB, swaps | runs | – |
| full 4,096 + grad ckpt | 437 tok/s · 6.54 GiB | 368 tok/s · 5.23 GiB | −1.31 GiB | −16% |
| **full 8,192 + grad ckpt** | 325 tok/s · 8.98 GiB, **swaps** | 284 tok/s · **5.17 GiB, fits** | −3.81 GiB | −13% |
| full 16,384 + grad ckpt | – | 196 tok/s · 6.33 GiB, swapped 361 MiB | – | – |
| LoRA 8,192 + grad ckpt | 503 tok/s · 6.77 GiB | 457 tok/s · 3.19 GiB | −3.58 GiB | −9% |
| **LoRA 16,384 + grad ckpt** | 329 tok/s · 11.89 GiB, **swaps** | 310 tok/s · **4.49 GiB, fits** | −7.40 GiB | −6% |
| LoRA 32,768 + grad ckpt | – | over the sweep's 600 s limit; retried separately | – | – |

- **Longest sequence that fits, with checkpointing:** full fine-tune 4,096 → **8,192**, LoRA 8,192 → **16,384**.
- With CCE, peak memory barely grows with length: full fine-tune 5.36 / 5.23 / 5.17 GiB at 2k / 4k / 8k. The logits were the part that grew.
- **Cost:** 6–25% speed, smaller at long lengths. The head kernels are untuned.

**Both kernels together: our attention + our CCE + grad checkpointing** (single runs; [`stack-run1.json`](../results/train/stack-run1.json), [`long-seq.jsonl`](../results/train/long-seq.jsonl)):

| setup | CCE + MLX attention | CCE + our attention |
|---|---|---|
| full 2,048 | 422 tok/s · 5.36 GiB | 454 tok/s · 5.19 GiB |
| full 4,096 | 368 tok/s · 5.23 GiB | 382 tok/s · 5.23 GiB, swapped 326 MiB (environmental, see below) |
| **full 16,384** | 196 tok/s · 6.33 GiB, swapped 361 MiB | **199 tok/s · 6.02 GiB, no swap** (1 warmup + 2 timed steps) |
| LoRA 2,048 | 701 tok/s · 2.33 GiB | 720 tok/s · 2.10 GiB |
| LoRA 4,096 | 596 tok/s · 2.46 GiB | 606 tok/s · 2.26 GiB |
| LoRA 8,192 | 457 tok/s · 3.19 GiB | 461 tok/s · 2.88 GiB |
| **LoRA 16,384** | 310 tok/s · 4.49 GiB | 309 tok/s · **4.09 GiB** |
| LoRA 32,768 | over the sweep's 600 s limit | 184 tok/s · 6.65 GiB, **swapped 709 MiB: doesn't fit** (1 + 2 steps) |

- **A full fine-tune of a 0.6B model now trains on 16,384-token sequences on a 16 GB M4.** Stock mlx-lm tops out at 4,096 with checkpointing, so that's 4×. In this run the step peaked at 6.02 GiB and nothing swapped.
- Our attention adds 1–8% speed on top of CCE and trims 0.2–0.4 GiB.
- **Reruns of the configurations the sweep skipped** ([`long-seq.jsonl`](../results/train/long-seq.jsonl)):
  - full 4,096, both kernels: 385 tok/s · 5.23 GiB, no swap;
  - full 8,192, both kernels: 295 tok/s · 5.17 GiB, no swap;
  - full 8,192, CCE alone: 288 tok/s · 5.17 GiB, swapped 324 MiB.
- **Swap noise:** by this point the machine held 1.8–2.4 of 3 GB swap from earlier large runs.
  - Full 8,192 with CCE alone has now run 5 times at an identical 5.17 GiB peak. It swapped 0, 0, 171, 514 and 324 MiB.
  - At a ~5 GiB peak on a 16 GB machine, the swap figure tonight tracks the machine's state, not the configuration. The sweep's "doesn't fit" verdicts at these peaks, including the one that skipped full 8k, are not reliable.
  - The fit claims above rest on runs that showed no swap. They need re-checking after a reboot.

**Past 16k: the buffer cache, and 32k** ([`cache-limit.jsonl`](../results/train/cache-limit.jsonl); both kernels + grad checkpointing; 1 warmup + 2 timed steps each):

| setup | MLX buffer cache | tok/s | peak | swapped |
|---|---|---|---|---|
| LoRA 32,768 | off (`mx.set_cache_limit(0)`) | 184 | 6.65 GiB | 716 MiB |
| LoRA 32,768 | default | 184 | 6.71 GiB | 1,039 MiB |
| full 16,384 | off | 199 | 6.02 GiB | **0** (2nd clean run) |
| full 32,768 | off | 120 | 8.52 GiB | 524 MiB |

- ~~The buffer cache isn't what swaps at 32k~~ **(wrong, corrected below):** this was judged from the system swap counter alone, which is noisy. The process footprint shows the cache is 2–3.5 GiB of the real memory use.
- **Full 16,384 is confirmed** by a second clean run.
- **A full fine-tune runs at 32,768 tokens** with an 8.52 GiB peak and steady step times (273 s each), but it swaps, so it doesn't count as fitting.
- LoRA 32k swaps at a 6.65 GiB peak while full 16k doesn't at 6.02 GiB; explained below (the buffer cache adds 2–3.5 GiB that the peak doesn't count). The "isn't the cause" verdict above was drawn from the swap counter alone and was wrong.

**MLX's peak counter undercounts what the machine holds** ([`footprint.jsonl`](../results/train/footprint.jsonl), [`swap-trace-lora32k.tsv`](../results/train/swap-trace-lora32k.tsv)):
- A 5-second trace of a LoRA 32k step showed the process's OS footprint at 9.3 GB during the steps and 10 GB in warmup. MLX reported a 6.71 GiB peak, and free memory fell to about 100 MiB.
- Rows now record `footprint_peak_bytes`, the process's lifetime peak from `proc_pid_rusage`. This is what Activity Monitor counts, Metal buffers included.

| run (both kernels + grad ckpt) | MLX buffer cache | tok/s | MLX peak | **OS footprint peak** | swapped |
|---|---|---|---|---|---|
| full 8,192 | default | 296 | 5.17 GiB | 7.40 GiB | 0 |
| full 8,192 | off | 292 | 5.17 GiB | **5.46 GiB** | 0 |
| full 16,384 | default | 200 | 6.02 GiB | 8.76 GiB | 371 MiB |
| full 16,384 | off | 198 | 6.02 GiB | **6.34 GiB** | 0 |
| LoRA 32,768 | default | 184 | 6.65 GiB | 10.11 GiB | 708 MiB |
| LoRA 32,768 | off | 184 | 6.65 GiB | **7.08 GiB** | 0 |

- **The gap is MLX's buffer cache.** MLX keeps freed buffers for reuse, and its peak counter doesn't include them. Turning the cache off (`--cache-limit-mb 0`, i.e. `mx.set_cache_limit(0)`) cuts the real footprint by 1.9–3.0 GiB at a 0–1.4% speed cost in these single runs.
- This explains the earlier swap noise. At a "5–6 GiB" MLX peak, the machine was really holding 7–10 GiB.
- Caveat: one earlier cache-off LoRA 32k run (`cache-limit.jsonl`) still swapped 716 MiB, so that configuration has 1 clean run out of 2.
- Full 16,384 with the cache at its default has had 2 clean runs out of 3.

**Interleaved 3-round A/B** (both kernels + grad checkpointing; [`ab-cache-limit.jsonl`](../results/train/ab-cache-limit.jsonl)):

| setup | MLX buffer cache | tok/s (median) | speed | OS footprint peak | swapped per run (MiB) |
|---|---|---|---|---|---|
| full 8,192 | default | 296 | – | 7.39 GiB | 0, 0, 506 |
| full 8,192 | 1 GiB cap | 295 | -0.4% | 6.46 GiB | 0, 0, 0 |
| full 8,192 | off | 292 | -1.5% | **5.46 GiB** | 0, 0, 0 |
| full 16,384 | default | 200 | – | 8.76 GiB | 0, 1000, 362 |
| full 16,384 | 1 GiB cap | 200 | +0.3% | 7.06 GiB | 562, 0, 0 |
| full 16,384 | off | 198 | -0.9% | **6.34 GiB** | 0, 0, 17 |
| lora 8,192 | default | 466 | – | 4.60 GiB | 0, 0, 0 |
| lora 8,192 | 1 GiB cap | 464 | -0.5% | 3.70 GiB | 0, 0, 0 |
| lora 8,192 | off | 453 | -2.8% | **3.17 GiB** | 0, 0, 0 |

- **Turning the cache off (`--cache-limit-mb 0`) cuts the real footprint by 1.4–2.4 GiB for 1–3% speed.**
- **It also makes a full fine-tune at 16,384 tokens reliable.** With the cache at its default, 2 of 3 runs swapped (1,000 and 362 MiB). With it off, the worst run swapped 17 MiB, against our 256 MiB limit.
- A 1 GiB cap is the middle ground: about 1 GiB saved at ≤0.5% speed.
- **Recommendation for long sequences on a 16 GB Mac:** `mx.set_cache_limit(0)`, or a small cap. The "doesn't fit" verdicts in the earlier sweeps were measured with the cache at its default, so they're pessimistic. A re-sweep with the cache off is next.
- **Full 32,768 with the cache off still doesn't fit:** 120 tok/s, MLX peak 8.46 GiB, real footprint 8.76 GiB, swapped 999 MiB ([`long-seq.jsonl`](../results/train/long-seq.jsonl)). Full 16k with the cache at its default reached the same 8.76 GiB footprint and swapped in 2 of 3 runs. Past 16k, a full fine-tune needs less memory itself, not just less cache: about 5 GiB is fixed (weights, gradients, Adam state) before any sequence-length memory. (I first wrote that swapping starts near 8.5 GiB of footprint; the re-sweep below has LoRA 32k swapping at 7.05 GiB, so the threshold isn't that clean.)

**Fair re-sweep: longest sequence that fits with the cache off for both stock and ours** (grad checkpointing; [`cacheoff-stock-gradckpt-run1.json`](../results/train/cacheoff-stock-gradckpt-run1.json), [`cacheoff-stack-run1.json`](../results/train/cacheoff-stack-run1.json); one run per cell):

| | stock mlx-lm | ours (attention + CCE) |
|---|---|---|
| full 4,096 | 435 tok/s · footprint 6.87 GiB | – |
| full 8,192 | 323 tok/s · 9.32 GiB · **swapped 459 MiB** | (fits: 5.46 GiB in the A/B above) |
| full 16,384 | – | 198 tok/s · 6.37 GiB · no swap |
| full 32,768 | – | 108 tok/s · 8.76 GiB · **swapped 3.4 GB** |
| LoRA 8,192 | 491 tok/s · 7.10 GiB | (fits: 3.17 GiB in the A/B above) |
| LoRA 16,384 | 326 tok/s · 12.02 GiB · **swapped 828 MiB** | 307 tok/s · 4.41 GiB · no swap |
| LoRA 32,768 | – | 183 tok/s · 7.05 GiB · **swapped 682 MiB** |

- **With the cache off on both sides, stock's limits don't move:** full fine-tune 4,096, LoRA 8,192.
- **Ours:** full fine-tune **16,384** (4× stock) and LoRA **16,384** (2× stock). Footprints are measured by the OS.
- LoRA 32k: cache-off runs swapped 716, 0 and 682 MiB, 1 clean in 3, so it doesn't fit reliably.
- Full 32k: swapped 999 MiB and 3.4 GB in two runs, and the second was 10% slower (108 vs 120 tok/s).

**Knob sweep, head + loss alone at 4,096 tokens** (one run per setting, [`cce-knobs.jsonl`](../results/train/cce-knobs.jsonl); stock: 877 ms frozen / 1,184 ms trained):
- **Trained head: `bwd=atomic` is the one big lever.** 2,190 ms vs 3,051 ms default (−28%). It accumulates the head gradient with fp32 atomics in one kernel, so it does 4 products instead of 5 and isn't bitwise reproducible. Peak extra memory is 0.61 GiB vs 0.05 GiB, but still far below stock's 2.32 GiB.
- **Every other knob** (splits, slots, tile shapes, bk, tnd) lands within about 11% of the default, frozen or trained. The best frozen-head setting is 1,571 ms vs 1,775 ms default. Swapping the tile's wm/wn for larger tm/tn makes it 12–20% slower.

**`split` vs `atomic` in the whole step** (interleaved, 3 rounds, medians; [`ab-cce-atomic.jsonl`](../results/train/ab-cce-atomic.jsonl); `ARENA_CCE_CONFIG=bwd=atomic`):

| setup | split (default) | atomic | speed | peak |
|---|---|---|---|---|
| full 4,096 + grad ckpt | 371 tok/s · 5.23 GiB | 393 tok/s · 5.56 GiB | **+5.9%** | +0.33 GiB |
| full 8,192 + grad ckpt | 287 tok/s · 5.17 GiB | 299 tok/s · 5.63 GiB | **+4.2%** | +0.46 GiB |
| LoRA 8,192 + grad ckpt | 457 tok/s · 3.19 GiB | 458 tok/s · 3.19 GiB | same (frozen head: no dW) | same |

- **Default stays `split`:** it's deterministic and leaner, and memory is what this loss is for.
- **For a full fine-tune that fits either way, `bwd=atomic` is a free 4–6%.**
- Losses agree to 3 decimals: 11.5035 vs 11.4921 at full 4k after 5 steps. Atomic float adds aren't bitwise reproducible.
- Scattered swap of 0.2–0.5 GiB appeared in both arms. With 2.4 of 3 GB swap already in use, it's environmental; peak memory is the comparison.
- **Full 16k** peaks at only 6.33 GiB but swapped 361 MiB, against our 256 MiB limit. By then the machine held 2.7 GB of swap from the night's runs, so this needs a re-test on a fresh boot.

### 3b. Faster CCE kernels (in development: [`arena/cce_dev.py`](../arena/cce_dev.py), not yet in the training step)

The diagnosis: the per-tile fp32 read-modify-write of the dh/dW accumulators dominated, at about 80 GB of traffic per product at 4k tokens. The new kernels:
- keep a 32-row × D fp32 accumulator in registers across a 1,024-thread threadgroup, so each output is written once;
- use a **flash-style forward** that also returns Σ softmax·W, which makes the frozen-head dh elementwise (2 products instead of 3);
- use a deterministic dW kernel with no fp32 scratch and no atomics (4 products for a trained head).

Tests: 57 in `tests/test_cce_dev.py`, all passing.

Head + loss alone (median of 3 runs; [`cce-dev-head-4096.jsonl`](../results/train/cce-dev-head-4096.jsonl), [`cce-dev-head-8192.jsonl`](../results/train/cce-dev-head-8192.jsonl)):

| variant | 4,096 frozen | 4,096 trained | 8,192 frozen | 8,192 trained |
|---|---|---|---|---|
| stock | 892 ms | 1,253 ms | 2,005 ms | 2,788 ms |
| cce.py default | 1,846 | 3,466 | 3,851 | 7,094 |
| **cce_dev default** | **956** | **1,841** | **1,998** | **3,775** |

- **About 1.9× faster than cce.py.** The frozen head is now level with stock; the trained head is 1.35–1.5× stock.
- Extra memory at 8k stays at 0.13–0.46 GiB, against stock's 2.32.
- The machine was noisy during these runs (other apps active, ±20% single-run spread). Every variant, cce.py included, was slower than in the earlier knob sweep, so compare within this table.
- **Next:** an interleaved whole-step A/B, and swapping it in for `--loss cce` if it holds.

## Is training memory-bound or compute-bound?

Both, in three different ways. The figures in this section are arithmetic for planning, not measurements. The baseline will replace them.

1. **Time is mostly compute.** A training step costs about 6 FLOPs per parameter per token, mostly in large matmuls. For 0.5B parameters that is about 3 GFLOP per token. At this M4's measured fp32 matmul peak (3.30 TFLOP/s), the ceiling is roughly 1,100 tokens/sec. Attention and imperfect efficiency lower it further.
2. **The small ops are memory-bound, and that is where frameworks lose time.** Norms, softmax, the loss and the optimizer read and write memory with little math. This is where the arena measured 8–66%, and where our fused kernels help.
3. **Memory capacity is the hard wall.** A full fine-tune with Adam in fp32 needs about 16 bytes per parameter (weights, gradients, two Adam states): about 8 GB for 0.5B parameters, before activations. Activations grow with batch × sequence length × layers. Capacity decides what can be trained at all.

## The levers, in order

| lever | mainly wins | measured by |
|---|---|---|
| Fused kernels (loss, norms, optimizer) | speed and memory | step time, peak memory |
| bf16 weights / activations / gradients | memory. Speed gains little: fp16 matmul measured only 13% faster than fp32 (3.72 vs 3.30 TFLOP/s) | peak memory, longest sequence |
| Activation checkpointing (recompute instead of store) | memory, at a cost in compute | memory vs step time |
| SSD offload of optimizer state | capacity | largest model that trains, tokens/sec |
| Several Macs, each holding part of the state | capacity first, then speed | largest model, tokens/sec vs network speed |

## Idea: use the SSD for training state

**Measured on this Mac** ([`scripts/ssd_bandwidth.py`](../scripts/ssd_bandwidth.py)): the internal SSD (APPLE SSD AP0512Z) moves 4 GiB sequentially, bypassing the page cache, at **3.0–3.5 GB/s write** and **2.6–2.7 GB/s read** (three runs). That is about 40× slower than unified memory (111 GB/s measured).

- **As plain extra memory, no.** That is macOS swap, and the arena has already seen what it does: while the machine swapped, the same benchmark row took anywhere from 1.4 to 49 s.
- **As deliberate offload, maybe, and it is worth an experiment.** Some state is touched exactly once per step: the optimizer state (and fp32 master weights) is read, updated and written back. That traffic can be streamed from the SSD layer by layer while the GPU computes. Large clusters do this (ZeRO-Infinity in DeepSpeed). We don't know of anyone doing it on a Mac.
  - For 0.5B parameters the Adam state is about 4 GB each way per step, so about 3 s of SSD traffic at the speeds above.
  - At the ~1,100 tokens/sec ceiling, a step of a few thousand tokens (via gradient accumulation) already computes for longer than that. With overlap, the SSD time could mostly hide.
- **What it could buy:** a model bigger than RAM allows. For example, 1B parameters with bf16 weights and gradients in RAM (about 4 GB) and fp32 master weights plus Adam state on the SSD (about 12 GB). The experiment would measure tokens/sec and the largest model that trains.
- **External SSD:** a Thunderbolt/USB4 drive is probably about as fast as this internal one, not faster (to be measured). The reason to use one is **wear**. Offload writes gigabytes every step, so 1,000 steps at 4 GB is 4 TB written. The internal SSD is soldered in. Offload experiments should run on a replaceable external drive.

## Later: several Macs

Two uses, in this order:

1. **Capacity:** each Mac holds a share of the optimizer state and gradients (ZeRO-style sharding), so the model can grow with the number of machines.
2. **Speed:** data-parallel training. Every step, the machines must sum their gradients over the network: about 1 GB per step for 0.5B parameters in bf16. The network speed between Macs (Thunderbolt) decides how well this scales, so it gets measured first.

MLX distributed can run several processes on one Mac to test the code, but that gives no speedup. This phase starts when a second Mac is available.

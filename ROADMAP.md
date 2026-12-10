# Roadmap

**Goal: make training on a Mac good.** We start with one 16 GB M4 and later move to several Macs. The reasoning, the arithmetic and the SSD idea are in [docs/training-plan.md](docs/training-plan.md).

**Target:** a full fine-tune of a ~0.5B-parameter model (e.g. Qwen3-0.6B) in MLX on a 16 GB M4. Against plain MLX we report **tokens/sec, peak memory and the longest sequence (or biggest batch) that fits**, plus a loss curve showing the result is still correct.

**Rule:** every change is measured before and after on those numbers and gets a row in the impact table in [docs/training-plan.md](docs/training-plan.md). Work is ordered by each operation's **measured** share of the training step.

## Phase 1: Arena (done; now the measurement tool)

Every way to write GPU kernels on a Mac, scored against this chip's measured roofline, for inference and training kernels.

- [x] 13 kernels (7 inference, 6 training), 9 toolkits, correctness gate, dispatch-inclusive timing, peak memory, swap detection, median of three runs.
- [ ] **Results from other Macs** via community PRs (see below).
- The arena keeps measuring inference, but we no longer build new inference kernels: the best framework per kernel already reaches a median of 91% of roofline there.

## Phase 2: Training baseline (next)

- [ ] A plain-MLX full fine-tune step for the target model: tokens/sec, peak memory, longest sequence that fits without swapping, and time and memory per operation (matmuls, attention, norms, loss, optimizer).
- [ ] The same step with a switch per operation between MLX and our kernels, so every change gets a before/after row.

## Phase 3: Our training kernels, in order of measured share of the step

1. **Fused linear + cross-entropy.**
   - [x] *2a, first version in the arena* (`linear_cross_entropy`): chunk over T, MLX matmuls + our CE kernel per chunk; peak memory measured against the naive versions. At T=8192, V=32k it needs 908 MiB vs 2.3–3.0 GiB naive, but the Liger-style Triton version needs 442 MiB.
   - [x] *2b, in place*: the CE kernel writes dlogits over the logits slab, and a simdgroup-matrix kernel adds `g^T h` straight into `dW`. That gives 379 MiB at T=8192 (floor: 314 MiB of outputs), below Triton's 442 MiB, in the same 1.21 s as 2a; Triton takes 1.09 s.
   - [ ] Close the remaining 10–12% time gap to the Triton port, which sits in the matmuls (MLX vs MPS). A single kernel that never writes the logits slab would save only ~31 MiB more.
2. **bf16 training kernels** (fused linear + cross-entropy, AdamW with fp32 master weights, norms). Mostly a memory win: fp16 matmul measured only 13% faster than fp32 here.
3. **Fused RMSNorm** forward + backward (save `rstd` from the forward; fuse the residual add).
4. **AdamW across all parameters in one launch** (multi-tensor apply).
5. **Attention backward** (FlashAttention-2 style, simdgroup matrix ops).

## Phase 4: Memory levers

- [ ] **Activation checkpointing:** recompute activations in the backward pass instead of storing them; measure memory saved vs step time lost.
- [ ] **SSD offload of optimizer state:** stream Adam state (and fp32 master weights) between SSD and RAM layer by layer, overlapped with compute (ZeRO-Infinity style). Goal: the largest model that trains on a 16 GB Mac. Measured so far: the internal SSD moves 2.6–2.7 GB/s read and 3.0–3.5 GB/s write (`scripts/ssd_bandwidth.py`). Run on an external drive to spare the soldered internal SSD from wear, and measure that drive's speed first.

## Phase 5: Several Macs (once a second Mac is available)

1. **Capacity:** shard optimizer state and gradients across Macs (ZeRO-style).
2. **Speed:** data-parallel training over Thunderbolt (MLX distributed). Measure the link speed first: gradients are about 1 GB per step for 0.5B parameters in bf16.

MLX distributed can run several processes on one Mac to test the code, but that gives no speedup.

### Measurement improvements (ongoing)

- [x] Peak device memory per call (MLX counter; per-op sampling for PyTorch).
- [x] Repeatability: per-row median of three full runs, spread reported (`arena combine`, `scripts/repeatability.py`).
- [x] Swap detection: rows timed while the machine swapped are flagged.
- [ ] Energy per call (`powermetrics`; needs a one-line sudoers rule) and sustained-load thermals on fanless Macs.
- [ ] Memory numbers for `torch.compile` and tinygrad (need allocator hooks below Python dispatch).

### Results from other chips

M1–M5 (and Pro/Max/Ultra) results come from community PRs: run `scripts/run_all.sh` three times, `python -m arena combine` the runs, and open a PR with `results/<chip>-<date>.json` (and `.md`/`.png`). Different bandwidth/compute ratios change which kernels are memory-bound, so every chip adds information.

## Possible later directions

- A **Helion-style autotuned DSL for Metal**: PyTorch-like kernel code plus a search over tile sizes / threadgroup shapes, compiled through `mx.fast.metal_kernel` or `torch.mps.compile_shader`.
- **CuTe-style layout algebra for Apple's simdgroup matrix instructions**: composable layouts for `simdgroup_matrix` (and Metal 4 tensor ops) so tiled matmul/attention kernels can be written once and retargeted.

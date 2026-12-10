# Roadmap

**Goal: make training on a Mac good.** We start with one 16 GB M4 and later move to several Macs. The reasoning, the arithmetic and the SSD idea are in [docs/training-plan.md](docs/training-plan.md).

**Target:** a full fine-tune of a ~0.5B-parameter model (e.g. Qwen3-0.6B) in MLX on a 16 GB M4. Against plain MLX we report **tokens/sec, peak memory and the longest sequence (or biggest batch) that fits**, plus a loss curve showing the result is still correct.

**Rule:** every change is measured before and after on those numbers and gets a row in the impact table in [docs/training-plan.md](docs/training-plan.md). Work is ordered by each operation's **measured** share of the training step.

## Phase 1: Arena (done; now the measurement tool)

Every way to write GPU kernels on a Mac, scored against this chip's measured roofline, for inference and training kernels.

- [x] 13 kernels (7 inference, 6 training), 9 toolkits, correctness gate, dispatch-inclusive timing, peak memory, swap detection, median of three runs.
- [ ] **Results from other Macs** via community PRs (see below).
- The arena keeps measuring inference, but we no longer build new inference kernels: the best framework per kernel already reaches a median of 91% of roofline there.

## Phase 2: Training baseline (done)

Full results: [`docs/training-plan.md`](docs/training-plan.md), [`results/train/summary.md`](results/train/summary.md).

- [x] A plain-MLX full fine-tune and LoRA step for a Qwen3-0.6B-shaped model, measured for tokens/sec, peak memory and the longest sequence that fits without swapping. Each part of the step is placed against the M4's bf16 peak (MLP 87%, LM head + loss 83%, attention 55%), and the step is compared with PyTorch MPS + HF (1.7–1.8× slower).
- [x] Switches between MLX and our kernels (`--attn`, `--loss`), so every change gets a before/after row; speed claims come from interleaved same-session A/Bs.

## Phase 3: Our training kernels, in order of measured share of the step

1. **Attention** (FlashAttention-2 style forward + backward, `arena/attention.py`).
   - [x] 1.66 / 1.39 / 1.19 / 1.13× MLX's attention at 1k / 2k / 4k / 8k tokens (forward + backward), and still 1.14–1.41× MLX with its best `MLX_SDPA_VJP_BLOCK`.
   - [x] Training step +7.5–9.4% at 1–2k tokens, +4.7% at 4k (interleaved A/B).
2. **Fused linear + cross-entropy.**
   - [x] *Arena version* (`linear_cross_entropy`): chunked over T, 379 MiB at T=8192, V=32k (Triton port: 442 MiB).
   - [x] *Cut cross-entropy for MLX* (`arena/cce.py`): Metal kernels that never build the logits, compatible with `mx.compile` and deterministic by default. Head + loss memory at 8k tokens drops from 2.32 GiB to 0.08 GiB. **With gradient checkpointing, the longest sequence that fits goes from 4,096 to 8,192 tokens for the full fine-tune and from 8,192 to 16,384 for LoRA.** With our attention as well, a full fine-tune reaches 16,384. Cost: 6–25% speed.
   - [ ] Close CCE's speed gap: the `bwd=atomic` mode makes head + loss 28% faster; next are kernel efficiency (55–62% of peak vs stock's 83%) and gradient filtering on a trained model.
   - [x] *Negative result:* a sequential chunked loss in plain MLX (`arena/seq_loss.py`) uses more memory, because MLX evaluates the graph breadth-first.
3. **Fused RMSNorm** forward + backward, and **AdamW across all parameters in one launch**: small shares of the step at the target size; not started.

## Phase 4: Memory levers

- [x] **Activation checkpointing** (mlx-lm's `--grad-checkpoint`): measured in every sweep above.
- [x] **`MLX_BFS_MAX_WIDTH=1`** with mlx-lm's chunked loss: LoRA 16k peak drops from 6.43 to 4.46 GiB at the same speed (3 runs each).
- [ ] **Swap-free 32k LoRA:** the step peaks at 6.65 GiB but still swaps; look at MLX's buffer cache (`mx.set_cache_limit`).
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

# Roadmap

## Phase 1: Arena (this release)

Benchmark the ways to write GPU kernels on a Mac, kernel by kernel, for the ops that dominate small-model **inference and training**, scored against this chip's measured roofline.

- [x] 12 kernels: 7 inference (rmsnorm, softmax, SwiGLU, gemv, gemm, MLX-format q4 gemv, GQA decode attention) and 5 training (softmax backward, RMSNorm backward, fused cross-entropy forward+backward, AdamW step, linear backward)
- [x] Backends: MLX ops, PyTorch eager (MPS), `torch.compile` (MPS), tinygrad, Triton (Metal port), our own Metal kernels, TileLang, numba-metal, and Mojo (working since Xcode + the Metal toolchain were installed)
- [x] Correctness gate, roofline from measured ceilings, dispatch-inclusive timing, results JSON + markdown + chart
- [ ] **Results from other Macs** via community PRs (see below).
- [ ] More Triton ports side by side (triton-msl on Python 3.14), and more kernels for TileLang, numba-metal and Mojo (bf16/fp16 inference kernels, Mojo `rmsnorm`).

## Phase 2: Own kernels

Beat the field where the arena shows the biggest gaps, starting with **training kernels**: a "Liger-Kernel for Apple Silicon". In priority order:

1. **Fused linear + cross-entropy.**
   - [x] *2a, first version in the arena* (`linear_cross_entropy`): chunk over T, MLX matmuls + our CE kernel per chunk; peak memory measured against the naive versions. At T=8192, V=32k it needs 908 MiB vs 2.3–3.0 GiB naive, but the Liger-style Triton version needs 442 MiB.
   - [x] *2b, in place*: the CE kernel writes dlogits over the logits slab, and a simdgroup-matrix kernel adds `g^T h` straight into `dW`. That gives 379 MiB at T=8192 (floor: 314 MiB of outputs), below Triton's 442 MiB, in the same 1.21 s as 2a; Triton takes 1.09 s.
   - [ ] Close the remaining 10–12% time gap to the Triton port, which sits in the matmuls (MLX vs MPS). A single kernel that never writes the logits slab would save only ~31 MiB more.
2. **bf16 variants of the training kernels.** Halves `dW` and the activations, which matters most on a 16 GB machine.
3. **Fused RMSNorm forward/backward** (backward already fused here; next: save `rstd` from the forward, and fuse with the residual add).
4. **Fused AdamW** across all parameters in one launch (multi-tensor apply), optionally with fp32 master weights + bf16 params.
5. **Attention backward** (FlashAttention-2 style, simdgroup matrix ops).
6. Then the inference "hard kernels": **q4 gemv** and **decode attention** (split-K over the KV cache), where MLX is already strong and the bar is high.

### Measurement improvements (ongoing)

- [x] Peak device memory per call (MLX counter; per-op sampling for PyTorch).
- [x] Repeatability: per-row median of three full runs, spread reported (`arena combine`, `scripts/repeatability.py`).
- [x] Swap detection: rows timed while the machine swapped are flagged.
- [ ] Energy per call (`powermetrics`; needs a one-line sudoers rule) and sustained-load thermals on fanless Macs.
- [ ] Memory numbers for `torch.compile` and tinygrad (need allocator hooks below Python dispatch).

## Phase 3: "Fits in 16 GB" training demo

The concrete single-Mac goal: **fine-tune a small model (e.g. Qwen3-0.6B) or train a ~100M-parameter model from scratch on a 16 GB Mac, at a batch size / sequence length where the naive MLX or PyTorch path runs out of memory or swaps and ours fits.** Report tokens/sec, peak memory and loss curves against the naive baseline at the largest batch × sequence length that fits for each, on the same data and hyperparameters (and against `mlx_lm.lora` for the fine-tune).

## Stretch (contributions welcome): multi-Mac

Data-parallel training across Macs over Thunderbolt (MLX distributed / JACCL; `mlx.launch`): scaling efficiency from 1 → 2 → 4 machines and where the time goes (compute vs all-reduce). This is not planned work: the project is developed on a single Mac. MLX distributed can run as several processes on one machine to test the communication code, but that gives no speedup. If you have several Macs and want to try it, a PR is welcome.

### Results from other chips

M1–M5 (and Pro/Max/Ultra) results come from community PRs: run `scripts/run_all.sh` three times, `python -m arena combine` the runs, and open a PR with `results/<chip>-<date>.json` (and `.md`/`.png`). Different bandwidth/compute ratios change which kernels are memory-bound, so every chip adds information.

## Possible later directions

- A **Helion-style autotuned DSL for Metal**: PyTorch-like kernel code plus a search over tile sizes / threadgroup shapes, compiled through `mx.fast.metal_kernel` or `torch.mps.compile_shader`.
- **CuTe-style layout algebra for Apple's simdgroup matrix instructions**: composable layouts for `simdgroup_matrix` (and Metal 4 tensor ops) so tiled matmul/attention kernels can be written once and retargeted.

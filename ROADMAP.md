# Roadmap

## Phase 1: Arena (this release)

Benchmark the ways to write GPU kernels on a Mac, kernel by kernel, for the ops that dominate small-model **inference and training**, scored against this chip's measured roofline.

- [x] 12 kernels: 7 inference (rmsnorm, softmax, SwiGLU, gemv, gemm, MLX-format q4 gemv, GQA decode attention) and 5 training (softmax backward, RMSNorm backward, fused cross-entropy forward+backward, AdamW step, linear backward)
- [x] Backends: MLX ops, PyTorch eager (MPS), `torch.compile` (MPS), tinygrad, Triton (Metal port), our own Metal kernels; TileLang / Mojo / numba-metal attempted (see README for status)
- [x] Correctness gate, roofline from measured ceilings, dispatch-inclusive timing, results JSON + markdown + chart
- [ ] **Results from other Macs.** M1, M2, M3, M5, Pro/Max/Ultra: run `scripts/run_all.sh` and open a PR adding your `results/<chip>-<date>.json` (and `.md`/`.png`). Different bandwidth/compute ratios change which kernels are memory-bound, so every chip adds information.
- [ ] More Triton ports side by side (triton-msl on Python 3.14), and TileLang / Mojo once their Metal paths work from Python on this setup.

## Phase 2: Own kernels

Beat the field where the arena shows the biggest gaps, starting with **training kernels**: a "Liger-Kernel for Apple Silicon".

1. **Fused linear + cross-entropy.** Never materialize the `[T, V]` logits (512 × 128k × 4 B = 263 MB per micro-batch). *First version in the arena* (`linear_cross_entropy`): chunk over T, our CE kernel per chunk, peak memory measured against the naive versions. Next: a single Metal kernel that computes logits tiles with simdgroup matrix ops and never writes them to memory, plus bf16 inputs; and in-place `dW` accumulation in MLX (its functional `addmm` keeps a second `[V, D]` buffer alive).
2. **Fused RMSNorm forward/backward** (backward already fused here; next: save `rstd` from the forward, and fuse with the residual add).
3. **Fused AdamW** across all parameters in one launch (multi-tensor apply), optionally with fp32 master weights + bf16 params.
4. **Attention backward** (FlashAttention-2 style, simdgroup matrix ops).
5. Then the inference "hard kernels": **q4 gemv** and **decode attention** (split-K over the KV cache), where MLX is already strong and the bar is high.

### Measurement improvements (ongoing)

- [x] Peak device memory per call (MLX counter; per-op sampling for PyTorch).
- [x] Repeatability: three full runs, spread of medians reported (`scripts/repeatability.py`).
- [ ] bf16 / fp16 variants of the training kernels (all fp32 today).
- [ ] Energy per call (`powermetrics`, needs sudo) and sustained-load thermals on fanless Macs.
- [ ] Memory numbers for `torch.compile` and tinygrad (need allocator hooks below Python dispatch).

## Phase 3: Small trainer / engine

Fine-tune or train a small model end to end on one Mac with these kernels, e.g. Qwen3-0.6B (LoRA and full) or a ~100M-parameter model from scratch. Compare step time, tokens/sec and peak memory against MLX (`mlx_lm.lora`) and PyTorch MPS on the same data and hyperparameters.

## Phase 4: Multi-Mac

Data-parallel training across Macs over Thunderbolt (MLX distributed / JACCL; `mlx.launch`). Measure scaling efficiency from 1 → 2 → 4 machines and where the time goes (compute vs all-reduce), using the Phase 2 kernels.

## Possible later directions

- A **Helion-style autotuned DSL for Metal**: PyTorch-like kernel code plus a search over tile sizes / threadgroup shapes, compiled through `mx.fast.metal_kernel` or `torch.mps.compile_shader`.
- **CuTe-style layout algebra for Apple's simdgroup matrix instructions**: composable layouts for `simdgroup_matrix` (and Metal 4 tensor ops) so tiled matmul/attention kernels can be written once and retargeted.

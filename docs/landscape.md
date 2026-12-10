# Landscape: GPU kernels on Apple Silicon (December 2026)

This page maps what already exists for writing GPU kernels on a Mac, and why `metal-arena` measures what it measures. It was compiled from public sources in December 2026 (all links checked to resolve when written). Several of the projects listed are small community efforts, and their status and numbers come from their own READMEs, not from us. The benchmark itself is the real test of whether they work: see the results table in the [README](../README.md).

## The stack, layer by layer

| Layer | What it does | Examples on Mac | Benchmarked by metal-arena? |
|---|---|---|---|
| App | The interface you chat with | Ollama, LM Studio | No: a wrapper over the layers below |
| Inference engine | Loads weights, manages the KV cache, samples tokens | llama.cpp, mlx-lm | No: already compared by model-level leaderboards ([example](https://llmcheck.net/leaderboard)) |
| Framework / graph compiler | Represents the model as a graph and fuses ops | MLX (`mx.compile`), PyTorch (`torch.compile`), tinygrad | **Yes** |
| Kernels / kernel languages | The individual GPU programs, and the languages used to write them | Raw Metal, `mx.fast.metal_kernel`, Triton ports, TileLang, Mojo | **Yes** |
| Shader compiler | Turns Metal Shading Language / AIR into GPU machine code | Apple's Metal compiler | Fixed (Apple) |
| Hardware | GPU, Neural Engine, unified memory | M1–M5 | Fixed (Apple) |

Model-level leaderboards answer "which engine gives the most tokens per second?" Nobody answers "if I write the same kernel with each toolkit, which is fastest, and how close does it get to the hardware limit?" That is the gap metal-arena fills, and it covers training kernels as well as inference kernels.

## Ways to write a GPU kernel on a Mac

### Per-block (Triton style)
There is no Apple backend in upstream Triton. Community efforts:
- [mocusez/triton-metal](https://github.com/mocusez/triton-metal): lowers Triton through MLIR to Metal Shading Language and launches via `torch.mps.compile_shader` on torch MPS tensors. Ships a CPython 3.12 macOS arm64 wheel. **This is the port metal-arena currently runs** (`triton_msl` backend).
- [triton-msl](https://github.com/bledden/triton-msl): compiles `@triton.jit` kernels to Metal Shading Language; v0.3.0 is described as ["correct-or-refuse"](https://github.com/bledden/triton-msl/releases/tag/v0.3.0). Its native wheel targets CPython 3.14.
- [akashmadhu4/triton-metal](https://github.com/akashmadhu4/triton-metal): TTGIR → AIR → metallib. Build from source, tested on an M1 Pro.
- [triton-ext PR #127](https://github.com/triton-lang/triton-ext/pull/127): a minimal Apple GPU backend for Triton's extensions repo (elementwise ops per its description).
- [NeuroBrix/triton-ext wheels](https://github.com/NeuroBrix/triton-ext/releases): macOS arm64 builds.
- [Enceladus](https://pypi.org/project/enceladus/): a Triton-like tile language that compiles to Metal Shading Language.

### Tiles with explicit memory control
- [TileLang](https://github.com/tile-ai/tilelang): Apple Metal backend since October 2025 ([PR #799](https://github.com/tile-ai/tilelang/pull/799)), using TVM's Metal codegen and `torch.mps.compile_shader`.
- [ThunderMittens](https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx): Hazy Research's port of [ThunderKittens](https://github.com/HazyResearch/ThunderKittens)' tile primitives to Metal.

### Python-like languages with their own compiler
- [Mojo](https://forum.modular.com/t/apple-silicon-gpu-support-in-mojo/2295): Apple GPU support since Modular 25.7, expanded since (see the [Mojo docs](https://docs.modular.com/mojo/)). Modular's stdlib includes Apple-specific matmul and attention kernels.

### Per-thread (CUDA / Numba style)
- [numba-metal](https://github.com/eviking/numba-metal): `@metal.jit` compiles a subset of Numba-typed Python to Metal Shading Language.
- [unigpu](https://github.com/laveneau/unigpu): the numba-cuda API across CUDA, ROCm, Metal and OpenCL.
- [MetaXuda](https://github.com/Perinban/MetaXuda): runs Numba `@cuda.jit` code by mapping CUDA runtime calls to Metal.
- [cuda-metal](https://github.com/Lulzx/cuda-metal): CUDA-style APIs on Metal.

### Frameworks with escape hatches
- **MLX**: built-in ops, `mx.compile` fusion, and `mx.fast.metal_kernel` for inline Metal source (what our own kernels use).
- **PyTorch**: [`torch.mps.compile_shader`](https://docs.pytorch.org/docs/2.9/generated/torch.mps.compile_shader.html) for raw Metal, and an early Inductor MPS backend for `torch.compile` ([source](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/codegen/mps.py)).
- **tinygrad**: generates Metal kernels automatically from tensor ops.

### Algorithm/schedule split
- [Halide](https://halide-lang.org/) and TVM both have Metal backends. Both are mature but aimed at image processing and general tensor programs rather than LLM kernels.

### AI-written kernels
- [Anneal](https://github.com/Exorust/anneal): LLM-driven evolutionary search for Metal kernels.
- [Metal-Sci](https://arxiv.org/abs/2605.09708): a benchmark scoring LLM-generated Metal kernels as a percentage of roofline.
- [mlx-kda](https://github.com/rachittshah/mlx-kda): kernel-design agents for MLX, with a roofline harness and anti-cheat verification.
- [metal-megakernels](https://github.com/KevGomes1403/metal-megakernels): persistent Metal kernels for LLM inference.
- [Metal Sandbox](https://arxiv.org/abs/2611.17294): isolated execution for GPU coding agents on Apple Silicon.

### No Metal version found
- **CuTe DSL** (NVIDIA's layout algebra)
- **Helion** (PyTorch-like kernels with autotuning)
- **NVIDIA Warp** and **cuTile**

These are candidate gaps for later phases.

## Performance analysis that exists
- [llm-inference-roofline](https://github.com/akrai37/llm-inference-roofline): roofline model of llama.cpp Metal decode on an M2.
- [minillm-metal](https://github.com/MatiiiBL/minillm-metal): reports measured M4 GPU ceilings (about 114 GB/s per its README) and per-token command-buffer overhead. On our M4 we measure 97–100 GB/s with copy, elementwise, reduction and hand-written read kernels; see [methodology](methodology.md).
- [mlx-profiler](https://github.com/bquast/mlx-profiler): per-op arithmetic intensity and a roofline scatter plot for MLX ops.

None of these compares kernel *languages* against each other, and none covers training kernels.

## Training on Mac
- Apple's WWDC26 session [Explore distributed inference and training with MLX](https://developer.apple.com/videos/play/wwdc2026/233/) covers distributed fine-tuning across Macs with `mlx.launch` and the JACCL communication backend.
- [Fine-tuning on Apple Silicon with RDMA over Thunderbolt](https://arxiv.org/pdf/2609.18066): Thunderbolt links as RDMA interfaces for data-parallel fine-tuning.
- [PyTorch training across Mac Studios](https://arxiv.org/pdf/2610.39029): multi-Mac PyTorch training.
- [Profiling Apple Silicon for ML training](https://arxiv.org/pdf/2501.14925v1): the performance gap against NVIDIA is real, and its causes were not well understood.

**The gap:** cluster-level training on Macs is getting attention, but kernel-level training performance (backward passes, fused losses, optimizer steps) is not benchmarked anywhere. On NVIDIA, [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) showed that fused training kernels (fused linear cross-entropy, RMSNorm, SwiGLU) bring large memory and speed gains. There is no equivalent for Apple Silicon.

## Where metal-arena fits
1. **Phase 1, Arena:** kernel-level benchmark of the toolkits above for small-model inference **and training**, scored against measured hardware ceilings.
2. **Phase 2, Own kernels:** close the biggest gaps the Arena finds, starting with training kernels ("Liger-Kernel for Apple Silicon").
3. **Phase 3, "fits in 16 GB":** fine-tune or train a small model on a 16 GB Mac where the naive MLX/PyTorch path runs out of memory or swaps and these kernels fit.
- *Stretch, contributions welcome:* multi-Mac data-parallel training over Thunderbolt (not planned work; the project runs on one Mac).

# metal-arena

**Every way to write a GPU kernel on a Mac, measured against the hardware limit, for inference *and* training.**

Model-level leaderboards compare engines (llama.cpp vs MLX tokens/sec). Nobody compares the *kernel languages* head to head on Apple Silicon: if you write the same RMSNorm, softmax, cross-entropy or AdamW step in MLX, PyTorch, `torch.compile`, tinygrad, Triton, TileLang, numba-metal or raw Metal, which one is fastest, and how close does it get to what the chip can actually do?

metal-arena answers that kernel by kernel, for the ops that dominate **small-model inference and training** (Llama-3.2-1B shapes), and scores every result as a **% of this machine's measured roofline**, not just against the other backends. Training kernels (backward passes, fused loss, optimizer step) get equal weight. Almost nobody benchmarks those on a Mac.

![% of roofline per kernel and backend on an Apple M4](results/apple-m4-2026-12-09.png)

## The stack

```
  App                Ollama, LM Studio ...                          (not measured)
  Inference engine   llama.cpp, mlx-lm ...                          (other leaderboards)
  ───────────────────────────────────────────────────────────────────────────────
  Framework / graph  MLX ops + mx.compile · PyTorch eager · torch.compile · tinygrad   ◀ measured
  Kernel language    raw Metal (mx.fast.metal_kernel) · Triton (Metal port) ·       ◀ measured
                     TileLang · numba-metal · Mojo
  ───────────────────────────────────────────────────────────────────────────────
  Shader compiler    Apple Metal compiler (MSL → AIR → GPU ISA)     (fixed)
  Hardware           M-series GPU + unified memory                  (fixed, = the roofline)
```

See [docs/landscape.md](docs/landscape.md) for everything that exists in this space, with links.

## What we found (Apple M4, 10-core GPU, 16 GB)

All numbers below come from [`results/apple-m4-2026-12-09.json`](results/apple-m4-2026-12-09.json). Measured ceilings: **112 GB/s** DRAM bandwidth (Apple's datasheet: 120 GB/s), **3.72 TFLOP/s** fp16 and **3.29 TFLOP/s** fp32 matmul. These are results from **one machine** (a base M4 with 16 GB); chips with more bandwidth per GPU core will shift some of them, so results from other Macs are welcome (see below).

1. **Training kernels sit further from the roofline than inference kernels.** Taking the best of MLX, PyTorch eager and `torch.compile` for each kernel, the median is about 90% of roofline for inference (non-decode configs) and 84% for training. The framework you actually use matters more than the median suggests:
   - **PyTorch eager, RMSNorm backward: 6% of roofline** (14.9 ms, via autograd on `F.rms_norm`). Our fused Metal kernel: 83% (1.09 ms), **13.7× faster**. MLX's autodiff of `mx.fast.rms_norm` is close (79%).
   - **MLX, softmax backward: 32%** (5.55 ms) vs 81–90% for our kernel, the Triton port and `torch.compile`.
   - **Cross-entropy (forward+backward) is the kernel where even the best implementation is furthest from the roofline:** no framework exceeds 64%, and at V=128k the best result is our kernel's 57%. PyTorch eager 19–20%, MLX 50–53%, `torch.compile` 40–64%, Triton (Liger-style) 47–48%. Our one-threadgroup-per-row kernel is best at 77% (V=32k) and 57% (V=128k). A separate loss kernel has to read each `[T, V]` logits row twice (once for max/sum-exp, once for the gradient), so unless the row stays in cache it tops out near 67% of the read-once-write-once roofline. The real fix is to never write the logits at all: fused linear + cross-entropy (Phase 2).
   - **AdamW:** PyTorch's own fused kernel (`torch._fused_adamw_`, what `AdamW(fused=True)` calls) reaches 63%; our elementwise Metal kernel reaches 99%.
2. **4-bit inference is MLX's home turf.** `mx.quantized_matmul` runs MLX's q4 format at 85–91% of roofline. PyTorch has no fused kernel for it: dequantize-then-matmul is 1% eager (144 ms vs 1.56 ms for the LM head) and 22–33% compiled.
3. **Decode attention:** MLX's `scaled_dot_product_attention` reaches 69% (1k context) and 89% (8k context); PyTorch's SDPA with GQA reaches 33% and 61%.
4. **At batch 1, launch overhead is the whole story.** RMSNorm on one token moves 8 KB. Per call, with calls queued back to back: MLX 2.0 µs (ops share one graph evaluation), our Metal kernel 2.7 µs, PyTorch eager 3.8 µs, TileLang 5.2 µs, Triton port and `torch.compile` ~11.5 µs, numba-metal 36 µs, tinygrad 77 µs. A single isolated call (launch, then wait, with the GPU otherwise idle) takes 172–452 µs for this kernel across backends.
5. **The third-party languages are viable on Metal.** On the simple memory-bound kernels (prefill rmsnorm/softmax, gemv), TileLang and numba-metal reach 75–86% of roofline with straightforward one-threadgroup-per-row code; the Triton port reaches 56–89% and tinygrad 40–88%. The rough edges are in the tooling: TileLang's `T.reduce_*` has no Metal lowering yet, the Triton port is very sensitive to `num_warps` (its default made loop-heavy kernels up to 10× slower), and numba-metal needed two in-process fixes to run on this machine (see below).
6. **Our hand-written Metal kernels** (Phase 1: 7 kernels in [`arena/backends/mlx_metal.py`](arena/backends/mlx_metal.py)) are within 2 points of MLX on prefill-size inference ops but behind on one-token softmax (78% vs 91%). On training they lead on 3 of the 4 they cover (RMSNorm backward, cross-entropy, AdamW); on softmax backward, `torch.compile` (90%) and the Triton port (86%) beat ours (81%).

**Recommended Phase 2 target: fused linear + cross-entropy**, then attention backward. Cross-entropy is where even the best implementation is furthest from the roofline, and fusing it with the LM-head matmul also removes the largest activation in small-model training (`[T, V]` logits: 263 MB per 512 tokens at a 128k vocab, plus its gradient).

## Results

Cell = **% of roofline** · median time per call. Higher is better; 100 = the measured hardware ceiling. A backend that fails the correctness check gets no time. `–` = not implemented for that backend.

<!-- RESULTS:START (generated from results/apple-m4-2026-12-09.md) -->
Machine: Apple M4 (10-core GPU, 16.0 GB), macOS 27.2.1

Packages: python 3.12.13, numpy 2.5.5, mlx 0.32.5, torch 2.15.0, matplotlib 3.11.2, tinygrad 0.14.0, triton 3.9.0+gitfaeadbc2, tilelang 0.1.16, numba 0.67.0, numba-metal 0.1.0.dev0. Run: 2026-12-09T18:21:32.

Measured ceilings: **112 GB/s** DRAM bandwidth (Apple's published figure: 120 GB/s), **3.72 TFLOP/s** fp16 matmul, **3.29 TFLOP/s** fp32 matmul.

#### Inference kernels

| kernel | config | bound | mlx_ops | mlx_metal | torch_mps | torch_compile | tinygrad | triton_msl | tilelang | mojo | numba_metal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rmsnorm | decode | memory | **5%** · 2.0 µs | **4%** · 2.7 µs | **3%** · 3.8 µs | **1%** · 11.6 µs | **0%** · 77.0 µs | **1%** · 11.4 µs | **2%** · 5.2 µs | n/a | **0%** · 35.8 µs |
| rmsnorm | prefill | memory | **89%** · 169.3 µs | **89%** · 169.3 µs | **89%** · 167.9 µs | **84%** · 179.5 µs | **56%** · 266.5 µs | **56%** · 267.8 µs | **84%** · 178.8 µs | n/a | **79%** · 189.9 µs |
| softmax | decode | memory | **91%** · 10.3 µs | **78%** · 12.0 µs | **63%** · 15.0 µs | **51%** · 18.5 µs | **14%** · 67.4 µs | **38%** · 24.5 µs | **47%** · 19.7 µs | n/a | **29%** · 32.5 µs |
| softmax | prefill | memory | **89%** · 1.35 ms | **87%** · 1.38 ms | **87%** · 1.39 ms | **90%** · 1.33 ms | **40%** · 2.97 ms | **86%** · 1.40 ms | **86%** · 1.40 ms | n/a | **86%** · 1.39 ms |
| silu_mul | decode | memory | **17%** · 2.6 µs | **15%** · 2.9 µs | **10%** · 4.4 µs | **4%** · 10.8 µs | **1%** · 85.3 µs | **6%** · 7.7 µs | – | n/a | – |
| silu_mul | prefill | memory | **90%** · 1.00 ms | **88%** · 1.02 ms | **54%** · 1.66 ms | **91%** · 993.0 µs | **88%** · 1.02 ms | **89%** · 1.01 ms | – | n/a | – |
| gemv | up | memory | **87%** · 343.3 µs | – | **86%** · 347.8 µs | **99%** · 304.4 µs | **79%** · 377.8 µs | **76%** · 396.7 µs | **80%** · 373.6 µs | n/a | **83%** · 362.8 µs |
| gemv | down | memory | **88%** · 342.2 µs | – | **86%** · 350.9 µs | **97%** · 311.1 µs | **84%** · 358.1 µs | **64%** · 469.8 µs | **75%** · 401.3 µs | n/a | **81%** · 369.1 µs |
| gemv | lm_head | memory | **86%** · 5.49 ms | – | **93%** · 5.05 ms | **100%** · 4.70 ms | **78%** · 6.03 ms | **80%** · 5.90 ms | **83%** · 5.67 ms | n/a | **83%** · 5.68 ms |
| gemm | prefill | compute | **99%** · 4.68 ms | – | **96%** · 4.82 ms | **95%** · 4.87 ms | **100%** · 4.62 ms | – | – | n/a | – |
| q4_gemv | up | memory | **91%** · 92.5 µs | – | **1%** · 9.46 ms | **22%** · 386.6 µs | **27%** · 310.7 µs | – | – | n/a | – |
| q4_gemv | down | memory | **89%** · 94.9 µs | – | **1%** · 9.46 ms | **33%** · 252.9 µs | **66%** · 128.4 µs | – | – | n/a | – |
| q4_gemv | lm_head | memory | **85%** · 1.56 ms | – | **1%** · 144.34 ms | **23%** · 5.78 ms | **15%** · 8.61 ms | – | – | n/a | – |
| attention_decode | S1024 | memory | **69%** · 27.1 µs | – | **33%** · 57.8 µs | **29%** · 65.0 µs | **17%** · 111.1 µs | – | – | n/a | – |
| attention_decode | S8192 | memory | **89%** · 168.7 µs | – | **61%** · 248.1 µs | **59%** · 254.8 µs | **10%** · 1.55 ms | – | – | n/a | – |

#### Training kernels

| kernel | config | bound | mlx_ops | mlx_metal | torch_mps | torch_compile | tinygrad | triton_msl | tilelang | mojo | numba_metal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| softmax_bwd | train | memory | **32%** · 5.55 ms | **81%** · 2.22 ms | **53%** · 3.42 ms | **90%** · 2.01 ms | **47%** · 3.84 ms | **86%** · 2.08 ms | – | n/a | – |
| rmsnorm_bwd | train | memory | **79%** · 1.14 ms | **83%** · 1.09 ms | **6%** · 14.92 ms | **34%** · 2.66 ms | **17%** · 5.40 ms | **36%** · 2.53 ms | – | n/a | – |
| cross_entropy | V32k | memory | **53%** · 2.20 ms | **77%** · 1.52 ms | **19%** · 6.15 ms | **64%** · 1.83 ms | **27%** · 4.37 ms | **48%** · 2.43 ms | – | n/a | – |
| cross_entropy | V128k | memory | **50%** · 9.33 ms | **57%** · 8.29 ms | **20%** · 24.07 ms | **40%** · 11.62 ms | **24%** · 19.18 ms | **47%** · 10.06 ms | – | n/a | – |
| adamw_step | 16M | memory | **88%** · 4.79 ms | **99%** · 4.26 ms | **63%** · 6.65 ms | **84%** · 5.02 ms | **52%** · 8.01 ms | **90%** · 4.70 ms | – | n/a | – |
| linear_bwd | train | compute | **99%** · 2.65 ms | – | **100%** · 2.61 ms | **100%** · 2.63 ms | **75%** · 3.46 ms | – | – | n/a | – |
<!-- RESULTS:END -->

Full-size bar chart: [`results/apple-m4-2026-12-09-bars.png`](results/apple-m4-2026-12-09-bars.png).

### Backend status and honest notes

| backend | status | notes |
|---|---|---|
| `mlx_ops` | ✅ all 12 kernels | MLX 0.32.5 built-ins, `mx.fast.*`, `mx.compile`, autodiff for backward |
| `mlx_metal` (ours) | ✅ 7 kernels | hand-written Metal via `mx.fast.metal_kernel`: simdgroup reductions, float4/half4 loads, one 256-thread threadgroup per row; RMSNorm backward fuses the `dw` column reduction into the row kernel |
| `torch_mps` | ✅ all 12 | PyTorch 2.15 eager; q4 is naive dequantize-then-matmul (no fused kernel for this format) |
| `torch_compile` | ✅ all 12 | Inductor's MPS backend compiled every kernel correctly |
| `tinygrad` | ✅ all 12 | tinygrad 0.14.0, METAL device, `TinyJit` |
| `triton_msl` | ✅ 8 kernels | [mocusez/triton-metal](https://github.com/mocusez/triton-metal) port (Triton 3.9.0, cp312 wheel), runs `@triton.jit` on torch MPS tensors. Launch params tuned by a small sweep. [triton-msl](https://github.com/bledden/triton-msl) only ships its native wheel for Python 3.14: not tried yet |
| `tilelang` | ✅ 3 kernels | TileLang 0.1.16, `target="metal"`. Two issues found: `T.reduce_max`/`T.reduce_sum` have no Metal implementation (reductions hand-written instead), and the Metal path orders buffer arguments alphabetically while the torch adapter passes them positionally (parameters renamed to keep the orders equal; otherwise softmax silently wrote into its input) |
| `numba_metal` | ✅ 3 kernels | [eviking/numba-metal](https://github.com/eviking/numba-metal) @ 35d20ac. Two in-process patches: its startup check requires the offline `metal` compiler, which it doesn't use (runtime compile works); and its buffer allocator over-releases with pyobjc 13.1, which crashed the process. Each launch gets its own command buffer, hence ~36 µs/call |
| `mojo` | ❌ unavailable | Mojo 1.2.0 / modular 26.7.0 sees the M4 GPU but can't build kernels here: `Metal Compiler failed to compile metallib` / `xcrun: error: unable to find utility "metal"`. Needs full Xcode + `xcodebuild -downloadComponent MetalToolchain` |

## Kernels

Shapes from Llama-3.2-1B (D=2048, FFN=8192, 32 q-heads / 8 kv-heads, head_dim 64, vocab 128256). Each spec has a seeded input generator, an fp32 numpy reference, FLOP and minimal-byte counts, and tolerances ([`arena/kernels.py`](arena/kernels.py)).

| | kernel | configs |
|---|---|---|
| inference, fp16 | `rmsnorm`, `softmax` (fp32), `silu_mul` (SwiGLU) | decode (1 token), prefill (2048 tokens) |
| | `gemv` W@x | up 8192×2048, down 2048×8192, lm_head 128256×2048 |
| | `gemm` x@Wᵀ | 512×2048 · 8192×2048 |
| | `q4_gemv` (MLX affine 4-bit, group 64) | up, down, lm_head |
| | `attention_decode` (GQA 32/8, d=64) | S=1024, S=8192 |
| training, fp32 | `softmax_bwd` | 4096×4096 |
| | `rmsnorm_bwd` → dx, dw | 4096×2048 |
| | `cross_entropy` fused fwd+bwd → loss, dlogits | T=512, V=32000 and 128256 |
| | `adamw_step` (PyTorch formula, bias correction) | 16M params |
| | `linear_bwd` → dx, dW | 512×2048 · 2048×2048 |

## Methodology in one paragraph

Correctness first (allclose vs the numpy reference; failures get no time). Then 5 warm-up calls and 10 repetitions of `inner` calls queued back to back with one sync at the end (MLX: one graph evaluation). Per-call time **includes dispatch overhead on purpose**. Inputs rotate over up to 64 copies so small working sets can't hide in the system-level cache. `% of roofline = max(bytes/peak_bw, flops/peak_flops) / time`, where the ceilings are measured on the machine: bandwidth and matmul probes, raised to the best any correct benchmarked kernel achieved if that was higher. Details, and why each choice was made: [docs/methodology.md](docs/methodology.md).

## Run it

```bash
git clone <this repo> && cd metal-arena
scripts/run_all.sh            # venv, install, pytest, full benchmark, report
scripts/run_all.sh --large    # also lm_head / 128k-vocab configs (needs ~16 GB)
```

Or step by step:

```bash
python -m arena hw --measure                      # chip, GPU cores, memory, measured ceilings
python -m arena list                              # kernels and which backends are available
python -m arena run --quick                       # tiny configs, correctness only
python -m arena run --kernels rmsnorm_bwd,cross_entropy --backends mlx_ops,mlx_metal,torch_mps
python -m arena report results/<file>.json        # regenerate .md and .png
python -m arena report main.json --merge side.json  # merge a backend run from another venv
pytest -q
```

Optional backends install separately (see comments in `scripts/run_all.sh`): the Triton Metal port wheel, `tilelang`, and numba-metal from git. A backend that isn't installed reports itself as `unavailable` with the reason.

## Contribute results from your Mac

M1, M2, M3, M5, Pro, Max or Ultra: run `scripts/run_all.sh --large` and open a PR adding your `results/<chip>-<date>.json` / `.md` / `.png`. Different bandwidth-to-compute ratios change which kernels are memory-bound, so every chip adds information. New backends (another Triton port, Mojo with the Metal toolchain, ThunderMittens, ...) are welcome too: implement `available / supports / prepare / sync / to_numpy` in `arena/backends/`.

## Roadmap

1. **Arena** (this): kernel languages × inference + training kernels × roofline. More chips via PRs.
2. **Own kernels**: "Liger-Kernel for Apple Silicon": fused linear+cross-entropy, fused RMSNorm fwd/bwd, fused AdamW, attention backward; then q4 gemv and decode attention.
3. **Small trainer**: fine-tune/train a small model (e.g. Qwen3-0.6B or ~100M) end to end on one Mac with these kernels; compare step time and tokens/sec with MLX and PyTorch MPS.
4. **Multi-Mac**: data-parallel training over Thunderbolt (MLX distributed / JACCL), scaling efficiency.

Details: [ROADMAP.md](ROADMAP.md).

## License

MIT, © The metal-arena authors.

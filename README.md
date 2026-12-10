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

All numbers below come from [`results/apple-m4-2026-12-09.json`](results/apple-m4-2026-12-09.json). Each time is the **median of three full runs** (per-run files in [`results/repeat/`](results/repeat/)). Per row, the three runs' medians differ by 2.1% (median) and 128 of 141 rows are within 10%. Measured ceilings: **111 GB/s** DRAM bandwidth (Apple's datasheet: 120 GB/s), **3.72 TFLOP/s** fp16 and **3.31 TFLOP/s** fp32 matmul. These are results from **one machine** (a base M4 with 16 GB). Chips with more bandwidth per GPU core will shift some of them, so results from other Macs are welcome (see below).

1. **Training kernels sit further from the roofline than inference kernels.** Taking the best of MLX, PyTorch eager and `torch.compile` for each kernel, the median is 92% of roofline for inference (non-decode configs) and 80% for the memory-bound training kernels (softmax backward, RMSNorm backward, cross-entropy, AdamW). The framework you actually use matters more than the median suggests:
   - **PyTorch eager, RMSNorm backward: 8% of roofline** (10.9 ms: autograd's backward of `F.rms_norm` on a saved graph). Our fused Metal kernel: 84% (1.09 ms), **10× faster**. MLX's autodiff of `mx.fast.rms_norm` is close (80%). *(An earlier version of this README said 6% / 13.7×. That PyTorch row also timed the forward pass, unlike every other backend; a review caught it.)*
   - **MLX, softmax backward: 38%** (4.83 ms) vs 84–89% for our kernel, `torch.compile` and the Triton port.
   - **Cross-entropy (forward+backward) is the kernel where even the best implementation is furthest from the roofline:** no framework exceeds 66%, and at V=128k the best result is MLX's 59% (ours: 57%). PyTorch eager 19–20%, `torch.compile` 41–66%, the Triton port (Liger-style) 46–47%; our one-threadgroup-per-row kernel is best at V=32k (82%). A separate loss kernel has to read each `[T, V]` logits row twice (once for max/sum-exp, once for the gradient), so unless the row stays in cache it tops out near 67% of the read-once-write-once roofline. The real fix is to never write the logits at all (next item).
   - **AdamW:** PyTorch's own fused kernel (`torch._fused_adamw_`, what `AdamW(fused=True)` calls) reaches 64%. Our elementwise Metal kernel, `torch.compile`, the Triton port and MLX reach 88–91%.
2. **Fused linear + cross-entropy (Phase 2, first version) cuts peak memory at about the same speed:** 2.5–3.3× (ours) and 5–7× (Liger-style Triton) at T=8192. The saving is smaller (1.3–2×) at shorter sequences or bigger vocabularies, where the `[V, D]` `dW` buffer dominates. `linear_cross_entropy` takes the final hidden states `h[T, D]`, the LM-head weight `W[V, D]` and the targets, and returns the mean loss, `dh` and `dW`. The naive version writes the full `[T, V]` logits and their gradient. The fused versions process 256–512 tokens at a time, so only a slab of logits is ever live. At T=8192, D=2048, V=32k (fp32):

   | | peak extra memory | time | % of roofline |
   |---|---|---|---|
   | MLX, naive | 2,314 MiB | 1.33 s ⚠swap | 73% |
   | PyTorch eager, naive | 3,024 MiB | 1.13 s | 86% |
   | `torch.compile`, naive | not measured | 1.08 s | 90% |
   | **ours** (MLX matmuls + our CE kernel per chunk) | **908 MiB** | 1.22 s | 80% |
   | **Triton port, Liger-style** (dlogits written in place) | **442 MiB** | 1.11 s ⚠swap | 87% |

   The op is compute-bound (three `T×D×V` matmuls), so chunking costs little time. Our version keeps about twice Triton's memory because MLX can't update `dW` in place: each `addmm` allocates a new fp32 `[V, D]` buffer (250 MiB here) instead of reusing the old one. At V=128k the `dW` output alone is 0.98 GiB, so the saving shrinks: 2.95 GiB naive vs 2.34 GiB ours vs 1.49 GiB Triton. Building this found a real bug: with the gradient written over the logits, the Triton port's compiler assumes the two pointers don't alias and may move a load past those stores, which made the loss intermittently wrong by up to 9e-4. That was within the normal loss tolerance, so a dedicated regression test now checks it.
3. **4-bit inference is MLX's home turf.** `mx.quantized_matmul` runs MLX's q4 format at 88–92% of roofline. PyTorch has no fused kernel for it: dequantize-then-matmul is 1% eager (144 ms vs 1.45 ms for the LM head) and 22–34% compiled.
4. **Decode attention:** MLX's `scaled_dot_product_attention` reaches 70% (1k context) and 90% (8k context); PyTorch's SDPA with GQA reaches 33% and 61%.
5. **At batch 1, launch overhead is the whole story.** RMSNorm on one token moves 8 KB. Per call, with calls queued back to back: MLX 2.0 µs (ops share one graph evaluation), our Metal kernel 2.7 µs, PyTorch eager 3.9 µs, TileLang 5.5 µs, `torch.compile` 11.5 µs, Triton port 12.2 µs, numba-metal 41 µs, tinygrad 76 µs. A single isolated call (launch, then wait, with the GPU otherwise idle) takes 169–521 µs for this kernel across backends.
6. **The third-party languages are viable on Metal.** On the simple memory-bound kernels (prefill rmsnorm/softmax/SwiGLU, gemv), TileLang reaches 75–86% of roofline and numba-metal 80–86% with straightforward one-threadgroup-per-row code; the Triton port reaches 56–91% and tinygrad 41–88%. The rough edges are in the tooling: TileLang's `T.reduce_*` has no Metal lowering yet, the Triton port is very sensitive to `num_warps` (its default made loop-heavy kernels up to 10× slower), and numba-metal needed two in-process fixes to run on this machine (see below).
7. **Our hand-written Metal kernels** ([`arena/backends/mlx_metal.py`](arena/backends/mlx_metal.py)) are within 2 points of MLX on prefill-size inference ops but behind on one-token softmax (81% vs 91%). On training they lead on RMSNorm backward (84%) and cross-entropy at V=32k (82%), tie on AdamW (91% vs 88–90%), and trail on softmax backward (84% vs the Triton port's 89%) and cross-entropy at V=128k (57% vs MLX's 59%).
8. **Measuring on a 16 GB machine needs care.** An early version queued all warm-up calls into one MLX graph. For the naive `linear_cross_entropy` that is 5 × 3 GB at once, and the machine swapped: the same row measured anywhere from 1.4 to 49 s. Warm-up now runs one synchronized round at a time, and a row is flagged **⚠swap** if the machine swapped more than 64 MiB out while it was being timed. Six rows are flagged, all in the largest configs (the flag was recorded in one of the three full runs and in the Triton re-runs).

**Next:** a single Metal kernel for fused linear + cross-entropy that computes logits tiles with simdgroup matrix ops and never writes them to memory, bf16 variants of the training kernels, then attention backward. See [ROADMAP.md](ROADMAP.md).

## Results

Cell = **% of roofline** · median time per call. Higher is better; 100 = the measured hardware ceiling. A backend that fails the correctness check gets no time. `–` = not implemented for that backend. The training section ends with a peak-memory table.

<!-- RESULTS:START (generated from results/apple-m4-2026-12-09.md by scripts/update_readme.py) -->
Machine: Apple M4 (10-core GPU, 16.0 GB), macOS 27.2.1

Packages: python 3.12.13, numpy 2.5.5, mlx 0.32.5, torch 2.15.0, matplotlib 3.11.2, tinygrad 0.14.0, triton 3.9.0+gitfaeadbc2, tilelang 0.1.16, numba 0.67.0, numba-metal 0.1.0.dev0. Run: 2026-12-09T20:22:12.

Each time is the **median of 3 full runs** (per row, the run with the middle median). Spread of the per-run medians (max/min − 1): median 2.1%, 104/141 rows within 5%, max 36%. Run timestamps: 2026-12-09T20:22:12, 2026-12-09T20:35:01, 2026-12-09T20:48:04.

Measured ceilings: **111 GB/s** DRAM bandwidth (Apple's published figure: 120 GB/s), **3.72 TFLOP/s** fp16 matmul, **3.31 TFLOP/s** fp32 matmul.

Cell = **% of roofline** · median time per call (higher % is better; 100% = at the measured hardware limit). `✗ wrong` = failed correctness (no time shown), `–` = not implemented, `n/a` = backend unavailable, `⚠ceiling suspect` = above 100% of the measured ceiling, `⚠non-linear` = extra queued calls cost less than half the average call (possible deduplication or caching), `⚠swap` = the machine swapped > 64 MiB out while this row was timed (memory pressure; time unreliable).

#### Inference kernels

| kernel | config | bound | mlx_ops | mlx_metal | torch_mps | torch_compile | tinygrad | triton_msl | tilelang | mojo | numba_metal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rmsnorm | decode | memory | **5%** · 2.0 µs | **4%** · 2.7 µs | **3%** · 3.9 µs | **1%** · 11.5 µs | **0%** · 76.4 µs | **1%** · 12.2 µs | **2%** · 5.5 µs | n/a | **0%** · 41.3 µs |
| rmsnorm | prefill | memory | **88%** · 172.8 µs | **87%** · 173.5 µs | **89%** · 169.9 µs | **83%** · 183.4 µs | **56%** · 272.6 µs | **56%** · 269.9 µs | **84%** · 180.5 µs | n/a | **80%** · 190.4 µs |
| softmax | decode | memory | **91%** · 10.4 µs | **81%** · 11.7 µs | **66%** · 14.3 µs | **52%** · 18.4 µs | **14%** · 68.3 µs | **41%** · 23.2 µs | **48%** · 19.6 µs | n/a | **30%** · 31.7 µs |
| softmax | prefill | memory | **89%** · 1.36 ms | **88%** · 1.38 ms | **88%** · 1.37 ms | **91%** · 1.34 ms | **41%** · 2.97 ms | **89%** · 1.36 ms | **86%** · 1.40 ms | n/a | **86%** · 1.40 ms |
| silu_mul | decode | memory | **17%** · 2.6 µs | **16%** · 2.8 µs | **10%** · 4.4 µs | **4%** · 10.9 µs | **1%** · 81.5 µs | **5%** · 8.2 µs | – | n/a | – |
| silu_mul | prefill | memory | **90%** · 1.01 ms | **88%** · 1.03 ms | **55%** · 1.67 ms | **91%** · 995.8 µs | **88%** · 1.04 ms | **91%** · 999.9 µs | – | n/a | – |
| gemv | up | memory | **88%** · 346.2 µs | – | **84%** · 360.9 µs | **100%** · 304.0 µs | **80%** · 379.0 µs | **75%** · 403.7 µs | **80%** · 378.5 µs | n/a | **83%** · 365.6 µs |
| gemv | down | memory | **88%** · 344.1 µs | – | **86%** · 354.3 µs | **98%** · 310.8 µs | **84%** · 359.8 µs | **64%** · 475.8 µs | **75%** · 404.1 µs | n/a | **82%** · 371.8 µs |
| gemv | lm_head | memory | **87%** · 5.46 ms | – | **92%** · 5.16 ms | **100%** · 4.75 ms | **78%** · 6.12 ms | **81%** · 5.87 ms | **82%** · 5.80 ms | n/a | **83%** · 5.75 ms |
| gemm | prefill | compute | **100%** · 4.64 ms | – | **95%** · 4.85 ms | **95%** · 4.87 ms | **100%** · 4.62 ms | – | – | n/a | – |
| q4_gemv | up | memory | **92%** · 93.3 µs | – | **1%** · 9.48 ms | **22%** · 383.0 µs | **27%** · 317.3 µs | – | – | n/a | – |
| q4_gemv | down | memory | **88%** · 97.0 µs | – | **1%** · 9.47 ms | **34%** · 253.4 µs | **66%** · 128.9 µs | – | – | n/a | – |
| q4_gemv | lm_head | memory | **92%** · 1.45 ms | – | **1%** · 144.49 ms | **23%** · 5.79 ms | **16%** · 8.61 ms | – | – | n/a | – |
| attention_decode | S1024 | memory | **70%** · 27.2 µs | – | **33%** · 58.0 µs | **29%** · 65.6 µs | **17%** · 109.3 µs | – | – | n/a | – |
| attention_decode | S8192 | memory | **90%** · 168.9 µs | – | **61%** · 248.1 µs | **59%** · 258.0 µs | **10%** · 1.53 ms | – | – | n/a | – |

#### Training kernels

| kernel | config | bound | mlx_ops | mlx_metal | torch_mps | torch_compile | tinygrad | triton_msl | tilelang | mojo | numba_metal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| softmax_bwd | train | memory | **38%** · 4.83 ms | **84%** · 2.16 ms | **53%** · 3.41 ms | **86%** · 2.12 ms | **47%** · 3.88 ms | **89%** · 2.04 ms | – | n/a | – |
| rmsnorm_bwd | train | memory | **80%** · 1.14 ms | **84%** · 1.09 ms | **8%** · 10.88 ms | **34%** · 2.64 ms | **16%** · 5.68 ms | **36%** · 2.52 ms | – | n/a | – |
| cross_entropy | V32k | memory | **59%** · 1.99 ms | **82%** · 1.45 ms | **20%** · 5.93 ms | **66%** · 1.79 ms | **27%** · 4.37 ms | **47%** · 2.52 ms | – | n/a | – |
| cross_entropy | V128k | memory | **59%** · 8.04 ms | **57%** · 8.34 ms | **19%** · 25.28 ms ⚠swap | **41%** · 11.57 ms | **25%** · 19.30 ms | **46%** · 10.38 ms | – | n/a | – |
| adamw_step | 16M | memory | **88%** · 4.85 ms | **91%** · 4.67 ms | **64%** · 6.66 ms | **90%** · 4.71 ms | **53%** · 8.02 ms | **90%** · 4.73 ms | – | n/a | – |
| linear_bwd | train | compute | **99%** · 2.62 ms | – | **100%** · 2.60 ms | **99%** · 2.62 ms | **76%** · 3.43 ms | – | – | n/a | – |
| linear_cross_entropy | V32k | compute | **81%** · 302.01 ms | **82%** · 297.21 ms | **86%** · 282.55 ms | **91%** · 266.79 ms | **35%** · 696.57 ms | **89%** · 273.04 ms | – | n/a | – |
| linear_cross_entropy | T8k_V32k | compute | **73%** · 1331.00 ms ⚠swap | **80%** · 1216.36 ms | **86%** · 1131.39 ms | **90%** · 1080.19 ms | **27%** · 3645.01 ms ⚠swap | **87%** · 1114.87 ms ⚠swap | – | n/a | – |
| linear_cross_entropy | V128k | compute | **70%** · 1387.85 ms | **75%** · 1302.36 ms | **81%** · 1202.12 ms | **85%** · 1150.64 ms ⚠swap | **22%** · 4382.23 ms ⚠swap | **68%** · 1439.08 ms | – | n/a | – |

#### Peak extra device memory per call (training kernels)

Device memory one call needs on top of its inputs, outputs included (MiB; lower is better). `–` = not measured for this backend (torch.compile, tinygrad) or not implemented. Method: [docs/methodology.md](docs/methodology.md#peak-memory).

| kernel | config | mlx_ops | mlx_metal | torch_mps | torch_compile | tinygrad | triton_msl | tilelang | mojo | numba_metal |
|---|---|---|---|---|---|---|---|---|---|---|
| softmax_bwd | train | 128 | 64 | 64 | – | – | 64 | – | – | – |
| rmsnorm_bwd | train | 36 | 33 | 160 | – | – | 64 | – | – | – |
| cross_entropy | V32k | 63 | 63 | 189 | – | – | 63 | – | – | – |
| cross_entropy | V128k | 251 | 251 | 756 | – | – | 252 | – | – | – |
| adamw_step | 16M | 192 | 192 | 0 | – | – | 192 | – | – | – |
| linear_bwd | train | 20 | – | 20 | – | – | – | – | – | – |
| linear_cross_entropy | V32k | 766 | 602 | 772 | – | – | 394 | – | – | – |
| linear_cross_entropy | T8k_V32k | 2,314 | 908 | 3,024 | – | – | 442 | – | – | – |
| linear_cross_entropy | V128k | 3,022 | 2,392 | 3,040 | – | – | 1,528 | – | – | – |

Notes:
- `mlx_metal` / `linear_cross_entropy`: fused: chunks of FLCE_CHUNK tokens; MLX matmuls + our CE kernel per chunk; only a [chunk, V] slab of logits is ever live
- `mlx_ops` / `cross_entropy`: mx.value_and_grad (fwd+bwd)
- `mlx_ops` / `linear_cross_entropy`: naive: mx.value_and_grad of CE(h @ W.T), full [T, V] logits
- `mlx_ops` / `rmsnorm_bwd`: mx.vjp of mx.fast.rms_norm (forward output unused, so lazily never computed)
- `numba_metal` / `gemv`: 8 rows x 32 lanes per threadgroup, scalar fp16 loads
- `numba_metal` / `rmsnorm`: one 256-thread threadgroup per row, shared-memory tree reduction
- `numba_metal` / `softmax`: one 256-thread threadgroup per row, shared-memory tree reduction
- `tilelang` / `gemv`: 8 rows x 32 lanes per threadgroup, scalar fp16 loads
- `tilelang` / `rmsnorm`: hand-written threadgroup tree reduction (tl.reduce has no Metal impl)
- `tilelang` / `softmax`: hand-written threadgroup tree reduction (tl.reduce has no Metal impl)
- `tinygrad` / `cross_entropy`: tinygrad autograd (fwd+bwd)
- `tinygrad` / `q4_gemv`: naive: dequantize then matmul (tinygrad fuses what it can)
- `tinygrad` / `rmsnorm_bwd`: tinygrad Tensor.gradient (lazy; forward output itself not realized)
- `torch_compile` / `adamw_step`: compiled reference formula (functional)
- `torch_compile` / `linear_cross_entropy`: compiled naive version (Inductor may fuse the CE part; logits still materialized)
- `torch_compile` / `q4_gemv`: naive: dequantize then matmul, compiled
- `torch_compile` / `rmsnorm_bwd`: compiled torch.func.vjp; the unused forward output is dead code
- `torch_mps` / `adamw_step`: torch._fused_adamw_ (what AdamW(fused=True) calls)
- `torch_mps` / `cross_entropy`: torch.func.vjp of F.cross_entropy (fwd+bwd)
- `torch_mps` / `linear_cross_entropy`: naive: torch.func.vjp of F.cross_entropy(F.linear(h, W)), full [T, V] logits
- `torch_mps` / `q4_gemv`: naive: dequantize then matmul (no fused kernel for this format)
- `torch_mps` / `rmsnorm_bwd`: autograd backward of F.rms_norm on a saved graph (backward only)
- `triton_msl` / `cross_entropy`: Liger-style: online max/sum-exp, then gradient pass (256-wide blocks)
- `triton_msl` / `gemv`: BN=32 rows x BK=128 tile per program, fp32 accumulate
- `triton_msl` / `linear_cross_entropy`: Liger-style fused: chunks of FLCE_CHUNK tokens; torch matmuls + Triton CE kernel writing dlogits in place over the logits chunk
- `triton_msl` / `rmsnorm`: one program per row, whole row in one block
- `triton_msl` / `rmsnorm_bwd`: Liger-style row kernel + dw partials (1 row/program was fastest here)
- `triton_msl` / `softmax`: one program per row, whole row in one block

Unavailable backends:
- `mojo`: Mojo 1.2.0 / modular 26.7.0 cannot build Apple-GPU kernels here: 'error: Metal Compiler failed to compile metallib' / 'xcrun: error: unable to find utility "metal", not a developer tool or in PATH'. Needs full Xcode + `xcodebuild -downloadComponent MetalToolchain` (only Command Line Tools installed).

Backends: `mlx_ops` = MLX built-in ops; `mlx_metal` = Ours: hand-written Metal (mx.fast.metal_kernel); `torch_mps` = PyTorch eager (MPS); `torch_compile` = torch.compile (Inductor, MPS); `tinygrad` = tinygrad (METAL, TinyJit); `triton_msl` = Triton (Metal port: mocusez/triton-metal); `tilelang` = TileLang (Metal target, torch MPS tensors); `mojo` = Mojo (Apple GPU via DeviceContext); `numba_metal` = numba-metal (Numba-style @metal.jit kernels).
<!-- RESULTS:END -->

Full-size bar chart: [`results/apple-m4-2026-12-09-bars.png`](results/apple-m4-2026-12-09-bars.png).

### Backend status and honest notes

| backend | status | notes |
|---|---|---|
| `mlx_ops` | ✅ all 13 kernels | MLX 0.32.5 built-ins, `mx.fast.*`, `mx.compile`, autodiff for backward |
| `mlx_metal` (ours) | ✅ 8 kernels | hand-written Metal via `mx.fast.metal_kernel`: simdgroup reductions, float4/half4 loads, one 256-thread threadgroup per row; RMSNorm backward fuses the `dw` column reduction into the row kernel; `linear_cross_entropy` = MLX matmuls + our CE kernel, 256 tokens per chunk |
| `torch_mps` | ✅ all 13 | PyTorch 2.15 eager; q4 is naive dequantize-then-matmul (no fused kernel for this format) |
| `torch_compile` | ✅ all 13 | Inductor's MPS backend compiled every kernel correctly |
| `tinygrad` | ✅ all 13 | tinygrad 0.14.0, METAL device, `TinyJit` |
| `triton_msl` | ✅ 9 kernels | [mocusez/triton-metal](https://github.com/mocusez/triton-metal) port (Triton 3.9.0, cp312 wheel), runs `@triton.jit` on torch MPS tensors. Launch params tuned by a small sweep. [triton-msl](https://github.com/bledden/triton-msl) only ships its native wheel for Python 3.14: not tried yet |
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
| | `linear_cross_entropy` (LM head + CE, fwd+bwd) → loss, dh, dW | D=2048: T=2048 / V=32000, T=8192 / V=32000, T=2048 / V=128256 |

## Methodology in one paragraph

Correctness first (allclose vs the numpy reference; failures get no time). Then 5 warm-up rounds (each synchronized) and 10 repetitions of `inner` calls queued back to back with one sync at the end (MLX: one graph evaluation). Per-call time **includes dispatch overhead on purpose**. Inputs rotate over up to 64 copies so small working sets can't hide in the system-level cache. `% of roofline = max(bytes/peak_bw, flops/peak_flops) / time`, where the ceilings are measured on the machine: bandwidth and matmul probes, raised to the best any correct benchmarked kernel achieved if that was higher. We also record each call's peak extra device memory, flag rows during which the machine swapped, and publish the per-row median of three full runs. Details, and why each choice was made: [docs/methodology.md](docs/methodology.md).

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
python -m arena combine run1.json run2.json run3.json --out results/<chip>-<date>.json  # per-row median of repeated runs
python scripts/repeatability.py run*.json         # spread between repeated runs
python scripts/update_readme.py results/<file>.md   # paste a results table into this README
pytest -q
```

Optional backends install separately (see comments in `scripts/run_all.sh`): the Triton Metal port wheel, `tilelang`, and numba-metal from git. A backend that isn't installed reports itself as `unavailable` with the reason.

## Contribute results from your Mac

M1, M2, M3, M5, Pro, Max or Ultra: run `scripts/run_all.sh --large` and open a PR adding your `results/<chip>-<date>.json` / `.md` / `.png`. Different bandwidth-to-compute ratios change which kernels are memory-bound, so every chip adds information. New backends (another Triton port, Mojo with the Metal toolchain, ThunderMittens, ...) are welcome too: implement `available / supports / prepare / sync / to_numpy` in `arena/backends/`.

## Roadmap

1. **Arena** (this): kernel languages × inference + training kernels × roofline. Results from other chips (M1–M5, Pro/Max/Ultra) via PRs.
2. **Own kernels**: "Liger-Kernel for Apple Silicon". Next: a single Metal kernel for fused linear + cross-entropy that never writes the logits, then bf16 training kernels, fused RMSNorm/AdamW, attention backward.
3. **"Fits in 16 GB" demo**: fine-tune a small model (e.g. Qwen3-0.6B) or train a ~100M model on a 16 GB Mac where the naive MLX/PyTorch path runs out of memory or swaps and ours fits; tokens/sec, peak memory and loss curves vs the naive baseline.
- *Stretch, contributions welcome:* multi-Mac data-parallel training (MLX distributed). Not planned work: this project runs on one Mac.

Details: [ROADMAP.md](ROADMAP.md).

## License

MIT, © The metal-arena authors.

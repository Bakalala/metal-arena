# metal-arena

**Every way to write a GPU kernel on a Mac, measured against the hardware limit, for inference *and* training.**

Model-level leaderboards compare engines (llama.cpp vs MLX tokens/sec). Nobody compares the *kernel languages* head to head on Apple Silicon: if you write the same RMSNorm, softmax, cross-entropy or AdamW step in MLX, PyTorch, `torch.compile`, tinygrad, Triton, TileLang, numba-metal or raw Metal, which one is fastest, and how close does it get to what the chip can actually do?

metal-arena answers that kernel by kernel, for the ops that dominate **small-model inference and training** (Llama-3.2-1B shapes), and scores every result as a **% of this machine's measured roofline**, not just against the other backends. Training kernels (backward passes, fused loss, optimizer step) get equal weight. Almost nobody benchmarks those on a Mac.

**Where this is going: making training on a Mac good.** The arena shows inference already running close to the hardware limit, while training kernels leave large gaps in both speed and memory (below). The target is a full fine-tune of a ~0.5B-parameter model on a 16 GB M4: tokens/sec, peak memory and the longest sequence that fits, against plain MLX, with every change measured before and after. Later: SSD offload of optimizer state, then several Macs. See [docs/training-plan.md](docs/training-plan.md).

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

All numbers below come from [`results/apple-m4-2026-12-09.json`](results/apple-m4-2026-12-09.json). Each time is the **median of three full runs** on a quiet machine (per-run files in [`results/repeat/`](results/repeat/)). Per row, the three runs' medians differ by 1.2% (median), and 138 of 147 rows are within 10%. Measured ceilings: **111 GB/s** DRAM bandwidth (Apple's datasheet: 120 GB/s), **3.72 TFLOP/s** fp16 and **3.30 TFLOP/s** fp32 matmul. These are results from **one machine** (a base M4 with 16 GB). Chips with more bandwidth per GPU core will shift some of them, so results from other Macs are welcome (see below).

1. **Training kernels sit further from the roofline than inference kernels.** Taking the best of MLX, PyTorch eager and `torch.compile` for each kernel, the median is 91% of roofline for inference (non-decode configs) and 80% for the memory-bound training kernels (softmax backward, RMSNorm backward, cross-entropy, AdamW). The framework you actually use matters more than the median suggests:
   - **PyTorch eager, RMSNorm backward: 8% of roofline** (10.8 ms: autograd's backward of `F.rms_norm` on a saved graph). Our fused Metal kernel: 83% (1.09 ms), **10× faster**. MLX's autodiff of `mx.fast.rms_norm` is close (80%). *(An earlier version of this README said 6% / 13.7×. That PyTorch row also timed the forward pass, unlike every other backend; a review caught it.)*
   - **MLX, softmax backward: 38%** (4.77 ms) vs 85–90% for our kernel, `torch.compile`, the Triton port and Mojo.
   - **Cross-entropy (forward+backward) is the kernel where even the best implementation is furthest from the roofline:** no framework exceeds 66%, and at V=128k the best result is MLX's 59% (ours: 57%). PyTorch eager 20%, `torch.compile` 41–66%, the Triton port (Liger-style) 45–47%, Mojo 41–57%; our one-threadgroup-per-row kernel is best at V=32k (82%). A separate loss kernel has to read each `[T, V]` logits row twice (once for max/sum-exp, once for the gradient), so unless the row stays in cache it tops out near 67% of the read-once-write-once roofline. The real fix is to never write the logits at all (next item).
   - **AdamW:** PyTorch's own fused kernel (`torch._fused_adamw_`, what `AdamW(fused=True)` calls) reaches 64%. Our elementwise Metal kernel reaches 99%; `torch.compile` and the Triton port 90–91%; MLX and Mojo 86%.
2. **Fused linear + cross-entropy (Phase 2) cuts peak memory 6–8× at the same speed as our first version.** At T=8192 it uses less memory than the Liger-style Triton port, but runs 12% slower. `linear_cross_entropy` takes the final hidden states `h[T, D]`, the LM-head weight `W[V, D]` and the targets, and returns the mean loss, `dh` and `dW`. The naive versions write the full `[T, V]` logits and their gradient. The fused versions process 256–512 tokens at a time, so only a slab of logits is ever live. At T=8192, D=2048, V=32k (fp32):

   | | peak extra memory | time | % of roofline |
   |---|---|---|---|
   | MLX, naive | 2,314 MiB | 1.29 s | 76% |
   | PyTorch eager, naive | 3,024 MiB | 1.14 s | 86% |
   | `torch.compile`, naive | not measured | 1.07 s ⚠swap | 91% |
   | ours, first version (chunked; [cd1e30c](https://github.com/Bakalala/metal-arena/blob/cd1e30c/results/apple-m4-2026-12-09.json)) | 908 MiB | 1.21 s | 81% |
   | **ours, in place** | **379 MiB** | 1.21 s | 80% |
   | Triton port, Liger-style (dlogits written in place) | 442 MiB | 1.09 s | 90% |

   The floor is the outputs themselves: `dW` + `dh` = 314 MiB here. The first version kept about 2.9× that, because MLX never updates an array in place: every `dW += g^T h` (`mx.addmm`, compiled or not) allocated a new 250 MiB `[V, D]` buffer, and `mx.fast.metal_kernel` has no in-place outputs. The in-place version gets around that with two of our kernels that write into an *input* buffer. The cross-entropy kernel writes the gradient over the logits slab. A simdgroup-matrix kernel adds `g^T h` straight into `dW` at 2.8 TFLOP/s, against 2.9 for MLX's `addmm` ([`scripts/gemm_tn_bench.py`](scripts/gemm_tn_bench.py)). That leaves the outputs plus one 31 MiB logits slab and small temporaries: 65 MiB above the floor. Writing a single kernel that never writes the logits at all would save only that slab, so it is no longer the priority. The rest of the gap to the Triton port is time, and it is in the matmuls: the Triton port uses PyTorch's MPS matmuls, and naive PyTorch is also faster than naive MLX (1.14 vs 1.29 s). At V=128k the `dW` output alone is 0.98 GiB: 2.95–2.97 GiB naive vs 1.24 GiB ours vs 1.49 GiB Triton, at the same speed as Triton (1.38 vs 1.39 s). At T=2048, V=32k: 0.75 GiB naive vs 0.32 GiB ours vs 0.38 GiB Triton, with ours 10% slower (302 vs 275 ms).

   Going around MLX's functional model needs care, and building this found two ordering bugs:
   - MLX runs the kernels of one command buffer concurrently. It only puts a barrier before a kernel that reads a buffer an earlier kernel *declared* as an output. Our CE kernel writes the logits buffer without declaring it, so the `dh` matmul read stale logits, and `mx.depends` doesn't add a barrier. The fix is an explicit sync after the CE kernel (two syncs per chunk).
   - The Triton port's compiler assumes pointers don't alias. With the gradient written over the logits, it may move a load past those stores, and that made the loss intermittently wrong by up to 9e-4. The error was within the normal loss tolerance, so dedicated regression tests now check both bugs.
3. **4-bit inference is MLX's home turf.** `mx.quantized_matmul` runs MLX's q4 format at 88–91% of roofline. PyTorch has no fused kernel for it: dequantize-then-matmul is 1% eager (144 ms vs 1.46 ms for the LM head) and 22–33% compiled.
4. **Decode attention:** MLX's `scaled_dot_product_attention` reaches 69% (1k context) and 90% (8k context); PyTorch's SDPA with GQA reaches 33% and 61%.
5. **At batch 1, launch overhead is the whole story.** RMSNorm on one token moves 8 KB. Per call, with calls queued back to back: MLX 2.0 µs (ops share one graph evaluation), our Metal kernel 2.8 µs, PyTorch eager 3.9 µs, TileLang 5.4 µs, `torch.compile` 11.4 µs, Triton port 11.9 µs, numba-metal 42 µs, tinygrad 78 µs. A single isolated call (launch, then wait, with the GPU otherwise idle) takes 191–530 µs for this kernel across backends.
6. **The third-party languages are viable on Metal.** On the simple memory-bound kernels (prefill rmsnorm/softmax/SwiGLU, gemv), TileLang reaches 75–86% of roofline and numba-metal 79–85% with straightforward one-threadgroup-per-row code; the Triton port reaches 56–90% and tinygrad 41–88%. The rough edges are in the tooling: TileLang's `T.reduce_*` has no Metal lowering yet, the Triton port is very sensitive to `num_warps` (its default made loop-heavy kernels up to 10× slower), and numba-metal needed two in-process fixes to run on this machine (see below).
7. **Mojo works on the Apple GPU once full Xcode and its Metal toolchain are installed.** Without them, every GPU kernel build failed: Mojo links kernels into a `.metallib` with Apple's offline Metal compiler. Four fp32 kernels, written as plain one-threadgroup-per-row loops with Mojo's `block.sum`/`block.max` and called from Python through a Mojo extension module: softmax 86% (prefill), softmax backward 85%, AdamW 86%, cross-entropy 57% (V=32k) / 41% (V=128k). The Python → Mojo call costs about 29 µs per one-token softmax, in numba-metal's range.
8. **Our hand-written Metal kernels** ([`arena/backends/mlx_metal.py`](arena/backends/mlx_metal.py)) are within 3 points of MLX on prefill-size inference ops but behind on one-token softmax (81% vs 88%). On training they lead on RMSNorm backward (83%), cross-entropy at V=32k (82%) and AdamW (99%), and trail on softmax backward (85% vs 90% for `torch.compile` and the Triton port) and cross-entropy at V=128k (57% vs MLX's 59%).
9. **Measuring on a 16 GB machine needs care.** An early version queued all warm-up calls into one MLX graph. For the naive `linear_cross_entropy` that is 5 × 3 GB at once, and the machine swapped: the same row measured anywhere from 1.4 to 49 s. Warm-up now runs one synchronized round at a time, the harness drops its host-side reference outputs before timing, other apps (Docker's VM, browser) were closed, and a row is flagged **⚠swap** if the machine swapped more than 64 MiB out while it was being timed in any of the three runs. Nine rows are flagged: seven of the large `linear_cross_entropy` rows (up to 3 GB per call) and two Mojo rows just over the threshold (64–67 MiB).

## Training on a 16 GB M4 (Phase 2, in progress)

Model: Qwen3-0.6B shapes (598.9M params), batch 1, bf16, mlx 0.32.5 / mlx-lm 0.32.2. Full numbers: [docs/training-plan.md](docs/training-plan.md) and [results/train/summary.md](results/train/summary.md). Medians of 3 runs.

1. **Stock mlx-lm fits a full fine-tune up to 2,048 tokens (650 tok/s, 8.28 GiB) and LoRA up to 4,096 (803 tok/s).** The next length runs out of memory. Gradient checkpointing (built in) plus mlx-lm's open chunked-loss PR #1983 stretches LoRA to 8,192 tokens and runs 16,384 with some swapping.
2. **PyTorch MPS + Hugging Face is 1.7–1.8× slower** (LoRA at 512 tokens: 702 vs 1,216 tok/s). Its full fine-tune runs out of memory at 2,048 tokens, and LoRA at 2,048 swapped 38.6 GiB (58 tok/s, 1 run).
3. **Attention is the one part far from the hardware.** The MLP runs at 87% of the bf16 matmul peak and the LM head plus loss at 83%. Attention runs at 55%, because MLX's attention backward reaches only 1.7–2.2 TFLOP/s against 2.8–3.2 for its forward.
4. **Our attention** ([`arena/attention.py`](arena/attention.py)): Metal kernels for the forward (writing the logsumexp) and a single-pass FlashAttention-2-style backward with atomic dQ adds. It's 1.66× / 1.39× / 1.19× / 1.13× faster than MLX's fwd+bwd at 1k / 2k / 4k / 8k tokens, and 1.41× / 1.33× / 1.21× / 1.14× faster than MLX with its backward block size tuned per length. In a same-session interleaved A/B of the whole training step: **+7.5–9.4% tokens/sec at 1–2k tokens**, +4.7% at 4k, +1.9% at 8k, and slightly less peak memory. A first two-kernel version gave +5–7%.
5. **Our cut cross-entropy** ([`arena/cce.py`](arena/cce.py)): Metal kernels in the style of Apple's CCE paper. The [T, V] logits never exist, so head + loss memory at 8k drops from 2.32 GiB to 0.08 GiB. With gradient checkpointing, **the longest sequence that fits doubles:**
   - full fine-tune 4,096 → **8,192 tokens** (5.17 GiB peak, no swap; stock swaps at 8.98 GiB);
   - LoRA 8,192 → **16,384 tokens** (4.49 GiB; stock 11.89 GiB and swapping).

   Cost: 6–25% tokens/sec, smaller at longer lengths; the kernels are not tuned yet.

   With our attention as well, **a full fine-tune trains on 16,384-token sequences** (199 tok/s, 6.02 GiB peak, no swap; a short 1 + 2-step run), 4× stock's limit.
6. **Not every fused kernel helps.** Our fused linear + cross-entropy wins in isolation but loses inside a training step at these shapes. It can't run under `mx.compile`, and with a 152k vocabulary its extra `[V, D]` buffers cost as much as the logits they save.

## Results

Cell = **% of roofline** · median time per call. Higher is better; 100 = the measured hardware ceiling. A backend that fails the correctness check gets no time. `–` = not implemented for that backend. The training section ends with a peak-memory table.

<!-- RESULTS:START (generated from results/apple-m4-2026-12-09.md by scripts/update_readme.py) -->
Machine: Apple M4 (10-core GPU, 16.0 GB), macOS 27.2.1

Packages: python 3.12.13, numpy 2.5.5, mlx 0.32.5, torch 2.15.0, matplotlib 3.11.2, tinygrad 0.14.0, triton 3.9.0+gitfaeadbc2, tilelang 0.1.16, numba 0.67.0, numba-metal 0.1.0.dev0, mojo 1.2.0, modular 26.7.0. Run: 2026-12-09T22:17:14.

Each time is the **median of 3 full runs** (per row, the run with the middle median). Spread of the per-run medians (max/min − 1): median 1.2%, 123/147 rows within 5%, max 36%. Run timestamps: 2026-12-09T22:17:14, 2026-12-09T22:29:56, 2026-12-09T22:42:46.

Measured ceilings: **111 GB/s** DRAM bandwidth (Apple's published figure: 120 GB/s), **3.72 TFLOP/s** fp16 matmul, **3.30 TFLOP/s** fp32 matmul.

Cell = **% of roofline** · median time per call (higher % is better; 100% = at the measured hardware limit). `✗ wrong` = failed correctness (no time shown), `–` = not implemented, `n/a` = backend unavailable, `⚠ceiling suspect` = above 100% of the measured ceiling, `⚠non-linear` = extra queued calls cost less than half the average call (possible deduplication or caching), `⚠swap` = the machine swapped > 64 MiB out while this row was timed (memory pressure; time unreliable).

#### Inference kernels

| kernel | config | bound | mlx_ops | mlx_metal | torch_mps | torch_compile | tinygrad | triton_msl | tilelang | mojo | numba_metal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rmsnorm | decode | memory | **5%** · 2.0 µs | **4%** · 2.8 µs | **3%** · 3.9 µs | **1%** · 11.4 µs | **0%** · 77.6 µs | **1%** · 11.9 µs | **2%** · 5.4 µs | – | **0%** · 41.9 µs |
| rmsnorm | prefill | memory | **90%** · 168.2 µs | **88%** · 170.7 µs | **89%** · 169.6 µs | **83%** · 180.8 µs | **57%** · 263.5 µs | **56%** · 269.5 µs | **84%** · 180.2 µs | – | **79%** · 189.9 µs |
| softmax | decode | memory | **88%** · 10.7 µs | **81%** · 11.6 µs | **63%** · 14.8 µs | **51%** · 18.6 µs | **14%** · 69.2 µs | **41%** · 23.1 µs | **47%** · 19.8 µs | **32%** · 29.4 µs | **29%** · 31.9 µs |
| softmax | prefill | memory | **89%** · 1.35 ms | **87%** · 1.39 ms | **88%** · 1.37 ms | **91%** · 1.32 ms | **40%** · 2.98 ms | **88%** · 1.38 ms | **86%** · 1.40 ms | **86%** · 1.41 ms ⚠swap | **85%** · 1.42 ms |
| silu_mul | decode | memory | **17%** · 2.6 µs | **15%** · 2.9 µs | **10%** · 4.4 µs | **4%** · 10.8 µs | **1%** · 84.7 µs | **6%** · 8.0 µs | – | – | – |
| silu_mul | prefill | memory | **89%** · 1.01 ms | **88%** · 1.02 ms | **54%** · 1.66 ms | **91%** · 995.3 µs | **88%** · 1.03 ms | **90%** · 1.00 ms | – | – | – |
| gemv | up | memory | **87%** · 345.0 µs | – | **87%** · 347.4 µs | **99%** · 305.0 µs | **80%** · 377.7 µs | **75%** · 401.0 µs | **80%** · 377.4 µs | – | **83%** · 361.7 µs |
| gemv | down | memory | **87%** · 345.5 µs | – | **85%** · 354.4 µs | **97%** · 310.9 µs | **84%** · 359.7 µs | **65%** · 464.2 µs | **75%** · 402.8 µs | – | **81%** · 371.2 µs |
| gemv | lm_head | memory | **87%** · 5.43 ms | – | **93%** · 5.08 ms | **100%** · 4.72 ms | **78%** · 6.06 ms | **80%** · 5.88 ms | **83%** · 5.69 ms | – | **83%** · 5.65 ms |
| gemm | prefill | compute | **100%** · 4.64 ms | – | **95%** · 4.85 ms | **95%** · 4.87 ms | **100%** · 4.62 ms | – | – | – | – |
| q4_gemv | up | memory | **91%** · 93.0 µs | – | **1%** · 9.46 ms | **22%** · 386.9 µs | **27%** · 314.5 µs | – | – | – | – |
| q4_gemv | down | memory | **88%** · 96.8 µs | – | **1%** · 9.46 ms | **33%** · 257.5 µs | **66%** · 128.1 µs | – | – | – | – |
| q4_gemv | lm_head | memory | **91%** · 1.46 ms | – | **1%** · 143.77 ms | **23%** · 5.77 ms | **15%** · 8.62 ms | – | – | – | – |
| attention_decode | S1024 | memory | **69%** · 27.2 µs | – | **33%** · 57.7 µs | **29%** · 65.2 µs | **18%** · 107.1 µs | – | – | – | – |
| attention_decode | S8192 | memory | **90%** · 167.6 µs | – | **61%** · 245.5 µs | **60%** · 253.1 µs | **10%** · 1.54 ms | – | – | – | – |

#### Training kernels

| kernel | config | bound | mlx_ops | mlx_metal | torch_mps | torch_compile | tinygrad | triton_msl | tilelang | mojo | numba_metal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| softmax_bwd | train | memory | **38%** · 4.77 ms | **85%** · 2.12 ms | **53%** · 3.40 ms | **90%** · 2.00 ms | **47%** · 3.86 ms | **90%** · 2.01 ms | – | **85%** · 2.12 ms ⚠swap | – |
| rmsnorm_bwd | train | memory | **80%** · 1.13 ms | **83%** · 1.09 ms | **8%** · 10.84 ms | **34%** · 2.64 ms | **17%** · 5.36 ms | **36%** · 2.54 ms | – | – | – |
| cross_entropy | V32k | memory | **60%** · 1.97 ms | **82%** · 1.44 ms | **20%** · 5.88 ms | **66%** · 1.78 ms | **27%** · 4.32 ms | **47%** · 2.53 ms | – | **57%** · 2.06 ms | – |
| cross_entropy | V128k | memory | **59%** · 7.96 ms | **57%** · 8.29 ms | **20%** · 23.97 ms | **41%** · 11.45 ms | **25%** · 19.12 ms | **45%** · 10.43 ms | – | **41%** · 11.41 ms | – |
| adamw_step | 16M | memory | **86%** · 4.92 ms | **99%** · 4.25 ms | **64%** · 6.64 ms | **90%** · 4.67 ms | **53%** · 7.99 ms | **91%** · 4.64 ms | – | **86%** · 4.92 ms | – |
| linear_bwd | train | compute | **99%** · 2.62 ms | – | **100%** · 2.60 ms | **99%** · 2.62 ms | **75%** · 3.45 ms | – | – | – | – |
| linear_cross_entropy | V32k | compute | **81%** · 301.12 ms | **81%** · 302.12 ms | **87%** · 282.05 ms | **92%** · 266.15 ms | **35%** · 697.95 ms ⚠swap | **89%** · 274.52 ms ⚠swap | – | – | – |
| linear_cross_entropy | T8k_V32k | compute | **76%** · 1290.43 ms | **80%** · 1214.97 ms | **86%** · 1136.84 ms | **91%** · 1069.00 ms ⚠swap | **27%** · 3651.76 ms ⚠swap | **90%** · 1088.67 ms | – | – | – |
| linear_cross_entropy | V128k | compute | **70%** · 1388.28 ms ⚠swap | **71%** · 1380.64 ms | **82%** · 1195.15 ms | **85%** · 1147.64 ms ⚠swap | **23%** · 4315.98 ms ⚠swap | **70%** · 1391.89 ms | – | – | – |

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
| linear_cross_entropy | V32k | 766 | 331 | 772 | – | – | 394 | – | – | – |
| linear_cross_entropy | T8k_V32k | 2,314 | 379 | 3,024 | – | – | 442 | – | – | – |
| linear_cross_entropy | V128k | 3,022 | 1,271 | 3,040 | – | – | 1,528 | – | – | – |

Notes:
- `mlx_metal` / `linear_cross_entropy`: fused, chunks of 256 tokens: MLX matmuls for logits and dh, our CE kernel writes dlogits over the logits slab, our simdgroup-matrix kernel adds into dW in place
- `mlx_ops` / `cross_entropy`: mx.value_and_grad (fwd+bwd)
- `mlx_ops` / `linear_cross_entropy`: naive: mx.value_and_grad of CE(h @ W.T), full [T, V] logits
- `mlx_ops` / `rmsnorm_bwd`: mx.vjp of mx.fast.rms_norm (forward output unused, so lazily never computed)
- `mojo` / `cross_entropy`: loss rows on GPU; the final mean over T rows is taken on the host (not timed)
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
| `mojo` | ✅ 4 kernels | Mojo 1.2.0 / modular 26.7.0, own venv (`.venv-mojo`). Kernels in [`arena/backends/mojo_src/arena_mojo.mojo`](arena/backends/mojo_src/arena_mojo.mojo), built into a Python extension by `mojo.importer`; a `Runner` owns the `DeviceContext` and buffers, outputs preallocated (like TileLang / numba-metal). Needs full Xcode + `xcodebuild -downloadComponent MetalToolchain`; before that every GPU build failed with `xcrun: error: unable to find utility "metal"` |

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

Goal: make training on a Mac good, starting with one 16 GB M4 ([plan](docs/training-plan.md)).

1. **Arena** (done): kernel languages × inference + training kernels × roofline; now the measurement tool. Results from other chips via PRs.
2. **Training baseline** (done): mlx-lm vs PyTorch MPS on Qwen3-0.6B shapes; tokens/sec, peak memory, longest sequence that fits, time per part of the step.
3. **Our training kernels**, in order of measured share of the step: attention forward + backward (done: +7.5–9.4% per training step at 1–2k tokens; next: read strided inputs without copies). The MLP, LM head and optimizer already run at 83–87% of peak, so fused kernels for them are not worth it here.
4. **Memory levers:** cut cross-entropy (done: longest sequence 2×); `MLX_BFS_MAX_WIDTH=1` for mlx-lm's chunked loss (−31% peak, measured); SSD offload of optimizer state (largest model that trains on 16 GB).
5. **Several Macs** (once a second Mac is available): shard the state for capacity, then data-parallel for speed.

Details: [ROADMAP.md](ROADMAP.md).

## License

MIT, © The metal-arena authors.

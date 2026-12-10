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
| PyTorch MPS + HF Transformers | 1,024: 392 tok/s, 9.54 GiB; **2,048: out of memory** | 1,024: 643 tok/s, 6.05 GiB; 2,048: 39 GB swapped, 58 tok/s (1 run) |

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

| change | kernel | training step | peak memory | longest sequence |
|---|---|---|---|---|
| *(baseline: mlx-lm stock)* | MLX attention backward 1.7–2.2 TFLOP/s | see above | see above | full 2,048 / LoRA 4,096 |
| our attention backward (FlashAttention-2 style, [`arena/attention.py`](../arena/attention.py)) | measuring | measuring | measuring | measuring |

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

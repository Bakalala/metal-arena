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

We first measure a plain-MLX baseline training step, with time and memory broken down per operation. After that, every change is measured before and after on the same numbers:

| change | kernel: % of roofline | training step time | peak memory | longest sequence that fits |
|---|---|---|---|---|
| *(baseline: plain MLX)* | – | not yet measured | not yet measured | not yet measured |

Changes are worked on in order of their **measured** share of the step. A kernel that becomes 2× faster but takes 3% of the step is not worth much. Once a kernel's share is small, we stop working on it.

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

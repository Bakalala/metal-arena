# Research: is there a real gap for Mac training kernels? (checked 2026-12-09)

> **Provenance.** A research agent compiled this report from web sources, GitHub source code and issue threads. We checked these claims ourselves:
> - mlx-lm 0.32.2's `default_loss` builds the full `[B, T, V]` logits (read from the installed source).
> - MLX 0.32.5 has `mx.fast.cross_entropy`, and `nn.losses.cross_entropy` uses it.
> - mlx-lm PR #1983 exists, is open, and implements the chunked + `mx.checkpoint` loss. We benchmark it ourselves in `results/train/`.
>
> The other links and numbers (third-party benchmarks, WWDC sessions, papers, star and download counts) are the sources' claims, not ours.
>
> **Our own measurements on a 16 GB M4** are in [`results/train/summary.md`](../results/train/summary.md) and [training-plan.md](training-plan.md). They change one conclusion here. MLX's attention backward exists and saves memory, but it runs at only 46–60% of the bf16 matmul peak, against 83–86% for its forward. At long sequences it is the largest single cost in a training step.

## Verdict

**Real gaps, ranked**

1. **A fair, reproducible benchmark of Mac fine-tuning.** The published comparisons disagree. One finds MLX 2.46x faster than PyTorch MPS for a bf16 full fine-tune ([khooeee](https://github.com/khooeee/training-mlx-vs-mps)). Another finds MPS 2.2–5.7x faster for LoRA, but its settings differ between the two frameworks ([HF blog](https://huggingface.co/blog/harshitkgupta/fine-tuning-coding-agents-on-mac-pytorch-mps-mlx)). No source reports tokens/sec and peak memory under matched settings.
2. **A fused linear + cross-entropy for MLX that is shipped, integrated and maintained.** Today every default trainer still builds the full logits. The attempts so far are small or unfinished:
   - an open mlx-lm PR that has had no review ([#1983](https://github.com/ml-explore/mlx-lm/pull/1983));
   - a 2-star CCE port that is not on PyPI ([sb1992/mlx-cross-entropy](https://github.com/sb1992/mlx-cross-entropy));
   - an Unsloth-labelled MLX fork available only on PyPI, whose repo returns 404 ([mlx-cce](https://pypi.org/project/mlx-cce/)).

   **Caveat:** chunking plus `mx.checkpoint` already gets most of the memory saving without a custom kernel. On Qwen3-0.6B, 4096x2, peak drops from 7.67 to 5.04 GB ([#1983](https://github.com/ml-explore/mlx-lm/pull/1983)). A kernel has to beat that baseline on speed, not only on memory.
3. **Fused kernels for PyTorch MPS** (linear-CE, RMSNorm). Liger's Apple Silicon support is still an open draft, and it depends on an unmerged Triton backend. In its own Apple M5 benchmarks, fused linear CE is **slower** than plain torch; RMSNorm, RoPE and CE are large wins ([Liger #1442](https://github.com/linkedin/Liger-Kernel/pull/1442)). The LM-head backward is also a known MPS failure point ([pytorch #207015](https://github.com/pytorch/pytorch/issues/207015)).
4. **SSD offload of optimizer state for training on a Mac.** I found no prior work, but it is speculative. CUDA papers report severe slowdowns from NVMe offload ([arXiv 2410.21316](https://arxiv.org/pdf/2410.21316)).

**Already solved in MLX — do not duplicate**

- **Fused RMSNorm backward:** MLX has a Metal `RMSNormVJP` kernel ([normalization.cpp](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/normalization.cpp)).
- **Fused cross-entropy (full logits):** `mx.fast.cross_entropy` Metal kernels, merged 2026-09-27 ([#4520](https://github.com/ml-explore/mlx/pull/4520)), giving about 3x faster fwd+bwd and 1.5x lower peak.
- **Attention backward:** SDPA VJP, merged 2026-09-29, with up to 24x less memory ([#4563](https://github.com/ml-explore/mlx/pull/4563)).
- **Fused AdamW:** probably low value. mlx-lm wraps the whole step, optimizer update included, in `mx.compile` ([trainer.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/trainer.py)), so the element-wise ops are already eligible for fusion. I have not measured what is left to gain.
- **Gradient checkpointing:** `--grad-checkpoint` ([LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)).
- **Multi-Mac data-parallel LoRA:** JACCL over Thunderbolt 5 RDMA works with `mlx_lm.lora`. Apple shows about 3.3x on 4 M3 Ultras ([WWDC26 session 233](https://developer.apple.com/videos/play/wwdc2026/233/)).

## 1. What exists

- **mlx-lm `default_loss`:** calls `logits = model(inputs)` and then `nn.losses.cross_entropy`, so the full `[B,T,V]` logits are built ([trainer.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/trainer.py)).
  - On GPU, `cross_entropy` routes to `mx.fast.cross_entropy` ([losses.py](https://github.com/ml-explore/mlx/blob/main/python/mlx/nn/losses.py)).
  - There is no chunked or linear-fused loss upstream. GitHub search for "linear cross entropy", "cut cross entropy" and "fused adam" in ml-explore/mlx and mlx-lm returned 0 results.
- **mlx-tune (formerly unsloth-mlx):** an Unsloth-style API, not affiliated with Unsloth. It uses full-logits `cross_entropy` and has no Metal kernels ([losses.py](https://github.com/ARahim3/mlx-tune/blob/main/mlx_tune/losses.py)).
- **mlx-lm-lora:** has a `chunked_nll` loss, but it still computes the full logits first ([sft_trainer.py](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora/blob/main/mlx_lm_lora/trainer/sft_trainer.py)).
- **Apple's CCE:** Triton only. On macOS it falls back to a `torch.compile` version ([ml-cross-entropy](https://github.com/apple-aiml-research/ml-cross-entropy)). I did not verify whether that fallback runs on the MPS GPU.
- **HF on MPS:** works, but needs CPU fallback for unsupported ops ([HF docs](https://huggingface.co/docs/transformers/main/perf_train_special)).

## 2. Evidence of pain (GitHub search counts, approximate)

**mlx-lm** — 26 issues match "lora memory":

- open: "Memory during training (LoRA)" ([#828](https://github.com/ml-explore/mlx-lm/issues/828)); the PR that tried to fix it was closed ([#1312](https://github.com/ml-explore/mlx-lm/pull/1312));
- open: "LoRA training crashes on first backward pass with Qwen3.5-9B" ([#1206](https://github.com/ml-explore/mlx-lm/issues/1206));
- open: "step time scales with the number of trained GatedDeltaNet layers" ([#1956](https://github.com/ml-explore/mlx-lm/issues/1956)).

**mlx-examples** — 36 issues match:

- "Huge memory usage when finetuning" ([#412](https://github.com/ml-explore/mlx-examples/issues/412));
- "LoRA training really slow" ([#210](https://github.com/ml-explore/mlx-examples/issues/210)).

**mlx:**

- open: "mx.checkpoint produces incorrect gradients for arrays captured by closure" ([#4914](https://github.com/ml-explore/mlx/issues/4914));
- open: "Metal GPU watchdog kills LoRA training" ([#3267](https://github.com/ml-explore/mlx/issues/3267)).

**pytorch** — 172 open issues carry the `module: mps` label; 142 match "out of memory":

- [#207015](https://github.com/pytorch/pytorch/issues/207015) (LM-head backward, open);
- "A 16 MiB tensor reserves a 1 GiB heap" ([#205359](https://github.com/pytorch/pytorch/issues/205359), open).

**transformers:**

- "MPS OOM error, finetuning T5Gemma2" ([#45517](https://github.com/huggingface/transformers/issues/45517), closed).

## 3. Published numbers

- **Qwen3-0.6B full fine-tune, M5 Air 32 GB** ([khooeee](https://github.com/khooeee/training-mlx-vs-mps)):

  | Setup | Tokens/s | Peak memory |
  |---|---|---|
  | MLX bf16 | 1,655 | 10.1 GB |
  | PyTorch MPS bf16 | 673 | 14.0 GB |
  | M5 Pro, MLX bf16 | 3,489 | not noted |
  | RTX 5090 Laptop, PyTorch bf16 | 10,033 | not noted |

- **Qwen 0.5B LoRA, unspecified 16 GB Mac:** MPS 5.35 it/s vs MLX 1.30 it/s (16-bit). Rank and layers differ between the two runs ([HF blog](https://huggingface.co/blog/harshitkgupta/fine-tuning-coding-agents-on-mac-pytorch-mps-mlx)).
- **Mistral-7B LoRA, M1 Max:** about 250 tokens/s ([LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)).
- **Fused CE kernel alone, M3 Pro:** 2048x151936 bf16 fwd+bwd went from 45.8 to 14.8 ms ([#4520](https://github.com/ml-explore/mlx/pull/4520)).

## 4. Fused training kernels for MLX/Metal already built

- **sb1992/mlx-cross-entropy:** Metal CCE using simdgroup MMA. Total time is about 1.0x standard CE with roughly 32x less memory for the loss. Created May 2026, 2 stars, not on PyPI ([repo](https://github.com/sb1992/mlx-cross-entropy)).
- **mlx-cce:** PyPI package whose metadata names "Unsloth AI", Feb 2026, 32 downloads/month. Its repo is not public ([PyPI](https://pypi.org/project/mlx-cce/)). Unverified.
- **mlx-lm PR #1983:** chunked loss, open since 2026-10-16 ([PR](https://github.com/ml-explore/mlx-lm/pull/1983)).
- **mlx-lm's own fused KL/JS Metal kernels:** for distillation only ([tuner/losses.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/losses.py)).
- **Liger on MPS:** draft ([#1442](https://github.com/linkedin/Liger-Kernel/pull/1442)).
- I found no X or Reddit threads on this; not verified.

## 5. SSD offload for training

- I found no Mac training offload project.
- Mac SSD streaming so far is inference only: [mlx-flash](https://github.com/szibis/mlx-flash), [mlx-lm #1438](https://github.com/ml-explore/mlx-lm/issues/1438), and Apple's "LLM in a flash" ([arXiv 2312.11514](https://arxiv.org/abs/2312.11514)). These are related work, not prior art.
- CUDA prior art: [GreedySnake](https://arxiv.org/pdf/2512.17570), [MLP-Offload](https://arxiv.org/html/2509.02480v1).

## 6. Multi-Mac training

- **MLX distributed backends:** ring (TCP or Thunderbolt) and JACCL (TB5 with RDMA, macOS 26.2+) ([docs](https://ml-explore.github.io/mlx/build/html/usage/distributed.html)).
- **Apple (WWDC26):** Qwen3.5-9B LoRA, 180 tokens/s on 1 M3 Ultra vs about 600 on 4 ([session 233](https://developer.apple.com/videos/play/wwdc2026/233/)).
- **Paper:** 4 Mac Studios, Qwen3-9B, 936 tokens/s at 17k sequence length; up to 1.6x from overlap ([arXiv 2609.18066](https://arxiv.org/abs/2609.18066)).
- **exo:** its README does not mention training ([exo](https://github.com/exo-explore/exo)).

## 7. Demand signals

- **Repos:**
  - mlx-lm: 7.9k stars, 675k downloads/month ([pypistats](https://pypistats.org/packages/mlx-lm); this mostly reflects inference use);
  - mlx-tune: 1.5k stars, about 1.1k downloads/month;
  - mlx-lm-lora: 476 stars, 7.7k downloads/month.
- **Liger-Kernel for comparison:** 6.7k stars, 772k downloads/month.
- **Apple:** dedicated a WWDC26 session to distributed fine-tuning.

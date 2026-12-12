# Training-step results (Apple M4, 16 GB)

Raw JSON from the training benchmarks. `summary.md` is generated from these by `scripts/train_report.py`: medians over runs.

| files | what | made by |
|---|---|---|
| `baseline-mlx-lm-run*.json`, `gradckpt-run*.json`, `chunked-ckpt-run*.json`, `fused-run*.json`, `baseline-mlx-lm-nocompile-run*.json` | mlx-lm training step, variants | `arena/train_step.py --sweep` |
| `ours-attn-run*.json`, `ours-attn-gradckpt-run*.json` | the same, with our attention backward (`--attn ours`) | `arena/train_step.py --sweep --attn ours` |
| `torch-hf-run*.json` | PyTorch MPS + HF Transformers | `arena/train_step_torch.py` |
| `breakdown-*.json` | time per part of one step (attention, MLP, head+loss, optimizer) | `arena/train_breakdown.py` |
| `attn-probe-run*.jsonl` | MLX attention alone: fwd and fwd+bwd, T = 512–8192 | `arena/attn_probe.py` |
| `attn-ours-run1.jsonl`, `attn-ours-knobs.jsonl` | our attention, **first version** (rows in registers, `dq_reg`/`dkv_reg=True`) and its knob sweep at T=4096 | `arena/attn_probe.py --impls ...` |
| `attn-ours-v2-run*.jsonl` | our attention with the swept defaults (`dq_reg`/`dkv_reg=False`) vs MLX, 3 runs | same |

`fused-run1.json` predates two fixes to the fused loss and is excluded from the summary.
| `breakdown-attn-run*.jsonl` | step breakdown with MLX vs our attention (full 2048, LoRA 4096), 3 runs | `arena/train_breakdown.py --attn mlx|ours` |
| `attn-variants-sweep.jsonl` | our attention's kernel variants (`dq_mode`, `fwd`, `*_tr`, `dkv_kvtg`, ...) at T=4096 and 8192 | `arena/attn_probe.py --config ...` |
| `ab-attn-interleaved.jsonl` | whole training step, MLX vs our attention alternating back to back in one session, 3 rounds | `arena/train_step.py --attn mlx|ours` |
| `attn-layout-model-run*.jsonl` | attention with mlx-lm's transposed q/k/v layout, MLX vs ours, 3 runs | `arena/attn_probe.py --layout model` |
| `attn-v3-{default,best,best8}-run*.jsonl` | our default vs the best variants (`fwd=own,dq_mode=atomic,dkv_kvtg=1`, and with `dkv_nsg=8`) vs MLX, 3 runs | `arena/attn_probe.py --config ...` |
| `ab3-attn-interleaved.jsonl` | whole training step, 3-way interleaved A/B: MLX vs our first default vs best variant, 3 rounds | `arena/train_step.py --attn ours --attn-config ...` |

**Known overlaps (GPU work that ran alongside a timed queue):**
- `baseline-mlx-lm-run2/3`, `gradckpt-run2/3`, `torch-hf-run2/3`: a few seconds of small correctness checks (T ≤ 512) ran during these. Each number is a median of 5 steps, then of 3 runs, so a few seconds can shift at most one step of one configuration.
- `head-mem-run1.jsonl`: the attention tests ran during it. Its peak-memory column is per-process and unaffected; its `ms` column is not reliable.
- A strided-kernel timing run was contaminated the same way. It was discarded and re-run.
| `head-mem-run1.jsonl`, `head-mem-seq-run1.jsonl` | LM head + loss alone: extra peak memory for naive, chunked (PR #1983 pattern) and sequential (`mx.depends`) | `arena/head_mem.py` |
| `attn-strided-{mlx,best-on,best-off,default-on,default-off}-run*.jsonl` | strided reads vs copying inputs first, in mlx-lm's layout, 3 runs | `arena/attn_probe.py --layout model --module attention_dev` |
| `mlx-sdpa-vjp-block.jsonl` | MLX attention fwd+bwd vs its `MLX_SDPA_VJP_BLOCK` knob (fairness check) | `MLX_SDPA_VJP_BLOCK=... arena/attn_probe.py` |
| `head-mem-sched.jsonl` | head + loss memory under `MLX_BFS_MAX_WIDTH` / `MLX_MAX_OPS_PER_BUFFER` / `MLX_MAX_MB_PER_BUFFER` | `arena/head_mem.py` |
| `bfs-width.jsonl` | training step under `MLX_BFS_MAX_WIDTH=20` (default) vs `1`; LoRA 16k ×3, full 8k, LoRA 32k | `MLX_BFS_MAX_WIDTH=... arena/train_step.py` |
| `head-mem-cce-run1.jsonl` | head + loss alone: stock vs our cut-cross-entropy kernels | `arena/head_mem.py --variants naive,cce` |
| `cce-run1.json`, `cce-gradckpt-run1.json` | training step with our cut cross-entropy, without / with grad checkpointing | `arena/train_step.py --sweep --losses cce` |
| `cce-knobs.jsonl` | head + loss at 4,096 tokens, one run per CCE knob setting | `arena/head_mem.py --variants cce --cce-config ...` |
| `stack-run1.json` | our attention + our CCE + grad checkpointing, sweep | `arena/train_step.py --sweep --losses cce --attn ours --grad-checkpoint` |
| `long-seq.jsonl` | single long runs (LoRA 32k, full 16k; skipped sweep configs), each in its own process | `arena/train_step.py ...` (args in each row) |
| `cache-limit.jsonl` | LoRA 32k / full 16k / full 32k with MLX's buffer cache off vs default | `mx.set_cache_limit(...)` + `arena/train_step.py` via runpy |
| `footprint.jsonl` | OS footprint peak vs MLX peak, MLX buffer cache default vs off | `arena/train_step.py --cache-limit-mb 0` (here via `mx.set_cache_limit` + runpy) |
| `swap-trace-lora32k.tsv` | 5 s trace of swap-outs, compressor, free memory and process footprint during a LoRA 32k step | scratchpad shell loop around `arena/train_step.py` |
| `ab-cache-limit.jsonl` | interleaved 3-round A/B: MLX buffer cache default vs 1 GiB vs off; tok/s, MLX peak, OS footprint peak | `arena/train_step.py --cache-limit-mb {0,1024}` |
| `cacheoff-stock-gradckpt-run1.json`, `cacheoff-stack-run1.json` | longest-sequence sweep with MLX's buffer cache off, stock mlx-lm vs ours (fair comparison) | `arena/train_step.py --sweep --grad-checkpoint --cache-limit-mb 0 ...` |
| `cce-dev-head-4096.jsonl`, `cce-dev-head-8192.jsonl` | head + loss: stock vs cce.py vs cce_dev (register-accumulator kernels), 3 runs each | `arena/head_mem.py --variants naive,cce,cce_dev` |
| `ab-cce-dev.jsonl` | interleaved 3-round whole-step A/B, cce.py vs cce_dev | `arena/train_step.py --loss {cce,cce_dev} --attn ours --grad-checkpoint --cache-limit-mb 0` |
| `big-ft.jsonl` | layer-wise full fine-tune (arena/big_ft.py): 0.6B and 1.7B, 8-bit vs bf16 Adam, 1k-16k tokens; later rows (with a `note`) add the fused 8-bit Adam kernel, the memory trim, the long-sequence options, 8-bit Muon, and 3B attempts with 8-bit and 4-bit Muon (`status: does_not_fit`, killed by a swap watchdog) | `arena/big_ft.py --config ... --opt ...` (args in each row) |
| `loss-curve-0.6b.jsonl` | held-out/training loss per step, 0.6B from random init on byte-level Python source: fp32/bf16/8-bit (log, linear) Adam, fp32/8-bit Muon; one run each | `scripts/loss_curve.py --config 0.6b --opt ... --steps 1000` (fields in each row); chart: `scripts/plot_loss_curves.py` |
| `loss-curve-0.6b-muon4.jsonl` | same setup, Muon with 4-bit momentum (`int4_linear`, blocks of 128, fused kernel); one run | `scripts/loss_curve.py --config 0.6b --opt muon4 --seq 1024 --batch 2 --steps 1000 --lr 3e-4 --eval-every 50` |
| `loss-curve-0.6b-lr.jsonl` | same setup, 8-bit Adam at lr 1e-3 and 3e-3 (learning-rate check for the Muon comparison); one run each | `scripts/loss_curve.py --config 0.6b --opt adam8 --lr 1e-3` / `--lr 3e-3` `--steps 1000` |
| `../ssd-t9.txt` | external Samsung T9 over a USB 2.0-speed link: 33.7 MB/s write | file growth during `scripts/ssd_bandwidth.py` |

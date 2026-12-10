"""PyTorch-MPS counterpart of arena/train_step.py: the same model shapes, step and report.

Builds Hugging Face transformers' Qwen3ForCausalLM with Qwen3-0.6B's published
shapes (QWEN3_0_6B from arena.train_step; random weights, nothing downloaded),
bf16 on device "mps", SDPA attention, and times one training step the way an HF
Trainer user gets it: the model's own loss (labels passed in), loss.backward(),
torch.optim.AdamW.

  python -m arena.train_step_torch --mode full --seq 2048            # one config, JSON line on stdout
  python -m arena.train_step_torch --sweep --out results/train/x.json  # every config, one subprocess each
  python -m arena.train_step_torch --tiny --seq 64 --mode lora        # smoke test on a toy model

Modes: full (every weight trained, AdamW lr 1e-5) or lora (peft, mirroring
mlx-lm's defaults: every nn.Linear inside a decoder block -- q/k/v/o_proj and
gate/up/down_proj -- in the last 16 layers, rank 8, alpha/r = 20, dropout 0).
"""
import argparse
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time

from arena.train_step import QWEN3_0_6B, SWAP_LIMIT

TINY = dict(num_hidden_layers=2, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, intermediate_size=128, vocab_size=1000)
# mlx-lm's linear_to_lora_layers (no "keys" given) wraps every Linear found in a
# decoder block; for Qwen3 those are exactly these seven projections.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA_LAYERS, LORA_RANK, LORA_SCALE = 16, 8, 20.0


def shapes(tiny):
    s = dict(QWEN3_0_6B)
    if tiny:
        s.update(TINY)
    return s


def build(mode, dtype, tiny, grad_checkpoint):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    s = shapes(tiny)
    cfg = Qwen3Config(
        vocab_size=s["vocab_size"], hidden_size=s["hidden_size"],
        intermediate_size=s["intermediate_size"], num_hidden_layers=s["num_hidden_layers"],
        num_attention_heads=s["num_attention_heads"], num_key_value_heads=s["num_key_value_heads"],
        head_dim=s["head_dim"], rms_norm_eps=s["rms_norm_eps"],
        max_position_embeddings=s["max_position_embeddings"],
        rope_parameters={"rope_type": "default", "rope_theta": s["rope_theta"]},
        tie_word_embeddings=s["tie_word_embeddings"], use_cache=False,
    )
    with torch.device("mps"):  # initialise straight on the GPU, no fp32 CPU copy
        model = Qwen3ForCausalLM._from_config(cfg, dtype=getattr(torch, dtype), attn_implementation="sdpa")
    assert model.config._attn_implementation == "sdpa"
    if s["tie_word_embeddings"]:
        assert model.lm_head.weight is model.model.embed_tokens.weight
    if grad_checkpoint:  # every decoder layer, like mlx-lm's grad_checkpoint(model.layers[0])
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    if mode == "lora":
        from peft import LoraConfig, get_peft_model

        L = s["num_hidden_layers"]
        model = get_peft_model(model, LoraConfig(
            r=LORA_RANK, lora_alpha=LORA_SCALE * LORA_RANK, lora_dropout=0.0, bias="none",
            target_modules=LORA_TARGETS, layers_to_transform=list(range(max(L - LORA_LAYERS, 0), L)),
            layers_pattern="layers", task_type="CAUSAL_LM",
        ))
        # Adapter weights end up fp32 on a bf16 base (peft's autocast_adapter_dtype
        # default) -- same as mlx-lm, whose LoRALinear creates lora_a/lora_b in fp32.
    return model


def run_one(a):
    import torch

    from arena.harness import swapped_out_bytes

    assert torch.backends.mps.is_available(), "MPS not available"
    torch.manual_seed(0)
    model = build(a.mode, a.dtype, a.tiny, a.grad_checkpoint)
    n_params = sum(p.numel() for p in model.parameters())  # tied embedding counted once
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=1e-5)  # foreach: torch's default
    fwd = torch.compile(model) if a.compile else model

    B, T = a.batch, a.seq
    vocab = shapes(a.tiny)["vocab_size"]
    batch = torch.randint(0, vocab, (B, T + 1), device="mps")
    inputs, targets = batch[:, :-1], batch[:, 1:].contiguous()  # T inputs, T targets, as in mlx-lm

    peak = [0]

    def one(sample):
        # Peak memory: torch.mps.driver_allocated_memory() includes the allocator's
        # cached-but-free blocks and does not track a high-water mark, and MPS has no
        # max_memory_allocated(). So the peak reported here is the max of
        # torch.mps.current_allocated_memory() sampled after forward, after backward
        # and after the optimizer step (grads still alive) on each timed step. It
        # misses transients inside those phases (e.g. fp32 logits/grad-of-logits in
        # the loss), so it is a lower bound on the true peak; mx.get_peak_memory() in
        # the MLX script is a true high-water mark.
        # shift_labels = targets: the model's loss (ForCausalLMLoss) then scores all T
        # positions against the next token instead of shifting labels itself.
        out = fwd(input_ids=inputs, labels=targets, shift_labels=targets)
        if sample:
            torch.mps.synchronize()
            peak[0] = max(peak[0], torch.mps.current_allocated_memory())
        out.loss.backward()
        if sample:
            torch.mps.synchronize()
            peak[0] = max(peak[0], torch.mps.current_allocated_memory())
        optimizer.step()
        if sample:
            torch.mps.synchronize()
            peak[0] = max(peak[0], torch.mps.current_allocated_memory())
        optimizer.zero_grad(set_to_none=True)
        return out.loss.item()  # .item() synchronizes too

    model.train()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(a.warmup):
        loss0 = one(False)
    torch.mps.synchronize()
    warm_s = time.perf_counter() - t0
    gc.collect()
    torch.mps.empty_cache()
    static = torch.mps.current_allocated_memory()  # weights + optimizer state (created at step 1)
    sw0 = swapped_out_bytes()
    times = []
    for _ in range(a.steps):
        torch.mps.synchronize()
        t = time.perf_counter()
        loss = one(True)
        torch.mps.synchronize()
        times.append(time.perf_counter() - t)
    sw1 = swapped_out_bytes()
    swapped = (sw1 - sw0) if sw0 is not None and sw1 is not None else None
    med = statistics.median(times)
    # One more, untimed step under a dispatch mode that samples allocated memory
    # after every aten op (forward, backward and optimizer), like the arena's
    # torch_mps backend: catches transients the three samples above miss.
    from torch.utils._python_dispatch import TorchDispatchMode

    class _Peak(TorchDispatchMode):
        peak = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            self.peak = max(self.peak, torch.mps.current_allocated_memory())
            return out

    pm = _Peak()
    with pm:
        one(False)
    torch.mps.synchronize()
    peak_per_op = pm.peak
    peak[0] = max(peak[0], peak_per_op)
    return dict(
        mode=a.mode, loss_impl=a.loss, seq=T, batch=B, dtype=a.dtype, compile=a.compile,
        grad_checkpoint=a.grad_checkpoint, tiny=a.tiny, params=n_params, trainable_params=n_train,
        step_s_median=med, step_s_all=times, tokens_per_s=B * T / med,
        peak_bytes=peak[0], peak_per_op_bytes=peak_per_op, static_bytes=static, driver_allocated_bytes=torch.mps.driver_allocated_memory(),
        warmup_s=warm_s, loss_first=loss0, loss_last=loss, swapped_out_bytes=swapped,
        fits=bool(swapped is not None and swapped < SWAP_LIMIT), status="ok",
        framework="torch", device="mps", attn_implementation="sdpa", optimizer="AdamW",
    )


def machine():
    import peft
    import torch
    import transformers

    from arena.hardware import chip_name, memory_bytes

    return dict(chip=chip_name(), memory_bytes=memory_bytes(),
                max_recommended_working_set=torch.mps.recommended_max_memory(),
                macos=platform.mac_ver()[0], torch=torch.__version__,
                transformers=transformers.__version__, peft=peft.__version__,
                python=platform.python_version())


def sweep(a):
    rows = []
    for mode in a.modes.split(","):
        for loss in a.losses.split(","):
            for seq in [int(s) for s in a.seqs.split(",")]:
                cmd = [sys.executable, "-m", "arena.train_step_torch", "--mode", mode, "--loss", loss,
                       "--seq", str(seq), "--batch", str(a.batch), "--steps", str(a.steps),
                       "--warmup", str(a.warmup), "--dtype", a.dtype] + (
                    ["--grad-checkpoint"] if a.grad_checkpoint else []) + (
                    ["--compile"] if a.compile else []) + (["--tiny"] if a.tiny else [])
                t = time.perf_counter()
                try:
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
                    line = [l for l in p.stdout.splitlines() if l.startswith("{")]
                    row = json.loads(line[-1]) if line else dict(
                        status="error", error=(p.stderr.strip().splitlines() or ["?"])[-1][:300])
                except subprocess.TimeoutExpired:
                    row = dict(status="timeout", error=f"over {a.timeout}s")
                row.update(mode=mode, loss_impl=loss, seq=seq, batch=a.batch, wall_s=time.perf_counter() - t)
                rows.append(row)
                ok = row["status"] == "ok"
                print(f"{mode:5s} {loss:7s} T={seq:5d} " + (
                    f"{row['step_s_median']*1e3:8.1f} ms/step {row['tokens_per_s']:7.0f} tok/s "
                    f"peak {row['peak_bytes']/2**30:5.2f} GiB swap {row['swapped_out_bytes']/2**20:6.0f} MiB"
                    f"{'' if row['fits'] else '  DOES NOT FIT'}" if ok else f"{row['status']}: {row.get('error')}"),
                    flush=True)
                if not ok or not row["fits"]:
                    break  # longer sequences won't fit either
    out = dict(timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"), machine=machine(),
               model="Qwen3-0.6B shapes, random weights" + (" (TINY override)" if a.tiny else ""),
               framework="torch-mps (transformers Qwen3ForCausalLM, sdpa)", settings=vars(a), rows=rows)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        print("# wrote", a.out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="full", choices=["full", "lora"])
    p.add_argument("--loss", default="hf", choices=["hf"],
                   help="hf: the model's own loss (labels passed; logits upcast to fp32 inside)")
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--dtype", default="bfloat16")
    # Eager by default (what HF Trainer does unless torch_compile=True); --no-compile
    # is accepted so command lines written for arena.train_step still parse.
    p.add_argument("--compile", dest="compile", action="store_true", help="wrap the model in torch.compile")
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--tiny", action="store_true", help="toy shapes for smoke tests (2 layers, hidden 64)")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--modes", default="full,lora")
    p.add_argument("--losses", default="hf")
    p.add_argument("--seqs", default="512,1024,2048,4096,8192,16384")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--out")
    a = p.parse_args()
    if a.sweep:
        sweep(a)
    else:
        print(json.dumps(run_one(a)))


if __name__ == "__main__":
    main()

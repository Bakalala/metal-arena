"""torch.compile (Inductor) on MPS. Failures are recorded, not hidden."""

from __future__ import annotations

from arena.backends.torch_mps import ALL, TorchBase


_COMPILED = {}


class TorchCompile(TorchBase):
    name = "torch_compile"
    label = "torch.compile (Inductor, MPS)"
    kind = "framework"
    kernels = ALL
    notes = {
        "q4_gemv": "naive: dequantize then matmul, compiled",
        "adamw_step": "compiled reference formula (functional)",
        "linear_cross_entropy": "compiled naive version (Inductor may fuse the CE part; logits still materialized)",
        "rmsnorm_bwd": "compiled torch.func.vjp; the unused forward output is dead code",
    }

    def prepare(self, spec, cfg, inputs):
        import torch

        t = self.to_dev(inputs)
        fn, args = self.build_fns(cfg, t, spec.name)
        # One compiled function per (kernel, config): the harness prepares several
        # copies of the inputs, and recompiling per copy would hit Dynamo's
        # recompile limit and silently fall back to eager.
        key = (spec.name, tuple(sorted(cfg.items())))
        if key not in _COMPILED:
            _COMPILED[key] = torch.compile(fn, dynamic=False, fullgraph=False)
        cfn = _COMPILED[key]
        return lambda: cfn(*args)


    def peak_memory(self, run):
        # Compiled code allocates outside Python dispatch, so the per-op sampling
        # used for eager would not see it. Report nothing rather than a wrong number.
        return None


BACKEND = TorchCompile()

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


BACKEND = TorchCompile()

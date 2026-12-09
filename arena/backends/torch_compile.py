"""torch.compile (Inductor) on MPS. Failures are recorded, not hidden."""

from __future__ import annotations

from arena.backends.torch_mps import ALL, TorchBase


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
        cfn = torch.compile(fn, dynamic=False, fullgraph=False)
        return lambda: cfn(*args)


BACKEND = TorchCompile()

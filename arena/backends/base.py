"""Backend interface and registry.

A backend turns a kernel spec + numpy inputs into a zero-argument `run()`
callable. Inputs are moved to the device once, in `prepare`, outside timing.

    available()                  -> (ok, reason)
    supports(kernel_name)        -> bool
    prepare(kernel, cfg, inputs) -> run()   ; run() enqueues work, returns device outputs
    sync()                       -> waits for all queued device work
    to_numpy(outputs)            -> {output_name: np.ndarray}

`run()` may be asynchronous; the harness always calls `sync()` before reading
results or stopping a timer. `run()` may update buffers in place (e.g. a fused
optimizer step): the harness reads the correctness outputs right after the
first call, before any timing loop.
"""

from __future__ import annotations

import importlib
from typing import Callable, Dict, List, Tuple

import numpy as np


class Backend:
    name: str = "base"
    label: str = ""  # human description, e.g. "MLX built-in ops"
    kind: str = "framework"  # framework | ours | third_party | reference
    notes: Dict[str, str] = {}  # per-kernel notes, e.g. {"q4_gemv": "naive"}
    kernels: Tuple[str, ...] = ()

    def available(self) -> Tuple[bool, str]:
        return True, ""

    def supports(self, kernel: str) -> bool:
        return kernel in self.kernels

    def prepare(self, kernel, cfg: dict, inputs: Dict[str, np.ndarray]) -> Callable:
        raise NotImplementedError

    def sync(self) -> None:
        pass

    def to_numpy(self, outputs) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    def peak_memory(self, run):
        """Extra device memory one call of run() needs, in bytes, as
        (bytes, method) or None if this backend can't measure it."""
        return None


class UnavailableBackend(Backend):
    """Placeholder for a backend we tried and could not make work (yet)."""

    def __init__(self, name: str, label: str, reason: str, kind: str = "third_party"):
        self.name, self.label, self.reason, self.kind = name, label, reason, kind

    def available(self):
        return False, self.reason

    def supports(self, kernel):
        return False


_MODULES = [
    "numpy_ref",
    "mlx_ops",
    "mlx_metal",
    "torch_mps",
    "torch_compile",
    "tinygrad",
    "triton_msl",
    "tilelang",
    "mojo",
    "numba_metal",
]


def load_backends() -> List[Backend]:
    """Import every backend module. Import failures become UnavailableBackends."""
    out = []
    for mod in _MODULES:
        try:
            m = importlib.import_module(f"arena.backends.{mod}")
            out.append(m.BACKEND)
        except Exception as e:  # pragma: no cover - depends on environment
            out.append(UnavailableBackend(mod, mod, f"import failed: {type(e).__name__}: {e}"))
    return out


def get_backend(name: str) -> Backend:
    for b in load_backends():
        if b.name == name:
            return b
    raise KeyError(name)

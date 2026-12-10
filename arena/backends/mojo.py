"""Mojo on the Apple GPU: kernels in mojo_src/arena_mojo.mojo, called from Python.

The .mojo file is compiled into a Python extension module by `mojo.importer`
(`mojo build --emit shared-lib`, cached in mojo_src/__mojocache__). A `Runner`
owns one Mojo `DeviceContext` and its fp32 device buffers. `prepare()` uploads
the inputs and allocates the outputs (outside timing); each timed call is one
kernel launch (enqueue, no sync), like the TileLang and numba-metal backends.

Runs from its own venv (Mojo's wheels pin their own dependencies):
    uv venv .venv-mojo --python 3.12 && uv pip install --python .venv-mojo/bin/python mojo modular
    uv pip install --python .venv-mojo/bin/python -e . pytest
Needs full Xcode plus `xcodebuild -downloadComponent MetalToolchain`: Mojo links
GPU kernels into a .metallib with Apple's offline Metal compiler.

History: before the Metal toolchain was installed (2026-12-09) every GPU kernel
build failed with `xcrun: error: unable to find utility "metal"`.
"""

import os
import sys

import numpy as np

from arena.backends.base import Backend
from arena.kernels import adamw_scalars

_SRC = os.path.join(os.path.dirname(__file__), "mojo_src")
_RUNNER = None
_MOD = None
_ERR = None


def _runner():
    global _RUNNER, _MOD, _ERR
    if _RUNNER is None and _ERR is None:
        try:
            import mojo.importer  # noqa: F401  (installs the .mojo import hook)

            if _SRC not in sys.path:
                sys.path.insert(0, _SRC)
            import arena_mojo

            _MOD = arena_mojo
            _RUNNER = arena_mojo.Runner()
        except Exception as e:  # not installed, toolchain missing, build error
            _ERR = f"{type(e).__name__}: {str(e).strip()[:600]}"
    return _RUNNER


def _f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


class MojoBackend(Backend):
    name = "mojo"
    label = "Mojo (Apple GPU via DeviceContext)"
    kind = "third_party"
    kernels = ("softmax", "softmax_bwd", "cross_entropy", "adamw_step")
    notes = {
        "cross_entropy": "loss rows on GPU; the final mean over T rows is taken on the host (not timed)",
    }

    def __init__(self):
        self._key = None

    def available(self):
        r = _runner()
        if r is None:
            return False, _ERR or "Mojo runner unavailable"
        return True, ""

    def supports(self, kernel):
        return kernel in self.kernels

    def _up(self, a):
        a = _f32(a)
        return _RUNNER.upload(a.ctypes.data, a.size)

    def prepare(self, spec, cfg, inputs):
        r = _runner()
        key = (spec.name, tuple(sorted(cfg.items())))
        if key != self._key:  # a new row: the previous row's buffers are no longer used
            r.free_all()
            self._key = key
        k = spec.name
        if k == "softmax":
            R, C = cfg["R"], cfg["C"]
            x, y = self._up(inputs["x"]), r.alloc(R * C)
            outs = {"out": (y, (R, C))}

            def run():
                r.softmax((x, y, R, C))
                return outs
        elif k == "softmax_bwd":
            R, C = cfg["R"], cfg["C"]
            y, dy, dx = self._up(inputs["y"]), self._up(inputs["dy"]), r.alloc(R * C)
            outs = {"dx": (dx, (R, C))}

            def run():
                r.softmax_bwd((y, dy, dx, R, C))
                return outs
        elif k == "cross_entropy":
            T, V = cfg["T"], cfg["V"]
            lg, tg = self._up(inputs["logits"]), self._up(inputs["targets"].astype(np.float32))
            rows, grad = r.alloc(T), r.alloc(T * V)
            outs = {"loss": (rows, (T,), "mean"), "dlogits": (grad, (T, V))}

            def run():
                r.cross_entropy((lg, tg, rows, grad, T, V))
                return outs
        elif k == "adamw_step":
            N = cfg["N"]
            p, g, m, v = (self._up(inputs[n]) for n in ("p", "g", "m", "v"))
            hp = self._up(np.array(adamw_scalars(), np.float32))
            po, mo, vo = r.alloc(N), r.alloc(N), r.alloc(N)
            outs = {"p": (po, (N,)), "m": (mo, (N,)), "v": (vo, (N,))}

            def run():
                r.adamw((p, g, m, v, po, mo, vo, hp, N))
                return outs
        else:
            raise NotImplementedError(k)
        r.sync()
        return run

    def sync(self):
        if _RUNNER is not None:
            _RUNNER.sync()

    def to_numpy(self, outputs):
        res = {}
        for name, spec in outputs.items():
            idx, shape = spec[0], spec[1]
            a = np.empty(shape, np.float32)
            _RUNNER.download(idx, a.ctypes.data)
            res[name] = np.float32(a.mean()) if len(spec) > 2 and spec[2] == "mean" else a
        return res


BACKEND = MojoBackend()

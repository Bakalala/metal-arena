"""CPU reference backend: runs the numpy reference itself. Always available.

Useful as a harness sanity check and as a CPU baseline; it is not a GPU result.
"""

from arena.backends.base import Backend
from arena.kernels import REGISTRY


class NumpyBackend(Backend):
    name = "numpy"
    label = "NumPy reference (CPU, fp32)"
    kind = "reference"
    kernels = tuple(REGISTRY)

    def prepare(self, kernel, cfg, inputs):
        return lambda: kernel.reference(inputs, cfg)

    def to_numpy(self, outputs):
        return outputs


BACKEND = NumpyBackend()

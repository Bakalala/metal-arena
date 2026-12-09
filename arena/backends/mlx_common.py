"""Shared helpers for MLX-based backends."""

from __future__ import annotations

import numpy as np


def mlx_available():
    try:
        import mlx.core as mx
    except Exception as e:
        return False, f"mlx not importable: {e}"
    try:
        if mx.default_device() != mx.gpu or not mx.metal.is_available():
            return False, "MLX Metal GPU not available (CPU-only MLX build)"
    except Exception as e:
        return False, f"MLX Metal check failed: {e}"
    return True, ""


def to_mx(inputs):
    import mlx.core as mx

    arrs = {k: mx.array(v) for k, v in inputs.items()}
    mx.eval(*arrs.values())
    return arrs


class MLXMixin:
    """run() returns a dict of lazy arrays after mx.async_eval; sync() waits.
    run.many(n) queues n calls into a single evaluation (used for timing)."""

    def sync(self):
        import mlx.core as mx

        mx.synchronize()

    def to_numpy(self, outputs):
        import mlx.core as mx

        mx.eval(*outputs.values())
        return {k: np.array(v.astype(mx.float32)) if v.dtype in (mx.float16, mx.bfloat16) else np.array(v)
                for k, v in outputs.items()}

    @staticmethod
    def wrap(fn):
        """Turn fn() -> dict of lazy arrays into run() that schedules evaluation."""
        import mlx.core as mx

        def run():
            out = fn()
            mx.async_eval(*out.values())
            return out

        def many(n):
            # Queue n independent calls into one graph evaluation. This is how
            # MLX is used in practice (one eval per step/token), and it avoids
            # charging every op the fixed per-eval cost.
            outs = [fn() for _ in range(n)]
            mx.async_eval(*[v for o in outs for v in o.values()])
            return outs

        run.many = many
        return run

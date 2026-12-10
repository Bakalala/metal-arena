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
    run.fn / run.submit let the harness queue many calls into one evaluation."""

    def sync(self):
        import mlx.core as mx

        mx.synchronize()

    def peak_memory(self, run):
        import mlx.core as mx

        # MLX's buffer reuse differs from call to call (we saw 627-894 MiB for
        # the same fused linear_cross_entropy), so report the worst of 3 calls.
        peak = 0
        for _ in range(3):
            mx.synchronize()
            mx.clear_cache()
            mx.reset_peak_memory()
            base = mx.get_active_memory()
            out = run()
            mx.eval(*out.values())
            peak = max(peak, mx.get_peak_memory() - base)
            del out
        return peak, "mlx peak active memory above inputs (outputs included), worst of 3 calls"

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

        def submit(outs):
            # Evaluate many calls' outputs in one graph evaluation. This is how
            # MLX is used in practice (one eval per step/token), and it avoids
            # charging every op the fixed per-eval cost.
            mx.async_eval(*[v for o in outs for v in o.values()])

        run.fn = fn
        run.submit = submit
        return run

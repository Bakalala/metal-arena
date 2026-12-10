"""Every available backend x every supported kernel x the quick config must be correct.

GPU backends that are unavailable on this machine (e.g. Linux CI) are skipped.
"""

import pytest

from arena.backends import load_backends
from arena.harness import bench_one
from arena.kernels import REGISTRY

BACKENDS = load_backends()
CASES = [(b, k) for b in BACKENDS for k in REGISTRY]


@pytest.mark.parametrize("backend,kernel", CASES, ids=[f"{b.name}-{k}" for b, k in CASES])
def test_quick_correctness(backend, kernel):
    ok, reason = backend.available()
    if not ok:
        pytest.skip(f"{backend.name} unavailable: {reason}")
    if not backend.supports(kernel):
        pytest.skip(f"{backend.name} does not implement {kernel}")
    r = bench_one(REGISTRY[kernel], "quick", backend, timing=False)
    assert r["status"] == "ok", r.get("message") or r.get("correctness")


@pytest.mark.parametrize("name", ["mlx_metal", "triton_msl"])
def test_fused_linear_cross_entropy_multi_chunk(name, monkeypatch):
    """The quick config fits in one chunk; force several (including a ragged last one)."""
    backend = next(b for b in BACKENDS if b.name == name)
    ok, reason = backend.available()
    if not ok:
        pytest.skip(reason)
    monkeypatch.setattr(type(backend), "FLCE_CHUNK", 24)  # 64 tokens -> 24 + 24 + 16
    r = bench_one(REGISTRY["linear_cross_entropy"], "quick", backend, timing=False)
    assert r["status"] == "ok", r.get("message") or r.get("correctness")


@pytest.mark.parametrize("name", ["mlx_metal", "triton_msl"])
def test_fused_linear_cross_entropy_loss_exact(name):
    """Regression: the Triton FLCE writes dlogits in place over the logits chunk.
    An earlier kernel read the target logit with a separate load that could be
    scheduled after those stores, so the loss was intermittently off by up to
    ~8e-4: inside the normal loss tolerance (rtol 1e-4 of ~10.4), so the quick
    test did not catch it. Check the loss tightly, over several calls."""
    import numpy as np

    backend = next(b for b in BACKENDS if b.name == name)
    ok, reason = backend.available()
    if not ok:
        pytest.skip(reason)
    spec = REGISTRY["linear_cross_entropy"]
    cfg = dict(T=2048, D=256, V=32000)
    inputs = spec.make_inputs(cfg, 0)
    ref = float(spec.reference(inputs, cfg)["loss"])
    run = backend.prepare(spec, cfg, inputs)
    errs = []
    for _ in range(10):
        out = run()
        backend.sync()
        errs.append(abs(float(backend.to_numpy(out)["loss"]) - ref))
    assert max(errs) < 2e-5, errs


def test_mlx_metal_flce_all_modes():
    """All three linear_cross_entropy modes, at a shape (V, D multiples of 64,
    two chunks) where "inplace_gemm" really uses the simdgroup-matrix kernel."""
    import numpy as np

    from arena.harness import check

    backend = next(b for b in BACKENDS if b.name == "mlx_metal")
    ok, reason = backend.available()
    if not ok:
        pytest.skip(reason)
    spec = REGISTRY["linear_cross_entropy"]
    cfg = dict(T=512, D=128, V=1024)
    inputs = spec.make_inputs(cfg, 0)
    ref = spec.reference(inputs, cfg)
    for mode in ("chunked", "inplace", "inplace_gemm"):
        type(backend).FLCE_MODE = mode
        try:
            out = backend.prepare(spec, cfg, inputs)()
            backend.sync()
            res = check(spec, backend.to_numpy(out), ref)
        finally:
            type(backend).FLCE_MODE = "inplace_gemm"
        assert res["passed"], (mode, res)

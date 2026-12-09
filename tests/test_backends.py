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

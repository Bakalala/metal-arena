import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Tests of our own Metal kernels need a Metal GPU; CI installs mlx[cpu] on Linux.
_METAL_ONLY = ("test_attention.py", "test_attention_dev.py", "test_fused.py", "test_cce.py",
               "test_cce_dev.py")


def pytest_collection_modifyitems(config, items):
    try:
        import mlx.core as mx

        has_metal = mx.metal.is_available()
    except Exception:  # noqa: BLE001
        has_metal = False
    if has_metal:
        return
    skip = pytest.mark.skip(reason="needs a Metal GPU (custom Metal kernels)")
    for item in items:
        if item.fspath.basename in _METAL_ONLY:
            item.add_marker(skip)

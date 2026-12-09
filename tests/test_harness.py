"""End-to-end harness with the numpy backend (works on Linux CI)."""

import json

import numpy as np

from arena import cli
from arena.backends.numpy_ref import BACKEND as NP
from arena.harness import bench_one, check
from arena.kernels import REGISTRY
from arena.report import markdown


def test_bench_one_numpy_with_timing_and_roofline():
    ceil = {"peak_bw_gbps": 100.0, "peak_tflops_fp16": 4.0, "peak_tflops_fp32": 3.0}
    r = bench_one(REGISTRY["softmax"], "quick", NP, ceilings=ceil, reps=3, warmup=1)
    assert r["status"] == "ok"
    assert r["timing"]["median_s"] > 0
    m = r["metrics"]
    assert m["bound"] == "memory" and 0 < m["pct_of_roofline"]


def test_check_flags_wrong_output():
    spec = REGISTRY["softmax"]
    i = spec.inputs("quick")
    ref = spec.reference(i, spec.configs["quick"])
    bad = {"out": ref["out"] + 1e-2}
    assert not check(spec, bad, ref)["passed"]
    assert check(spec, ref, ref)["passed"]


def test_incorrect_backend_gets_no_timing():
    class Wrong:
        name, notes = "wrong", {}

        def available(self):
            return True, ""

        def supports(self, k):
            return True

        def prepare(self, spec, cfg, inputs):
            return lambda: {"out": np.zeros((cfg["R"], cfg["C"]), np.float32)}

        def sync(self):
            pass

        def to_numpy(self, o):
            return o

    r = bench_one(REGISTRY["softmax"], "quick", Wrong())
    assert r["status"] == "incorrect" and "timing" not in r


def test_cli_quick_run_and_report(tmp_path):
    out = tmp_path / "r.json"
    rc = cli.main(["run", "--quick", "--backends", "numpy", "--with-numpy", "--out", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["machine"]["chip"]
    assert all(r["status"] == "ok" for r in data["results"])
    assert len(data["results"]) == len(REGISTRY)
    md = markdown(data, include_numpy=True)
    assert "softmax" in md and "cross_entropy" in md

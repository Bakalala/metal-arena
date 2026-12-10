import json

from arena.report import markdown, median_of_runs


def _run(tmp_path, i, t, swap=False, status="ok", mem=100):
    r = {"kernel": "softmax", "config": "prefill", "backend": "mlx_ops", "category": "inference", "status": status}
    if status == "ok":
        r["timing"] = {"median_s": t, "min_s": t, "max_s": t, "swap_suspect": swap}
        r["memory"] = {"peak_extra_bytes": mem, "method": "x"}
    d = {"timestamp": f"t{i}", "machine": {"chip": "Apple M4", "os": "macOS", "packages": {}},
         "ceilings": {}, "backends": {"mlx_ops": "MLX"}, "results": [r]}
    p = tmp_path / f"run{i}.json"
    p.write_text(json.dumps(d))
    return p


def test_median_of_runs_picks_middle_run_and_flags(tmp_path):
    paths = [_run(tmp_path, 1, 3.0, mem=100), _run(tmp_path, 2, 1.0, swap=True, mem=300), _run(tmp_path, 3, 2.0, mem=200)]
    d = median_of_runs(paths)
    (r,) = d["results"]
    assert r["timing"]["median_s"] == 2.0
    assert r["timing"]["runs_median_s"] == [3.0, 1.0, 2.0]
    assert abs(r["timing"]["runs_spread_pct"] - 200.0) < 1e-9
    assert r["timing"]["swap_suspect"] is True  # any run swapped
    assert r["memory"]["peak_extra_bytes"] == 300  # worst run
    assert "median of 3 full runs" in markdown(d)


def test_median_of_runs_keeps_failure(tmp_path):
    paths = [_run(tmp_path, 1, 1.0), _run(tmp_path, 2, 1.0, status="incorrect"), _run(tmp_path, 3, 1.0)]
    (r,) = median_of_runs(paths)["results"]
    assert r["status"] == "incorrect"

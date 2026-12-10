"""Microbenchmark for the in-place dW += g^T h kernel used by mlx_metal's
fused linear + cross-entropy (GEMM_TN_ACC), against MLX's addmm.

Also times the same kernel with the UNROLL pragmas disabled, which is the
reason they are there. Usage: python scripts/gemm_tn_bench.py [chunk ...]
"""
import sys
import time

import mlx.core as mx

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from arena.backends.mlx_metal import GEMM_TN_ACC  # noqa: E402

V, D = 32000, 2048
HDR = "#include <metal_simdgroup_matrix>\nusing namespace metal;\n"


def bench(f, n=7):
    f()
    mx.synchronize()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        mx.synchronize()
        ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2]


def main():
    kernels = {
        "ours (unrolled)": mx.fast.metal_kernel(
            name="gtn_unroll", input_names=["dW", "g", "h"], output_names=["done"], source=GEMM_TN_ACC,
            header=HDR + '#define UNROLL _Pragma("clang loop unroll(full)")\n'),
        "ours, no unroll pragmas": mx.fast.metal_kernel(
            name="gtn_plain", input_names=["dW", "g", "h"], output_names=["done"], source=GEMM_TN_ACC,
            header=HDR + "#define UNROLL\n"),
    }
    for c in [int(a) for a in sys.argv[1:]] or [256, 512]:
        g = mx.random.normal((c, V)) * 0.01
        h = mx.random.normal((c, D))
        dW = mx.zeros((V, D))
        mx.eval(g, h, dW)
        flops = 2 * c * V * D
        rows = {"MLX addmm": bench(lambda: mx.eval(mx.addmm(dW, g.T, h)))}
        for name, k in kernels.items():
            def run(dst=dW, k=k):
                (d,) = k(inputs=[dst, g, h], template=[("V", V), ("D", D), ("c", c)],
                         grid=(D // 64 * 128, V // 64, 1), threadgroup=(128, 1, 1),
                         output_shapes=[(1,)], output_dtypes=[mx.float32])
                mx.eval(d)
            rows[name] = bench(run)
            z = mx.zeros((V, D))
            mx.eval(z)
            run(z)
            assert mx.allclose(z, g.T @ h, atol=1e-4).item(), name
        for name, t in rows.items():
            print(f"chunk {c:5d}  {name:25s} {t * 1e3:7.1f} ms  {flops / t / 1e12:.2f} TFLOP/s")


if __name__ == "__main__":
    main()

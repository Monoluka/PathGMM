"""Compare regenerated UCI6 inputs to archived label-free caches."""

import numpy as np
from threadpoolctl import threadpool_limits
from check_data import ROOT, load, files
from train import digest
import graph


def compare():
    views, _, k = load("UCI6", "cpu")
    cache = graph.inputs(
        views, k, ROOT / "cache" / "UCI6" / (digest(files("UCI6")[0]) + "-v1.npz")
    )
    ref = ROOT / "data" / "reference" / "UCI6"
    with np.load(ref / "graph_support2.npz") as original:
        for key in ["src", "dst", "weight"]:
            np.testing.assert_allclose(cache[key], original[key], rtol=1e-7, atol=1e-10)
    with np.load(ref / "raw_unaligned.npz") as original:
        from scipy.optimize import linear_sum_assignment

        q = original["probabilities"]
        assert cache["raw"].shape == q.shape
        for i, (a, b) in enumerate(zip(cache["raw"], q)):
            src, dst = linear_sum_assignment(-(a.T @ b))
            np.testing.assert_allclose(
                a[:, src], b[:, dst], rtol=1e-5, atol=1e-6, err_msg=f"view {i + 1}"
            )
    print("UCI6 reference cache comparison PASS")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        compare()

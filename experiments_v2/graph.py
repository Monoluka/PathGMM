"""Build archived inputs only for check_reference.py."""

import os
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize


def knn(x):
    n = len(x)
    index = NearestNeighbors(n_neighbors=11).fit(x)
    rows, distances = [], []
    for start in range(0, n, 512):
        ds, ids = index.kneighbors(x[start : start + 512])
        for i, (d, row) in enumerate(zip(ds, ids), start):
            rows.append(row[row != i][:10])
            distances.append(d[row != i][:10][-1])
    matrix = sparse.csr_matrix(
        (np.ones(n * 10, bool), (np.repeat(np.arange(n), 10), np.ravel(rows))),
        shape=(n, n),
    )
    ds = np.array(distances)
    return matrix, np.median(ds[ds > 1e-12]) if np.any(ds > 1e-12) else 1.0


def mutual(x, adj, sigma):
    a, b = sparse.triu(adj.multiply(adj.T), 1, format="csr").nonzero()
    return (
        a.astype("int64"),
        b.astype("int64"),
        np.exp(-np.square(x[a] - x[b]).sum(1) / (2 * sigma**2)),
    )


def inputs(views, k, path):
    if not path.exists():
        raw = []
        n = len(views[0])
        support = sparse.csr_matrix((n, n))
        total = support.copy()
        for i, v in enumerate(views):
            x = StandardScaler().fit_transform(v.cpu().numpy().astype(float))
            x = PCA(min(32, x.shape[1]), svd_solver="full").fit_transform(x)
            gm = GaussianMixture(
                k,
                n_init=5,
                max_iter=1000,
                tol=1e-4,
                reg_covar=1e-4,
                random_state=410000 + i,
            )
            raw.append(gm.fit(x).predict_proba(x))
            x = normalize(x)
            a, b, w = mutual(x, *knn(x))
            support += sparse.csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
            total += sparse.csr_matrix((w, (a, b)), shape=(n, n))
        a, b = (support >= 2).nonzero()
        w = (
            np.asarray(total[a, b]).ravel() / np.asarray(support[a, b]).ravel()
            if len(a)
            else np.empty(0)
        )
        keep = w >= 0.5
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.npz")
        np.savez(
            tmp,
            raw=np.stack(raw),
            src=a[keep].astype("int64"),
            dst=b[keep].astype("int64"),
            weight=w[keep],
        )
        tmp.replace(path)
    with np.load(path) as f:
        return dict(f)

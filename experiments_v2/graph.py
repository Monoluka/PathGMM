"""Sparse equivalent of the historical geometry and input correction."""

import os
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize
import torch
from torch.nn.functional import normalize as unit
from experiments import run_path_generated_contrast as old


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


def geometry(means, mu):
    x = unit(mu.double(), dim=1).cpu().numpy()
    adj, sigma = knn(x)
    a, b, w = mutual(x, adj, sigma)
    supported = np.zeros(len(a), bool)
    for mean in means:
        g, _ = knn(unit(mean.double(), dim=1).cpu().numpy())
        if len(a):
            supported |= np.asarray(g.maximum(g.T)[a, b]).ravel()
    keep = supported & (w >= 0.5)
    return (a[keep], b[keep], w[keep]), adj.maximum(adj.T)


def negative(lp, agree, near, seed, v):
    n = len(lp)
    dev = lp.device
    p = lp.exp()
    conf, labels = p.max(1)
    reliable = (conf >= 0.9) & (agree >= max(v - 1, v // 2 + 1))
    rng = torch.Generator().manual_seed(seed + 92001)
    edges = []
    for start in range(0, n, 512):
        sl = slice(start, start + 512)
        scores = torch.rand((len(p[sl]), n), generator=rng).to(dev)
        ok = reliable[sl, None] & reliable[None, :]
        ok &= labels[sl, None] != labels[None, :]
        ok &= p[sl] @ p.T <= 1.0 - 0.9
        ok &= ~torch.from_numpy(near[sl].toarray()).to(dev)
        values, b = scores.masked_fill_(~ok, -1.0).topk(min(n, 20), 1)
        a = torch.arange(start, start + len(b), device=dev)[:, None].expand_as(b)
        edges.append((torch.minimum(a, b) * n + torch.maximum(a, b))[values >= 0])
    keys = torch.unique(torch.cat(edges), sorted=True).cpu().numpy()
    return keys // n, keys % n, np.ones(len(keys))


@torch.no_grad()
def infer(model, prior, views, seed, cache, step, raw_start, neighbor_start):
    parts = [
        old.e.posterior(model, prior, [x[s : s + 2048] for x in views])
        for s in range(0, len(views[0]), 2048)
    ]
    lp, agree, mu, lv, _ = [torch.cat(t) for t in zip(*parts)]
    means = [
        torch.cat([enc(x).chunk(2, 1)[0] for x in view.split(2048)])
        for enc, view in zip(model.encoders, views)
    ]
    pos, near = geometry(means, mu)
    neg = negative(lp, agree, near, seed, len(views))
    trace = dict(logp=lp.cpu().numpy(), agreement=agree.cpu().numpy())
    for name, pair in [("pos", pos), ("neg", neg)]:
        trace.update(
            {name + "_" + k: x for k, x in zip(("src", "dst", "weight"), pair)}
        )
    # Legacy solver uses process-local globals. One run per subprocess.
    legacy = old.original
    legacy.r.RAW = cache["raw"]
    legacy.r.CONFIG = dict(votes=len(views) // 2 + 1, mix=1.0)
    legacy.GRAPH = cache
    legacy.CHOICE = dict(mode="anchor", threshold=0.95)
    legacy.ACTIVE = step >= neighbor_start
    r, stats = legacy.solve_epoch(trace, 101 if step >= raw_start else 1)
    if not stats["converged"]:
        raise ArithmeticError(stats)
    metrics = dict(
        positive_edges=len(pos[0]),
        negative_edges=len(neg[0]),
        raw=int(stats["gated_rows"]),
        corrected=int(stats.get("selected_rows", 0)),
    )
    return lp, mu, lv, torch.as_tensor(r, device=mu.device), metrics

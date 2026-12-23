import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.cluster import KMeans
from path_gmm import PathGMM
from gmm_patches.path_direct_init import direct_kmeans_2xm
from pairs import EpochContext, component_scales

# Keep the original IDs so paired results remain identifiable.
ARMS = dict(
    E0="", E2="B", E4="C", E6_BC="BC",
    E7_C1="FC", E8_C2="MC", E9_BC1="BFC", E10_BC2="BMC",
    E11_F="F", E12_BF="BF",
)


def mean_contrast(means, mu, temp):
    """C2. Gradients reach both the individual and the fused posterior means."""
    r = F.normalize(torch.stack(means), dim=-1)
    logits = r @ F.normalize(mu, dim=-1).T / temp
    target = torch.arange(len(mu), device=mu.device).repeat(len(means))
    return F.cross_entropy(logits.flatten(0, 1), target)


class AttentionFusion(nn.Module):
    """C1. Embed pretrained posterior coordinates in a shared feature space."""

    def __init__(self, model, dim, seed):
        super().__init__()
        if dim <= 20:
            raise ValueError("Attention fusion requires --projection-dim > 20")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 8117)
            self.extra = nn.ModuleList(
                nn.Linear(enc[-1].in_features, dim - 20) for enc in model.encoders
            )
            self.query = nn.Linear(dim, dim, bias=False)
            self.key = nn.Linear(dim, dim, bias=False)
            self.shared = nn.Linear(dim, 20)
            self.project = nn.ModuleList(
                nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
                for _ in model.encoders
            )
            # Uniform attention offset and zero residual preserve the AE at step 0.
            nn.init.zeros_(self.query.weight)
            nn.init.zeros_(self.shared.weight)
            nn.init.zeros_(self.shared.bias)

    def forward(self, model, x):
        h = [enc[:-1](v) for enc, v in zip(model.encoders, x)]
        params = [enc[-1](a).chunk(2, 1) for enc, a in zip(model.encoders, h)]
        features = [
            torch.cat((m, l.exp(), layer(a)), 1)
            for (m, l), layer, a in zip(params, self.extra, h)
        ]
        stack = torch.stack(features, dim=1)
        t = F.layer_norm(stack, (stack.size(-1),))
        scores = self.query(t) @ self.key(t).transpose(1, 2)
        weights = (scores / t.size(-1)**0.5 + model.view_logits).softmax(-1).mean(1)
        fused = sum(w[:, None] * a for w, a in zip(weights.unbind(1), features))
        dm, dl = self.shared(fused).chunk(2, 1)
        mu = fused[:, :10] + dm
        lv = fused[:, 10:20].log() + dl
        return features, weights, mu, lv, fused

    def contrast(self, features, fused, temp):
        r = F.normalize(torch.stack([p(a) for p, a in zip(self.project, features)]), dim=-1)
        target = F.normalize(fused, dim=-1)
        sim = r @ target.T
        labels = torch.arange(len(fused), device=fused.device).repeat(len(features))
        losses = F.cross_entropy(
            sim.flatten(0, 1) / temp, labels, reduction="none"
        ).view(len(features), -1).mean(1)
        # Biased squared MMD with unit-bandwidth RBF on unit vectors.
        rr = (r @ r.transpose(1, 2) - 1).exp().mean((1, 2))
        hh = (target @ target.T - 1).exp().mean()
        rh = (sim - 1).exp().mean((1, 2))
        return ((-(rr + hh - 2 * rh)).softmax(0) * losses).sum()


class Prior(PathGMM):
    """Only valid components have logits. Last second-layer transform can be unpaired."""

    def __init__(self, k):
        super().__init__(10, 2, (k + 1) // 2)
        self.k = k
        self.path_logits = nn.Parameter(torch.zeros(k, dtype=torch.double))

    def path_parameters(self):
        return tuple(t[: self.k] for t in super().path_parameters())

    @torch.no_grad()
    def initialize(self, z, seed):
        if self.k % 2 == 0:
            state, _ = direct_kmeans_2xm(z, seed, self.k)
            for key in (
                "first_biases",
                "second_biases",
                "second_transforms",
                "first_transforms",
            ):
                getattr(self, key).copy_(torch.from_numpy(state[key]))
            return
        # Minimum weight maximum-cardinality matching leaves one singleton.
        import networkx as nx

        c = (
            KMeans(self.k, n_init=20, random_state=seed)
            .fit(z.astype(float))
            .cluster_centers_
        )
        d = np.linalg.norm(c[:, None] - c[None], axis=-1)
        i, j = np.triu_indices(self.k, 1)
        if d[i, j].min() < 1e-10:
            raise ValueError("coincident KMeans centers")
        graph = nx.Graph()
        graph.add_weighted_edges_from(
            zip(i, j, np.log(d[i, j] / np.median(d[i, j])) ** 2)
        )
        pairs = sorted(sorted(p) for p in nx.min_weight_matching(graph))
        (single,) = set(range(self.k)) - set(np.ravel(pairs))
        ref = np.median([d[a, b] for a, b in pairs])
        self.first_biases[1, 0] = float(ref)
        self.second_biases[-1].copy_(torch.from_numpy(c[single]))
        eye = np.eye(10)
        for t, (a, b) in enumerate(pairs):
            u = eye[0] - (c[b] - c[a]) / d[a, b]
            rot = eye.copy()
            if np.linalg.norm(u) > 1e-10:
                rot -= 2 * np.outer(u, u) / (u @ u)
            rot[:, 0] *= d[a, b] / ref
            self.second_transforms[t].copy_(torch.from_numpy(rot))
            self.second_biases[t].copy_(torch.from_numpy(c[a]))
        centers = self.path_parameters()[0].cpu().numpy()
        if np.linalg.norm(centers[:, None] - c[None], axis=-1).min(0).max() > 1e-7:
            raise ArithmeticError("initial center mismatch")


def projections(model, dim, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 8117)
        return nn.ModuleList(
            nn.Sequential(
                nn.Linear(enc[-1].in_features, dim), nn.ReLU(), nn.Linear(dim, dim)
            )
            for enc in model.encoders
        )


def instance_loss(heads, hidden, weights, temp):
    r = torch.stack([head(h) for head, h in zip(heads, hidden)])
    fused = (weights[:, None, None] * r).sum(0)
    logits = F.normalize(r, dim=-1) @ F.normalize(fused, dim=-1).T / temp
    return F.cross_entropy(
        logits.flatten(0, 1), torch.arange(len(fused), device=r.device).repeat(len(r))
    )


@torch.no_grad()
def neighbors(views, k):
    indices = []
    for v in views:
        x = v.cpu()
        rows = []
        for start in range(0, len(x), 512):
            d = torch.cdist(x[start : start + 512], x)
            d[:, start:].diagonal().fill_(torch.inf)
            rows.append(d.argsort(dim=1, stable=True)[:, :k].clone())
        indices.append(torch.cat(rows))
    return torch.stack(indices, dim=1).to(views[0].device)


@torch.no_grad()
def bank(cfg, prior, p, ids):
    counts = torch.zeros_like(p)
    for v in ids.unbind(1):
        choice = p[v].mean(1).argmax(1, keepdim=True)
        counts.scatter_add_(1, choice, torch.ones_like(choice, dtype=p.dtype))
    support, target = counts.max(1)
    target[support < ids.size(1) // 2 + 1] = -1
    return EpochContext(
        component_scales(cfg, 0, prior, p), [], target, torch.full_like(target, -1)
    )

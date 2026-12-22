"""Paired DMVCVAE GMM-prior experiment on the AAAI 2020 multi-view data.

Uses the released network checkpoint, paper architecture and optimization
schedule. Cluster labels are used only after fitting, for reporting metrics.
This is a PyTorch reproduction, not the released Theano implementation.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from sklearn.cluster import KMeans
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
HCL_ROOT = ROOT.parent / "HCL-VADE"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HCL_ROOT))

from gmm_patches.path_direct_init import direct_kmeans_2xm  # noqa: E402
from vade_hcl_mvc.data import load_multiview_dataset  # noqa: E402
from vade_hcl_mvc.evaluation import evaluate_labels  # noqa: E402
from vade_hcl_mvc.models import MultiViewVaDE  # noqa: E402
from vade_hcl_mvc.pretrained import load_dmvcvae_pretrained  # noqa: E402
from vade_hcl_mvc.models.deep_gmm_prior import DeepGMMPrior  # noqa: E402
from vade_hcl_mvc.losses.vade_loss import _gmm_regularizer  # noqa: E402


class TrainablePathPrior(DeepGMMPrior):
    def __init__(self, dimension: int, clusters: int) -> None:
        super().__init__(dimension, 2, clusters // 2, covariance_floor=1e-4)
        del self._buffers["log_path_probabilities"]
        self.path_logits = torch.nn.Parameter(torch.zeros(clusters, dtype=torch.float64))

    @property
    def log_path_probabilities(self):
        return F.log_softmax(self.path_logits, dim=0)


class FullCovPrior(torch.nn.Module):
    """Untied full-covariance GMM, initialized to the same mixture as paths."""

    log_joint = DeepGMMPrior.log_joint
    responsibilities = DeepGMMPrior.responsibilities
    vae_regularizer = DeepGMMPrior.vae_regularizer

    def __init__(self, dimension: int, clusters: int):
        super().__init__()
        self.dimension = dimension
        self.covariance_floor = 1e-4
        self.means = torch.nn.Parameter(torch.zeros(clusters, dimension, dtype=torch.float64))
        self.transforms = torch.nn.Parameter(torch.eye(dimension, dtype=torch.float64)
                                             .repeat(clusters, 1, 1))
        self.path_logits = torch.nn.Parameter(torch.zeros(clusters, dtype=torch.float64))

    @property
    def log_path_probabilities(self):
        return F.log_softmax(self.path_logits, dim=0)

    def path_parameters(self):
        covariance = self.transforms @ self.transforms.transpose(-1, -2)
        covariance = covariance + self.covariance_floor * torch.eye(
            self.dimension, device=covariance.device, dtype=covariance.dtype)
        return self.means, covariance, torch.linalg.cholesky(covariance)

    @torch.no_grad()
    def initialize_from_path(self, path_prior):
        means, _, _ = path_prior.path_parameters()
        transforms = torch.einsum("jdh,ihk->ijdk", path_prior.second_transforms,
                                  path_prior.first_transforms).reshape(
                                      len(means), self.dimension, self.dimension)
        self.means.copy_(means)
        self.transforms.copy_(transforms)
        self.path_logits.copy_(path_prior.path_logits)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def data_spec(name: str) -> dict:
    specs = {
        "uci6": dict(path="data/handwritten.mat", checkpoint="UCI6.h5",
                     clusters=10, epochs=100, alpha=0.1, gmm_lr=0.002,
                     activation="sigmoid", decay=0.9, feature_range="[0,1]"),
        "orl3": dict(path="data/ORL_mtv.mat", checkpoint="ORL3.h5",
                     clusters=40, epochs=50, alpha=5.0, gmm_lr=0.05,
                     activation="linear", decay=1.0, feature_range="[-1,1]"),
    }
    return specs[name]


def read_data(name: str, device: torch.device):
    spec = data_spec(name)
    path = HCL_ROOT / spec["path"]
    views, labels = load_multiview_dataset(path, dataset=name)
    if name == "orl3":
        # The released ORL3 loader uses per-feature [-1,1] scaling.
        views = [2.0 * x - 1.0 for x in views]
    if labels is None:
        raise ValueError("Reporting labels are required")
    return [torch.as_tensor(x, dtype=torch.float32, device=device) for x in views], labels


@torch.no_grad()
def encode_all(model, views):
    return model.encode(views)[3:]


def initialize_priors(model, path_prior, z_init: np.ndarray, seed: int):
    k = path_prior.num_paths
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(z_init)
    with torch.no_grad():
        model.gmm.means.copy_(torch.as_tensor(km.cluster_centers_, dtype=torch.float32,
                                               device=model.gmm.means.device))
        model.gmm.log_vars.zero_()
        model.gmm.mixture_logits.zero_()
    state, diagnostic = direct_kmeans_2xm(z_init, seed, k)
    with torch.no_grad():
        for name, key in (("first_transforms", "first_transforms"),
                          ("first_biases", "first_biases"),
                          ("second_transforms", "second_transforms"),
                          ("second_biases", "second_biases"),
                          ("path_logits", "logits")):
            target = getattr(path_prior, name)
            target.copy_(torch.as_tensor(state[key], dtype=target.dtype,
                                         device=target.device))
    return diagnostic


def forward_loss(model, prior, batch, alpha: float, kind: str):
    _, _, _, mu, logvar = model.encode(batch)
    z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
    recon = sum(F.mse_loss(decoder(z), x, reduction="none").sum(1).mean()
                for decoder, x in zip(model.decoders, batch))
    if kind == "ordinary":
        logq = torch.log_softmax(prior.mixture_logits, dim=0)
        delta = z[:, None, :] - prior.means[None, :, :]
        logits = logq[None, :] - 0.5 * (
            prior.log_vars[None, :, :] + delta.square()
            / prior.log_vars.exp()[None, :, :]).sum(-1)
        gamma = torch.softmax(logits, dim=1)
        reg = _gmm_regularizer(mu, logvar, gamma, prior)
    else:
        gamma = prior.responsibilities(z)
        reg = prior.vae_regularizer(mu, logvar, gamma)
    return recon + alpha * reg


@torch.no_grad()
def report(model, prior, views, labels, kind: str, eval_epsilon, k: int, seed: int,
           include_kmeans: bool = True):
    model.eval()
    mu, logvar = encode_all(model, views)
    z = mu + eval_epsilon * torch.exp(0.5 * logvar)
    if kind == "ordinary":
        delta = z[:, None, :] - prior.means[None, :, :]
        logits = F.log_softmax(prior.mixture_logits, dim=0)[None, :] - 0.5 * (
            prior.log_vars[None, :, :] + delta.square()
            / prior.log_vars.exp()[None, :, :]).sum(-1)
        predicted = logits.argmax(dim=1)
    else:
        predicted = prior.log_joint(z).argmax(dim=1)
    primary = evaluate_labels(predicted.cpu().numpy(), labels)
    secondary = None
    if include_kmeans:
        mu_np = mu.cpu().numpy()
        mu_kmeans = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(mu_np)
        secondary = evaluate_labels(mu_kmeans, labels)
    if kind != "ordinary" and hasattr(prior, "active_mask"):
        counts = torch.bincount(predicted, minlength=len(prior.active_mask))[prior.active_mask].cpu().tolist()
    else:
        counts = torch.bincount(predicted, minlength=k).cpu().tolist()
    return {"posterior_sampled_z": primary, "kmeans_mu": secondary,
            "cluster_counts": counts}


def run_seed(name: str, seed: int, epochs: int | None, out: Path, device,
             arms: list[str]):
    seed_all(seed)
    spec = data_spec(name)
    views, labels = read_data(name, device)
    k = spec["clusters"]
    model = MultiViewVaDE([x.shape[1] for x in views], 10, [500, 500, 2000],
                          k, spec["activation"]).to(device)
    checkpoint = HCL_ROOT / "DMVCVAE-main" / "MVCVAE_pretrain" / spec["checkpoint"]
    load_dmvcvae_pretrained(checkpoint, model)
    with torch.no_grad():
        mu, logvar = encode_all(model, views)
        generator = torch.Generator(device=device).manual_seed(seed + 40001)
        init_z = mu + torch.randn(mu.shape, device=device, generator=generator) * (
            0.5 * logvar).exp()
        generator = torch.Generator(device=device).manual_seed(seed + 60001)
        eval_epsilon = torch.randn(mu.shape, device=device, generator=generator)
    path_prior = TrainablePathPrior(10, k).to(device)
    init_diag = initialize_priors(model, path_prior, init_z.cpu().numpy(), seed)
    baseline_start = deepcopy(model.state_dict())
    path_start = deepcopy(path_prior.state_dict())
    seed_result = {"seed": seed, "dataset": name, "initialization": init_diag,
                   "pretrained_checkpoint": str(checkpoint), "arms": {}}
    for kind in arms:
        seed_all(seed + 100000)
        candidate = MultiViewVaDE([x.shape[1] for x in views], 10,
                                  [500, 500, 2000], k, spec["activation"]).to(device)
        candidate.load_state_dict(baseline_start)
        if kind == "ordinary":
            prior = candidate.gmm
            kind_key = "ordinary"
        elif kind == "full_cov":
            prior = FullCovPrior(10, k).to(device)
            prior.initialize_from_path(path_prior)
            kind_key = "path"
        else:
            prior = TrainablePathPrior(10, k).to(device)
            prior.load_state_dict(path_start)
            kind_key = "path"
        net_parameters = list(candidate.encoders.parameters()) + list(
            candidate.decoders.parameters()) + [candidate.view_logits]
        optimizer = torch.optim.Adam([
            {"params": net_parameters, "lr": 1e-4, "name": "network"},
            {"params": list(prior.parameters()), "lr": spec["gmm_lr"],
             "name": "prior"}], eps=1e-4)
        history = []
        total_epochs = spec["epochs"] if epochs is None else epochs
        initial = report(candidate, prior, views, labels, kind_key,
                         eval_epsilon, k, seed)
        started = time.perf_counter()
        for epoch in range(total_epochs):
            candidate.train()
            order = torch.randperm(len(labels), device=device)
            losses = []
            for ids in order.split(200):
                batch = [v[ids] for v in views]
                optimizer.zero_grad(set_to_none=True)
                loss = forward_loss(candidate, prior, batch, spec["alpha"], kind_key)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {kind} loss at epoch {epoch + 1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_parameters, 100.0)
                torch.nn.utils.clip_grad_norm_(prior.parameters(), 100.0)
                optimizer.step()
                losses.append(float(loss.detach()))
            if (epoch + 1) % 10 == 0:
                for group in optimizer.param_groups:
                    group["lr"] *= spec["decay"]
            if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == total_epochs:
                current = report(candidate, prior, views, labels, kind_key,
                                 eval_epsilon, k, seed)
                row = {"epoch": epoch + 1, "loss": float(np.mean(losses)),
                       **current}
                history.append(row)
                print(json.dumps({"dataset": name, "seed": seed, "arm": kind,
                                  "epoch": epoch + 1, "loss": row["loss"],
                                  **current["posterior_sampled_z"]}), flush=True)
        arm = {"initial": initial, "final": history[-1], "history": history,
               "seconds": time.perf_counter() - started}
        seed_result["arms"][kind] = arm
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}_seed{seed}.json").write_text(json.dumps(
            seed_result, indent=2), encoding="utf-8")
    return seed_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("uci6", "orl3"), default="uci6")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--arms", nargs="+", default=["ordinary", "path_2x5"],
                        help="ordinary, path_2x5, path_2x20, or full_cov")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "multiview_path_paper")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps({"device": str(device), "dataset": args.dataset,
                      "seeds": args.seeds, "epochs": args.epochs}), flush=True)
    results = [run_seed(args.dataset, seed, args.epochs, args.output, device,
                        args.arms)
               for seed in args.seeds]
    for kind in results[0]["arms"]:
        metrics = [r["arms"][kind]["final"]["posterior_sampled_z"] for r in results]
        print(json.dumps({"arm": kind, "mean": {key: float(np.mean(
            [entry[key] for entry in metrics])) for key in ("acc", "nmi", "ari")}}),
            flush=True)


if __name__ == "__main__":
    main()

"""Controlled local-consistency posterior inference for path-GMM VaDE.

This is a new posterior-regularized adaptation, not a reproduction of LCGMM's
original EM updates. The fixed graph and free posterior define one objective:
    reconstruction(theta) + alpha * G(R, theta) + lambda * local_SKL(R, W).
E optimizes only dataset-level posterior logits; M optimizes the full VaDE.
Class labels are accessed only by the reporting functions.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_multiview_path_vade_paper import (  # noqa: E402
    HCL_ROOT, TrainablePathPrior, data_spec, encode_all, forward_loss,
    initialize_priors, read_data, seed_all,
)
from vade_hcl_mvc.evaluation import evaluate_labels  # noqa: E402
from vade_hcl_mvc.models import MultiViewVaDE  # noqa: E402
from vade_hcl_mvc.pretrained import load_dmvcvae_pretrained  # noqa: E402


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def make_graph(model, views, neighbors, destination):
    """Fixed per-view latent-mean kNN graphs, unit edge mass per view.

    Row L2 normalization -> Euclidean kNN -> Gaussian edge weights using the
    median kth-neighbor distance -> symmetric maximum. Merge by arithmetic
    mean. Store unordered edges once, normalized to total weight one.
    """
    model.eval()
    per_view_mu = model.encode(views)[0]
    n = views[0].shape[0]
    count = min(neighbors, n - 1)
    if count < 1:
        raise ValueError("A graph requires at least two samples")
    graphs, metadata = [], []
    for number, latent in enumerate(per_view_mu):
        values = F.normalize(latent.double(), dim=1).cpu().numpy()
        search = NearestNeighbors(n_neighbors=count + 1, metric="euclidean")
        distances, indices = search.fit(values).kneighbors(values)
        # Remove self by its ID; do not assume self is first for duplicate rows.
        neighbor_ids, neighbor_distances = [], []
        for sample, (ids, dist) in enumerate(zip(indices, distances)):
            use = ids != sample
            neighbor_ids.append(ids[use][:count])
            neighbor_distances.append(dist[use][:count])
        neighbor_ids = np.stack(neighbor_ids)
        neighbor_distances = np.stack(neighbor_distances)
        positive = neighbor_distances[:, -1]
        positive = positive[positive > 1e-12]
        sigma = float(np.median(positive)) if len(positive) else 1.0
        weights = np.exp(-np.square(neighbor_distances) / (2 * sigma * sigma))
        directed = sparse.csr_matrix((weights.ravel(), (
            np.repeat(np.arange(n), count), neighbor_ids.ravel())), shape=(n, n))
        undirected = directed.maximum(directed.T)
        undirected.setdiag(0)
        undirected.eliminate_zeros()
        undirected /= float(undirected.sum())
        graphs.append(undirected)
        sparse.save_npz(destination / f"graph_view{number}.npz", undirected)
        metadata.append({"view": number, "neighbors": count, "sigma": sigma,
                         "undirected_edges": int(undirected.nnz // 2)})
    merged = sum(graphs[1:], graphs[0].copy()) / len(graphs)
    sparse.save_npz(destination / "graph_merged.npz", merged)
    edges = sparse.triu(merged, k=1).tocoo()
    edge_weights = edges.data / edges.data.sum()
    device = views[0].device
    graph = (torch.as_tensor(edges.row.copy(), device=device, dtype=torch.long),
             torch.as_tensor(edges.col.copy(), device=device, dtype=torch.long),
             torch.as_tensor(edge_weights.copy(), device=device, dtype=torch.float64))
    metadata = {"views": metadata, "merged_edges": int(edges.nnz),
                "source": "frozen pretrained per-view means, row L2 normalized",
                "fixed_during_training": True, "class_labels_used": False}
    save_json(destination / "graph.json", metadata)
    return graph, metadata


def gaussian_kl_matrix(prior, mu, logvar):
    """D[n,c] = KL(N(mu_n, diag(exp(logvar_n))) || path_c)."""
    means, _, chol = prior.path_parameters()
    mu, logvar = mu.double(), logvar.double()
    delta = mu[:, None] - means[None]
    solved = torch.linalg.solve_triangular(
        chol[None], delta[..., None], upper=False).squeeze(-1)
    precision = torch.cholesky_inverse(chol)
    trace = (logvar.exp()[:, None] * precision.diagonal(dim1=-2, dim2=-1)[None]).sum(-1)
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    return 0.5 * (logdet[None] - logvar.sum(-1, keepdim=True) - mu.shape[-1]
                  + trace + solved.square().sum(-1))


def local_loss(log_probabilities, graph):
    source, target, weights = graph
    probabilities = log_probabilities.exp()
    symmetric_kl = 0.5 * ((probabilities[source] - probabilities[target]) * (
        log_probabilities[source] - log_probabilities[target])).sum(-1)
    return (weights * symmetric_kl).sum()


def infer_posterior(log_initial, graph, alpha, strength, steps, warm=None):
    """Finite L-BFGS inference; fall back if optimization raises the objective.

    The exact analytic posterior is returned when lambda=0. For lambda>0,
    probability smoothing is used only for the starting point, never to alter
    the analytic model energy or the E/M losses. No balancing loss is used.
    """
    log_initial = log_initial.detach().double()
    if strength == 0:
        probabilities = log_initial.exp()
        return probabilities.detach(), {"anchor_kl": 0.0,
            "local_skl": float(local_loss(log_initial, graph)),
            "objective_before": 0.0, "objective_after": 0.0,
            "closure_evaluations": 0, "accepted": True}

    def terms(log_probability):
        probability = log_probability.exp()
        anchor = (probability * (log_probability - log_initial)).sum(-1).mean()
        local = local_loss(log_probability, graph)
        return alpha * anchor + strength * local, anchor, local

    # Keep the true model posterior as an always-feasible fallback.
    candidates = [log_initial]
    candidates.append(F.log_softmax(log_initial.clamp_min(np.log(1e-6)), dim=1))
    if warm is not None:
        candidates.append(warm.detach().double().clamp_min(1e-6).log().log_softmax(1))
    with torch.no_grad():
        initial_values = [float(terms(value)[0]) for value in candidates]
    best_index = int(np.argmin(initial_values))
    best_log = candidates[best_index].clone()
    best_value = initial_values[best_index]
    # Start at a smoothed posterior to allow movements out of tiny probabilities.
    start = candidates[best_index] if best_index > 0 else candidates[1]
    logits = torch.nn.Parameter(start.clone())
    optimizer = torch.optim.LBFGS([logits], lr=1.0, max_iter=steps,
        max_eval=steps * 2, tolerance_grad=1e-7, tolerance_change=1e-10,
        history_size=10, line_search_fn="strong_wolfe")
    evaluations = 0

    def closure():
        nonlocal evaluations, best_log, best_value
        optimizer.zero_grad(set_to_none=True)
        log_probability = logits.log_softmax(1)
        objective = terms(log_probability)[0]
        if not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite E-step objective")
        value = float(objective.detach())
        if value < best_value:
            best_log = log_probability.detach().clone()
            best_value = value
        # Rescale for numerical optimizer tolerances; the minimizer is unchanged.
        scaled = objective * len(log_initial)
        scaled.backward()
        evaluations += 1
        return scaled

    optimizer.step(closure)
    with torch.no_grad():
        final_log = logits.log_softmax(1)
        if float(terms(final_log)[0]) < best_value:
            best_log = final_log.clone()
        objective, anchor, local = terms(best_log)
    return best_log.exp().detach(), {
        "anchor_kl": float(anchor), "local_skl": float(local),
        "objective_before": initial_values[0], "objective_after": float(objective),
        "closure_evaluations": evaluations,
        "accepted": bool(float(objective) <= initial_values[0] + 1e-10)}


@torch.no_grad()
def e_step(model, prior, views, graph, alpha, strength, steps, warm=None,
           solver_scale=1.0, exact_isolated=False):
    model.eval()
    mu, logvar = encode_all(model, views)
    distance = gaussian_kl_matrix(prior, mu, logvar)
    log_initial = (prior.log_path_probabilities[None] - distance).log_softmax(1)
    # Inference must have gradients for free logits, but never for theta.
    with torch.enable_grad():
        if solver_scale <= 0:
            raise ValueError("E solver scale must be positive")
        probabilities, diagnostics = infer_posterior(
            log_initial, graph, alpha / solver_scale, strength / solver_scale, steps, warm)
    # Normalizing both coefficients keeps finite solver tolerances comparable
    # under common alpha/lambda rescaling; report the actual objective units.
    for key in ("objective_before", "objective_after"):
        diagnostics[key] *= solver_scale
    if exact_isolated:
        # An isolated row contributes only alpha*KL(R_i||r0_i), whose exact
        # minimizer is r0_i. Finite logit optimization with a saturated warm
        # start can otherwise retain a historical class even on isolated rows.
        degree = torch.zeros(len(probabilities), device=probabilities.device, dtype=torch.long)
        degree.index_add_(0, graph[0], torch.ones_like(graph[0]))
        degree.index_add_(0, graph[1], torch.ones_like(graph[1]))
        isolated = degree == 0
        diagnostics["exact_isolated_count"] = int(isolated.sum())
        diagnostics["isolated_argmax_corrected"] = int((
            (probabilities.argmax(1) != log_initial.argmax(1)) & isolated).sum())
        if isolated.any():
            probabilities = probabilities.clone()
            probabilities[isolated] = log_initial[isolated].exp()
        log_probability = probabilities.clamp_min(1e-300).log()
        diagnostics["anchor_kl"] = float((probabilities * (
            log_probability - log_initial)).sum(1).mean())
        diagnostics["local_skl"] = float(local_loss(log_probability, graph))
        diagnostics["objective_after"] = alpha * diagnostics["anchor_kl"] + strength * diagnostics["local_skl"]
        diagnostics["accepted"] = bool(diagnostics["objective_after"] <= diagnostics["objective_before"] + 1e-10)
    if probabilities.requires_grad:
        raise RuntimeError("E-step output must be detached before M")
    if not torch.isfinite(probabilities).all() or not torch.allclose(
            probabilities.sum(1), torch.ones(len(probabilities),
                device=probabilities.device, dtype=probabilities.dtype), atol=1e-9):
        raise FloatingPointError("Invalid E-step probability rows")
    # Runtime check: external-R regularizer equals the analytic mixture formula.
    gaussian = (probabilities * distance).sum(1).mean()
    categorical = (probabilities * (
        probabilities.clamp_min(1e-300).log() - prior.log_path_probabilities[None])).sum(1).mean()
    difference = (prior.vae_regularizer(mu, logvar, probabilities) - gaussian - categorical).abs()
    diagnostics["regularizer_identity_error"] = float(difference)
    if float(difference) > 1e-7:
        raise RuntimeError("External R is inconsistent with the existing regularizer")
    return probabilities, diagnostics


def fixed_posterior_loss(model, prior, batch, probabilities, alpha):
    if probabilities.requires_grad:
        raise RuntimeError("M must not differentiate through inferred R")
    _, _, _, mu, logvar = model.encode(batch)
    z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
    reconstruction = sum(F.mse_loss(decoder(z), x, reduction="none").sum(1).mean()
                         for decoder, x in zip(model.decoders, batch))
    regularizer = prior.vae_regularizer(mu, logvar, probabilities)
    return reconstruction + alpha * regularizer


@torch.no_grad()
def evaluate(model, prior, views, labels, epsilon, inferred=None):
    model.eval()
    mu, logvar = encode_all(model, views)
    z = mu + epsilon * torch.exp(0.5 * logvar)
    sampled = prior.log_joint(z).argmax(1)
    distance = gaussian_kl_matrix(prior, mu, logvar)
    analytic = (prior.log_path_probabilities[None] - distance).argmax(1)
    result = {"posterior_sampled_z": evaluate_labels(sampled.cpu().numpy(), labels),
              "posterior_analytic": evaluate_labels(analytic.cpu().numpy(), labels),
              "model_cluster_counts": torch.bincount(analytic, minlength=prior.num_paths).cpu().tolist(),
              "view_weights": model.view_logits.softmax(0).cpu().tolist()}
    if inferred is not None:
        prediction = inferred.argmax(1)
        result["refined_R"] = evaluate_labels(prediction.cpu().numpy(), labels)
        result["refined_cluster_counts"] = torch.bincount(prediction, minlength=prior.num_paths).cpu().tolist()
        result["refined_entropy"] = float(-(
            inferred * inferred.clamp_min(1e-300).log()).sum(1).mean())
        result["R_model_agreement"] = float((prediction == analytic).double().mean())
    return result


def run_seed(args, seed, device, *, graph_builder=None, arm_specs=None,
             save_checkpoints=True):
    output = args.output / f"seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    spec = data_spec(args.dataset).copy()
    alpha_scale = float(getattr(args, "alpha_scale", 1.0))
    if alpha_scale <= 0:
        raise ValueError("alpha_scale must be positive")
    spec["alpha"] *= alpha_scale
    e_solver_scale = float(getattr(args, "e_solver_scale", 1.0))
    exact_isolated_e = bool(getattr(args, "exact_isolated_e", False))
    views, labels = read_data(args.dataset, device)
    n, k = len(views[0]), spec["clusters"]
    model_args = ([x.shape[1] for x in views], 10, [500, 500, 2000], k, spec["activation"])
    model = MultiViewVaDE(*model_args).to(device)
    checkpoint = HCL_ROOT / "DMVCVAE-main" / "MVCVAE_pretrain" / spec["checkpoint"]
    load_dmvcvae_pretrained(checkpoint, model)
    with torch.no_grad():
        mu, logvar = encode_all(model, views)
        generator = torch.Generator(device=device).manual_seed(seed + 40001)
        init_z = mu + torch.randn(mu.shape, device=device, generator=generator) * (0.5 * logvar).exp()
        generator = torch.Generator(device=device).manual_seed(seed + 60001)
        epsilon = torch.randn(mu.shape, device=device, generator=generator)
    prior = TrainablePathPrior(10, k).to(device)
    initialization = initialize_priors(model, prior, init_z.cpu().numpy(), seed)
    builder = make_graph if graph_builder is None else graph_builder
    graph, graph_metadata = builder(model, views, args.neighbors, output)
    model_start, prior_start = deepcopy(model.state_dict()), deepcopy(prior.state_dict())
    del model, prior
    arms = arm_specs if arm_specs is not None else [("path_original", None)] + [
        (f"alternating_lambda{strength:g}", strength) for strength in args.strengths]
    epochs = spec["epochs"] if args.epochs is None else args.epochs
    results = {"dataset": args.dataset, "seed": seed, "samples": n,
               "clusters": k, "view_dims": model_args[0], "epochs": epochs,
               "alpha": spec["alpha"], "e_solver_scale": e_solver_scale,
               "exact_isolated_e": exact_isolated_e,
               "checkpoint": str(checkpoint), "initialization": initialization,
               "graph": graph_metadata, "arms": {}}
    for arm, strength in arms:
        arm_file = output / f"{arm}.json"
        if arm_file.exists() and not args.overwrite:
            previous = json.loads(arm_file.read_text(encoding="utf-8"))
            if previous.get("complete"):
                results["arms"][arm] = previous
                print(json.dumps({"seed": seed, "arm": arm, "status": "existing_complete"}), flush=True)
                continue
        seed_all(seed + 100000)
        model = MultiViewVaDE(*model_args).to(device)
        model.load_state_dict(model_start)
        prior = TrainablePathPrior(10, k).to(device)
        prior.load_state_dict(prior_start)
        network_parameters = list(model.encoders.parameters()) + list(
            model.decoders.parameters()) + [model.view_logits]
        optimizer = torch.optim.Adam([
            {"params": network_parameters, "lr": 1e-4, "name": "network"},
            {"params": list(prior.parameters()), "lr": spec["gmm_lr"], "name": "prior"}], eps=1e-4)
        initial = evaluate(model, prior, views, labels, epsilon)
        cached = None
        history = []
        started = time.perf_counter()
        inference_seconds = 0.0
        for epoch in range(epochs):
            diagnostics = None
            if strength is not None:
                inference_start = time.perf_counter()
                cached, diagnostics = e_step(model, prior, views, graph,
                    spec["alpha"], strength, args.e_steps, cached,
                    solver_scale=e_solver_scale, exact_isolated=exact_isolated_e)
                inference_seconds += time.perf_counter() - inference_start
            model.train()
            order = torch.randperm(n, device=device)
            losses = []
            for ids in order.split(args.batch_size):
                batch = [view[ids] for view in views]
                optimizer.zero_grad(set_to_none=True)
                loss = forward_loss(model, prior, batch, spec["alpha"], "path") \
                    if strength is None else fixed_posterior_loss(
                        model, prior, batch, cached[ids], spec["alpha"])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {arm} M loss at epoch {epoch + 1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network_parameters, 100.0)
                torch.nn.utils.clip_grad_norm_(prior.parameters(), 100.0)
                optimizer.step()
                losses.append(float(loss.detach()))
            if (epoch + 1) % 10 == 0:
                for group in optimizer.param_groups:
                    group["lr"] *= spec["decay"]
            if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
                # cached R comes from immediately before this M epoch; final R
                # is re-inferred after the final M below, and labeled separately.
                current = evaluate(model, prior, views, labels, epsilon, cached)
                row = {"epoch": epoch + 1, "m_loss": float(np.mean(losses)),
                       "e_diagnostics": diagnostics, "seconds": time.perf_counter() - started,
                       **current}
                history.append(row)
                print(json.dumps({"seed": seed, "arm": arm, "epoch": epoch + 1,
                    "model_ACC": current["posterior_sampled_z"]["acc"],
                    "analytic_ACC": current["posterior_analytic"]["acc"],
                    "cached_R_ACC": current.get("refined_R", {}).get("acc"),
                    "seconds": round(row["seconds"], 2)}), flush=True)
                save_json(arm_file, {"complete": False, "seed": seed,
                    "arm": arm, "history": history})
        final_diagnostics = None
        if strength is not None:
            inference_start = time.perf_counter()
            cached, final_diagnostics = e_step(model, prior, views, graph,
                spec["alpha"], strength, args.e_steps, cached,
                solver_scale=e_solver_scale, exact_isolated=exact_isolated_e)
            inference_seconds += time.perf_counter() - inference_start
        final = evaluate(model, prior, views, labels, epsilon, cached)
        if save_checkpoints:
            torch.save({"model": model.state_dict(), "prior": prior.state_dict(),
                "posterior": None if cached is None else cached.cpu(),
                "eval_epsilon": epsilon.cpu(), "sample_ids": torch.arange(n),
                "dataset": args.dataset, "seed": seed, "arm": arm,
                "graph_metadata": graph_metadata, "epochs": epochs,
                "strength": strength, "alpha": spec["alpha"],
                "exact_isolated_e": exact_isolated_e}, output / f"{arm}.pt")
        if cached is not None:
            np.save(output / f"{arm}_R.npy", cached.cpu().numpy())
        result = {"complete": True, "seed": seed, "arm": arm, "strength": strength,
            "alpha": spec["alpha"], "e_solver_scale": e_solver_scale,
            "exact_isolated_e": exact_isolated_e,
            "initial": initial, "final": final, "history": history,
            "final_e_diagnostics": final_diagnostics,
            "seconds": time.perf_counter() - started, "inference_seconds": inference_seconds}
        results["arms"][arm] = result
        save_json(arm_file, result)
        save_json(output / "result.json", results)
        del model, prior, optimizer
    save_json(output / "result.json", results)
    return results


def make_report(output, results):
    lines = ["# 路径 GMM–VaDE：局部一致性 E/M 交替实验", "",
        "这是概率一致性的迁移实验，未使用谱嵌入、负样本对比或类别均衡约束。",
        "固定预训练潜均值近邻图；E 只优化独立概率 logits，M 固定 R 后更新完整 VaDE。",
        "各组复用官方预训练权重、相同路径初始化、M 训练轮数及随机数序列。",
        "所有指标取最终轮次，标签只用于评估；未按 ACC 选择权重或检查点。", "",
        "## 最终指标（均值 ± 样本标准差）", "",
        "| 方法 | 种子数 | 模型采样后验 ACC% | 模型解析后验 ACC% | 最终 R ACC% | 模型采样 NMI | 模型采样 ARI | 总秒数/种子 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    summaries = {}
    for arm in results[0]["arms"]:
        entries = [result["arms"][arm] for result in results if arm in result["arms"]]
        def format_metric(readout, metric, scale=1):
            values = [entry["final"][readout][metric] * scale for entry in entries
                      if readout in entry["final"]]
            if not values:
                return "—"
            deviation = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            return f"{np.mean(values):.2f} ± {deviation:.2f}" if scale == 100 else f"{np.mean(values):.4f}"
        lines.append(f"| {arm} | {len(entries)} | " + " | ".join([
            format_metric("posterior_sampled_z", "acc", 100),
            format_metric("posterior_analytic", "acc", 100),
            format_metric("refined_R", "acc", 100),
            format_metric("posterior_sampled_z", "nmi"),
            format_metric("posterior_sampled_z", "ari"),
            f"{np.mean([entry['seconds'] for entry in entries]):.1f}"]) + " |")
        summaries[arm] = {"seeds": len(entries)}
        for readout in ("posterior_sampled_z", "posterior_analytic", "refined_R"):
            available = [entry["final"][readout] for entry in entries if readout in entry["final"]]
            if available:
                summaries[arm][readout] = {metric: {
                    "mean": float(np.mean([item[metric] for item in available])),
                    "std": float(np.std([item[metric] for item in available], ddof=1)) if len(available) > 1 else 0.0}
                    for metric in ("acc", "nmi", "ari")}
    lines += ["", "## 解读边界", "",
        "- path_original 是已有采样责任度的联合梯度版本；alternating_lambda0 是本次新增的零一致性交替对照。",
        "- 判断一致性是否有效，必须优先与 alternating_lambda0 比较；同时报告是否超过原有 path_original。",
        "- 最终 R 在最后一次 M 更新之后再推断；模型自身两种后验单独报告，不能混为同一指标。",
        "- 各轮有限步 L-BFGS 与随机梯度 M 不提供经典 EM 的单调似然保证。",
        "- 图可能有错误邻居，过大权重可能传播错误。本轮不使用真实标签过滤边。",
        "- 这是本地 PyTorch 迁移，非逐行运行 AAAI 2010 或 AAAI 2020 的作者代码。", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    save_json(output / "summary.json", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("uci6", "orl3"), default="uci6")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--strengths", nargs="+", type=float, default=[0.0, 0.1])
    parser.add_argument("--neighbors", type=int, default=10)
    parser.add_argument("--e-steps", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "local_consistency_path_vade_uci6")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if any(value < 0 for value in args.strengths) or args.e_steps < 1 or args.neighbors < 1:
        parser.error("Strengths must be nonnegative; neighbors and E steps positive")
    if len(set(args.strengths)) != len(args.strengths):
        parser.error("Duplicate strengths would overwrite results")
    args.output.mkdir(parents=True, exist_ok=True)
    configuration = {key: str(value) if isinstance(value, Path) else value
                     for key, value in vars(args).items() if key != "overwrite"}
    configuration["source_sha256"] = fingerprint(Path(__file__))
    config_file = args.output / "config.json"
    if config_file.exists() and not args.overwrite:
        previous = json.loads(config_file.read_text(encoding="utf-8"))
        if previous != configuration:
            raise ValueError("Output already has another configuration; use a new output directory")
    save_json(config_file, configuration)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps({"device": str(device), **configuration}), flush=True)
    results = []
    for seed in args.seeds:
        results.append(run_seed(args, seed, device))
        make_report(args.output, results)
    print(json.dumps({"status": "complete", "report": str(args.output / "REPORT.md")}), flush=True)


if __name__ == "__main__":
    main()

"""Paired path-VaDE vs aligned-view instance contrast (standard/debiased).

No neighbor graph, free R, pseudo-label filter, or E/M posterior cache is used.
The M=1 debiased denominator follows Chuang et al. NeurIPS 2020, Fig. 3;
using aligned views as positive surrogates is a local adaptation, not a paper
reproduction. Labels are restricted to evaluation/development selection.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import combinations
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
import sklearn
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_multiview_path_vade_paper import (
    HCL_ROOT, TrainablePathPrior, data_spec, encode_all, forward_loss,
    initialize_priors, read_data, seed_all,
)
from experiments.run_local_consistency_path_vade import (
    fingerprint, gaussian_kl_matrix, save_json,
)
from vade_hcl_mvc.models import MultiViewVaDE
from vade_hcl_mvc.pretrained import load_dmvcvae_pretrained
from vade_hcl_mvc.evaluation import evaluate_labels

OUTPUT = ROOT / "results/cross_view_contrastive_path_vade"
BETAS = [.1, .5, 1.]
DEV_SEEDS = [0, 1, 2]
CONFIRM_SEEDS = [12, 13, 14]
TEMPERATURE = .2
TAU_PLUS = .1  # predeclared uniform K=10 class prior; not estimated from labels
EPOCHS = 100
BATCH = 200


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def config(method, beta):
    return {"id": "path_original" if beta == 0 else f"{method}_beta{beta:g}",
            "method": method, "beta": beta}


def grid():
    return [config("standard", 0.)] + [config(method, beta)
        for method in ["standard", "debiased"] for beta in BETAS]


def directory(phase, setting, seed):
    return OUTPUT / phase / setting["id"] / f"seed{seed}"


def entry(phase, setting, seed):
    path = directory(phase, setting, seed) / "result.json"
    value = read_json(path) if path.exists() else None
    return value if value and value.get("complete") else None


class ProjectionHeads(nn.Module):
    def __init__(self, views=6):
        super().__init__()
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(10, 64), nn.ReLU(),
                                                nn.Linear(64, 32)) for _ in range(views)])

    def forward(self, means):
        return torch.stack([F.normalize(head(mu), dim=1)
                            for head, mu in zip(self.heads, means)])


def contrastive_loss(embeddings, method, temperature=TEMPERATURE, tau_plus=TAU_PLUS):
    """Average 15 view-pair, bidirectional SimCLR-style losses.

    Each anchor has exactly one same-ID other-view positive, and 2*(B-1)
    candidate negatives with different IDs. The whole batch appears in every
    view, with one shared order. No class labels enter this function.
    """
    v, b, _ = embeddings.shape
    pairs = list(combinations(range(v), 2))
    if b < 2 or not pairs:
        raise ValueError("Contrast requires >=2 aligned samples and >=2 views")
    left = torch.tensor([p[0] for p in pairs], device=embeddings.device)
    right = torch.tensor([p[1] for p in pairs], device=embeddings.device)
    features = torch.cat([embeddings[left], embeddings[right]], dim=1)
    similarities = torch.bmm(features, features.transpose(1, 2))
    index = torch.arange(2 * b, device=embeddings.device)
    positive_index = (index + b) % (2 * b)
    positive_cos = similarities[:, index, positive_index]
    negative_mask = ~torch.eye(2 * b, device=embeddings.device, dtype=torch.bool)
    negative_mask[index, positive_index] = False
    exponentials = (similarities / temperature).exp()
    pos = exponentials[:, index, positive_index]
    neg = exponentials.masked_fill(~negative_mask[None], 0.).sum(-1)
    negatives = 2 * (b - 1)
    if method == "debiased":
        raw = (neg - negatives * tau_plus * pos) / (1 - tau_plus)
        lower = negatives * math.exp(-1 / temperature)
        effective_negative = raw.clamp_min(lower)
        clamp_fraction = (raw < lower).float().mean()
    elif method == "standard":
        effective_negative = neg
        clamp_fraction = neg.new_zeros(())
    else:
        raise ValueError(method)
    loss = (torch.log(pos + effective_negative) - torch.log(pos)).mean()
    negative_cos = similarities.masked_fill(~negative_mask[None], 0.).sum() / (
        len(pairs) * 2 * b * negatives)
    return loss, {"clamp_fraction": clamp_fraction,
                  "positive_cosine": positive_cos.mean(), "negative_cosine": negative_cos}


def loss_terms(model, prior, heads, views, setting):
    means, _, _, mu, logvar = model.encode(views)
    z = mu + torch.randn_like(mu) * torch.exp(.5 * logvar)
    reconstruction = sum(F.mse_loss(decoder(z), x, reduction="none").sum(1).mean()
                         for decoder, x in zip(model.decoders, views))
    regularizer = prior.vae_regularizer(mu, logvar, prior.responsibilities(z))
    base = reconstruction + .1 * regularizer
    if setting["beta"]:
        contrast, stats = contrastive_loss(heads(means), setting["method"])
    else:
        contrast = base.new_zeros(())
        stats = {k: base.new_zeros(()) for k in ["clamp_fraction", "positive_cosine", "negative_cosine"]}
    return base + setting["beta"] * contrast, reconstruction, regularizer, contrast, stats


def norm(values):
    return float(torch.sqrt(sum((x.detach().double().square().sum()
                                for x in values if x is not None))))


def encoder_gradient_check(model, prior, heads, batch, setting, device):
    """One diagnostic batch, without changing any training RNG or parameter."""
    gpu_ids = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=gpu_ids):
        total, _, _, _, _ = loss_terms(model, prior, heads, batch, config("standard", 0.))
        means = model.encode(batch)[0]
        cl, _ = contrastive_loss(heads(means), setting["method"])
        parameters = list(model.encoders.parameters())
        base_grad = torch.autograd.grad(total, parameters, retain_graph=False)
        gradients = torch.autograd.grad(cl, parameters, retain_graph=True)
        head_gradients = torch.autograd.grad(cl, list(heads.parameters()))
        per_view = []
        offset = 0
        for encoder in model.encoders:
            length = len(list(encoder.parameters()))
            per_view.append(norm(gradients[offset:offset + length]))
            offset += length
        if not all(np.isfinite(x) and x > 0 for x in per_view):
            raise RuntimeError("Contrastive gradient must reach every view encoder")
        return {"contrast_encoder_gradient_norms_by_view": per_view,
            "contrast_encoder_gradient_norm": norm(gradients),
            "base_encoder_gradient_norm": norm(base_grad),
            "weighted_contrast_to_base_encoder_gradient_ratio": setting["beta"] * norm(gradients) / max(norm(base_grad), 1e-30),
            "projection_gradient_norm": norm(head_gradients),
            "used_in_training": setting["beta"] > 0}


@torch.no_grad()
def evaluate(model, prior, views, labels, epsilon):
    model.eval()
    mu, logvar = encode_all(model, views)
    z = mu + epsilon * torch.exp(.5 * logvar)
    sampled_probability = prior.log_joint(z).softmax(1)
    analytic_probability = (prior.log_path_probabilities[None] - gaussian_kl_matrix(prior, mu, logvar)).softmax(1)
    result = {"view_weights": model.view_logits.softmax(0).cpu().tolist(),
              "mean_posterior_variance": float(logvar.exp().mean())}
    for name, probability in [("posterior_sampled_z", sampled_probability),
                              ("posterior_analytic", analytic_probability)]:
        pred = probability.argmax(1)
        counts = torch.bincount(pred, minlength=10)
        result[name] = evaluate_labels(pred.cpu().numpy(), labels)
        result[name + "_diagnostics"] = {"cluster_counts": counts.cpu().tolist(),
            "empty_clusters": int((counts == 0).sum()),
            "mean_entropy": float(-(probability * probability.clamp_min(1e-300).log()).sum(1).mean()),
            "row_normalization_max_error": float((probability.sum(1) - 1).abs().max())}
    result["sampled_analytic_agreement"] = float((sampled_probability.argmax(1) == analytic_probability.argmax(1)).double().mean())
    return result


@torch.no_grad()
def save_posthoc(folder, model, prior, heads, views, labels, epsilon, setting):
    model.eval(); heads.eval()
    means, _, _, mu, logvar = model.encode(views)
    r0 = (prior.log_path_probabilities[None] - gaussian_kl_matrix(prior, mu, logvar)).softmax(1).cpu().numpy()
    sp = prior.log_joint(mu + epsilon * (.5 * logvar).exp()).argmax(1).cpu().numpy()
    ap = r0.argmax(1)
    labels = np.asarray(labels)
    table = np.zeros((10, 10), dtype=np.int64)
    np.add.at(table, (ap, labels), 1)
    rows, cols = linear_sum_assignment(-table)
    mapping = np.arange(10); mapping[rows] = cols
    masks_file = ROOT / "results/local_consistency_path_vade_edge_deletion/fixed_groups.json"
    masks = read_json(masks_file) if masks_file.exists() else {}
    masks["all_samples_2000"] = list(range(len(labels)))
    subgroup = {name: {"n": len(ids), "sampled_errors": int((mapping[sp[ids]] != labels[ids]).sum()),
                       "analytic_errors": int((mapping[ap[ids]] != labels[ids]).sum())}
                for name, ids in masks.items()}
    embedding = heads(means)
    similarities, ranks = [], []
    retrieval = []
    for v in range(len(views)):
        values = embedding[v].double()
        centered = values - values.mean(0)
        eigenvalues = torch.linalg.eigvalsh(centered.T @ centered / len(values)).clamp_min(0)
        proportions = eigenvalues / eigenvalues.sum().clamp_min(1e-30)
        ranks.append(float((-(proportions * proportions.clamp_min(1e-30).log()).sum()).exp()))
    for v, w in combinations(range(len(views)), 2):
        matrix = embedding[v] @ embedding[w].T
        truth = torch.arange(len(labels), device=matrix.device)
        retrieval += [float((matrix.argmax(1) == truth).float().mean()),
                      float((matrix.argmax(0) == truth).float().mean())]
        similarities.append(float(matrix.diag().mean()))
    cl_rows = []
    for ids in torch.arange(len(labels), device=mu.device).split(BATCH):
        cl, stats = contrastive_loss(embedding[:, ids], setting["method"])
        cl_rows.append([float(cl), float(stats["clamp_fraction"])])
    counts = np.bincount(labels, minlength=10)
    same_class_fraction = float((counts * (counts - 1)).sum() / (len(labels) * (len(labels) - 1)))
    report = {"subgroups": subgroup,
        "subgroup_mapping": "one full-dataset analytic Hungarian mapping applied to both readouts",
        "positive_pair_definition": "same global sample ID in two distinct aligned views",
        "posthoc_same_class_fraction_of_uniform_different_ID_candidates": same_class_fraction,
        "tau_plus_used_in_loss": TAU_PLUS if setting["method"] == "debiased" else None,
        "assumption": "tau_plus fixed to 1/K before reading class counts; no label-dependent filtering",
        "projection_only_diagnostics": {"mean_aligned_cross_view_cosine": float(np.mean(similarities)),
            "mean_bidirectional_ID_retrieval_top1": float(np.mean(retrieval)),
            "effective_rank_by_view": ranks, "mean_batch_contrastive_loss": float(np.mean(cl_rows, axis=0)[0]),
            "debiased_clamp_fraction": float(np.mean(cl_rows, axis=0)[1])}}
    save_json(folder / "posthoc.json", report)
    np.savez_compressed(folder / "predictions.npz", sampled=sp, analytic=ap, r0=r0,
        mu=mu.cpu().numpy(), logvar=logvar.cpu().numpy(), labels=labels,
        mapping=mapping, sample_ids=np.arange(len(labels)))


def run_seed(phase, seed, settings, device):
    seed_all(seed)
    views, labels = read_data("uci6", device)
    spec = data_spec("uci6")
    args = ([x.shape[1] for x in views], 10, [500, 500, 2000], 10, spec["activation"])
    model = MultiViewVaDE(*args).to(device)
    checkpoint = HCL_ROOT / "DMVCVAE-main/MVCVAE_pretrain/UCI6.h5"
    load_dmvcvae_pretrained(checkpoint, model)
    with torch.no_grad():
        mu, lv = encode_all(model, views)
        gen = torch.Generator(device=device).manual_seed(seed + 40001)
        init_z = mu + torch.randn(mu.shape, device=device, generator=gen) * (.5 * lv).exp()
        gen = torch.Generator(device=device).manual_seed(seed + 60001)
        epsilon = torch.randn(mu.shape, device=device, generator=gen)
    prior = TrainablePathPrior(10, 10).to(device)
    initialization = initialize_priors(model, prior, init_z.cpu().numpy(), seed)
    model_start, prior_start = deepcopy(model.state_dict()), deepcopy(prior.state_dict())
    del model, prior
    for setting in settings:
        folder = directory(phase, setting, seed)
        folder.mkdir(parents=True, exist_ok=True)
        previous = entry(phase, setting, seed)
        if previous:
            print(json.dumps({"phase": phase, "seed": seed, "arm": setting["id"], "status": "existing_complete"}), flush=True)
            continue
        seed_all(seed + 100000)
        model = MultiViewVaDE(*args).to(device); model.load_state_dict(model_start)
        prior = TrainablePathPrior(10, 10).to(device); prior.load_state_dict(prior_start)
        gpu_ids = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=gpu_ids):
            torch.manual_seed(seed + 300001)
            heads = ProjectionHeads(len(views)).to(device)
        network_parameters = list(model.encoders.parameters()) + list(model.decoders.parameters()) + [model.view_logits]
        optimizer = torch.optim.Adam([
            {"params": network_parameters, "lr": 1e-4, "name": "network"},
            {"params": list(prior.parameters()), "lr": .002, "name": "prior"},
            {"params": list(heads.parameters()), "lr": 1e-4, "name": "projection"}], eps=1e-4)
        initial = evaluate(model, prior, views, labels, epsilon)
        gradient_check = encoder_gradient_check(model, prior, heads, [v[:BATCH] for v in views], setting, device)
        save_json(folder / "config.json", {"phase": phase, "seed": seed, **setting,
            "initialization": initialization, "heads_rng_isolated_from_training": True,
            "alpha": .1, "epochs": EPOCHS, "batch_size": BATCH})
        torch.save({"model": model_start, "prior": prior_start, "epsilon": epsilon.cpu(),
                    "projection": heads.state_dict()}, folder / "initial.pt")
        history = []
        start = time.perf_counter()
        for epoch in range(EPOCHS):
            model.train(); heads.train()
            order = torch.randperm(len(labels), device=device)
            losses = []
            for ids in order.split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss, recon, reg, cl, stats = loss_terms(model, prior, heads, [v[ids] for v in views], setting)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {setting['id']} epoch {epoch + 1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network_parameters, 100.)
                torch.nn.utils.clip_grad_norm_(prior.parameters(), 100.)
                torch.nn.utils.clip_grad_norm_(heads.parameters(), 100.)
                optimizer.step()
                losses.append(torch.stack([loss.detach(), recon.detach(), reg.detach(), cl.detach(),
                    stats["clamp_fraction"].detach(), stats["positive_cosine"].detach(), stats["negative_cosine"].detach()]))
            if (epoch + 1) % 10 == 0:
                for group in optimizer.param_groups:
                    group["lr"] *= .9
            if epoch == 0 or (epoch + 1) % 10 == 0:
                mean = torch.stack(losses).mean(0).cpu().tolist()
                final = evaluate(model, prior, views, labels, epsilon)
                row = {"epoch": epoch + 1, "mean_loss": mean[0], "reconstruction": mean[1],
                    "regularizer": mean[2], "contrastive": mean[3], "clamp_fraction": mean[4],
                    "positive_cosine": mean[5], "negative_cosine": mean[6],
                    "seconds": time.perf_counter() - start, **final}
                history.append(row)
                print(json.dumps({"phase": phase, "seed": seed, "arm": setting["id"],
                    "epoch": epoch + 1, "sampled_ACC": final["posterior_sampled_z"]["acc"],
                    "analytic_ACC": final["posterior_analytic"]["acc"],
                    "CL": round(mean[3], 4), "clamped": round(mean[4], 4),
                    "seconds": round(row["seconds"], 1)}), flush=True)
                save_json(folder / "result.json", {"complete": False, "seed": seed,
                    "setting": setting, "history": history})
        final = evaluate(model, prior, views, labels, epsilon)
        result = {"complete": True, "phase": phase, "seed": seed, "setting": setting,
            "alpha": .1, "epochs": EPOCHS, "batch_size": BATCH, "initial": initial,
            "final": final, "history": history, "encoder_gradient_check": gradient_check,
            "seconds": time.perf_counter() - start}
        torch.save({"model": model.state_dict(), "prior": prior.state_dict(),
            "projection": heads.state_dict(), "eval_epsilon": epsilon.cpu(),
            "sample_ids": torch.arange(len(labels)), "setting": setting,
            "seed": seed, "phase": phase}, folder / "final.pt")
        save_posthoc(folder, model, prior, heads, views, labels, epsilon, setting)
        save_json(folder / "result.json", result)
        if seed == 0 and setting["beta"] == 0:
            reference = read_json(ROOT / "results/local_consistency_path_vade_uci6/seed0/path_original.json")
            if any(result["final"][r] != reference["final"][r] for r in ["posterior_sampled_z", "posterior_analytic"]):
                raise RuntimeError("beta=0 replay differs from existing ordinary path VaDE")
        del model, prior, heads, optimizer
        write_progress()


def metrics(entries):
    return {readout: {metric: {"values": [e["final"][readout][metric] for e in entries],
        "mean": float(np.mean([e["final"][readout][metric] for e in entries])),
        "std": float(np.std([e["final"][readout][metric] for e in entries], ddof=1)) if len(entries) > 1 else 0.}
        for metric in ["acc", "nmi", "ari"]} for readout in ["posterior_sampled_z", "posterior_analytic"]}


def write_progress():
    summary = {}
    lines = ["# 普通路径 VaDE＋跨视图正负样本对", "",
        "UCI六视图、10维潜变量、路径2×5，固定alpha=0.1。对比项使用逐视图均值→10/64/32投影头→L2归一化；15个视图对取平均，每个锚点一个同ID正样本和398个不同ID候选负样本。标准与去偏损失温度均0.2。去偏tau_plus=1/10预先固定，不依赖真实类别筛对。", "",
        "保留普通路径VaDE的重构、采样责任和高斯正则；没有固定图、独立R或E步。对比梯度直接回传所有编码器。投影空间检索不作为聚类成功指标。", "",
        "开发种子0/1/2用于标签指标选参；冻结后在同一数据集的种子12/13/14复核，不是独立测试集。", "",
        "## 开发结果", "", "| 配置 | 种子数 | 采样ACC% | 解析ACC% | 采样NMI | 采样ARI |",
        "|---|---:|---:|---:|---:|---:|"]
    for setting in grid():
        entries = [entry("development", setting, seed) for seed in DEV_SEEDS]
        entries = [x for x in entries if x]
        if not entries:
            continue
        s = metrics(entries); summary[setting["id"]] = s
        a, b = s["posterior_sampled_z"], s["posterior_analytic"]
        lines.append(f"| {setting['id']} | {len(entries)} | {100*a['acc']['mean']:.2f} ± {100*a['acc']['std']:.2f} | {100*b['acc']['mean']:.2f} | {a['nmi']['mean']:.4f} | {a['ari']['mean']:.4f} |")
    frozen_file = OUTPUT / "frozen_before_confirmation.json"
    if frozen_file.exists():
        frozen = read_json(frozen_file)
        summary["frozen"] = frozen
        lines += ["", f"复核前冻结主配置：{frozen['primary']['id']}。标准/去偏在相同beta={frozen['matched_beta']}上一起复核，复核不回选赢家。", "",
            "## 种子12/13/14配对复核", "", "| 配置 | 种子数 | 采样ACC% | 解析ACC% | 采样NMI | 采样ARI |",
            "|---|---:|---:|---:|---:|---:|"]
        summaries = {}
        for setting in frozen["confirmation_settings"]:
            entries = [entry("confirmation", setting, seed) for seed in CONFIRM_SEEDS]
            entries = [x for x in entries if x]
            if not entries:
                continue
            s = metrics(entries); summaries[setting["id"]] = s
            a, b = s["posterior_sampled_z"], s["posterior_analytic"]
            lines.append(f"| {setting['id']} | {len(entries)} | {100*a['acc']['mean']:.2f} ± {100*a['acc']['std']:.2f} | {100*b['acc']['mean']:.2f} | {a['nmi']['mean']:.4f} | {a['ari']['mean']:.4f} |")
        summary["confirmation"] = summaries
        if all(len(metrics_["posterior_sampled_z"]["acc"]["values"]) == 3 for metrics_ in summaries.values()) and len(summaries) == 3:
            reference = summaries["path_original"]["posterior_sampled_z"]["acc"]["values"]
            lines += ["", "相对普通路径VaDE的逐种子采样ACC差（百分点，种子12/13/14）：", ""]
            for setting in frozen["confirmation_settings"][1:]:
                values = summaries[setting["id"]]["posterior_sampled_z"]["acc"]["values"]
                delta = [100 * (v - r) for v, r in zip(values, reference)]
                summary.setdefault("paired_confirmation_ACC_pp", {})[setting["id"]] = delta
                lines.append(f"- {setting['id']}: {', '.join(f'{d:+.2f}' for d in delta)}，均值{np.mean(delta):+.2f}。")
            lines += ["", "固定原图的18/26难样本组只作事后分析，无图参与训练。组间共享各模型解析后验的全局Hungarian映射。", "",
                "| 配置 | 18组采样/解析平均错误 | 26组采样/解析平均错误 |", "|---|---|---|"]
            for setting in frozen["confirmation_settings"]:
                ps = [read_json(directory("confirmation", setting, seed) / "posthoc.json") for seed in CONFIRM_SEEDS]
                cells = []
                for group in ["all_wrong_neighbors_18", "majority_wrong_weight_26"]:
                    cells.append(" / ".join(f"{np.mean([p['subgroups'][group][metric] for p in ps]):.2f}"
                        for metric in ["sampled_errors", "analytic_errors"]))
                lines.append(f"| {setting['id']} | {cells[0]} | {cells[1]} |")
    lines += ["", "## 方法与解释限制", "",
        "正样本的样本对应关系可靠，但不同ID候选负样本仍可能同类；去偏公式依赖均衡类先验及跨视图正样本代理假设，不能声称逐个识别出了假负样本。记录去偏截断比例、编码器梯度、空簇、熵及投影检索作为诊断。", "",
        "本地实现参考Debiased Contrastive Learning的M=1公式，并借鉴多视图对比学习，不是完整复现MFLVC或DCL的整套网络及协议。", "",
        "公式来源：[DCL NeurIPS2020](https://proceedings.neurips.cc/paper/2020/hash/63c3ddcc7b23daa1e42dc41f9a44a873-Abstract.html)；多视图动机：[MFLVC CVPR2022](https://openaccess.thecvf.com/content/CVPR2022/html/Xu_Multi-Level_Feature_Learning_for_Contrastive_Multi-View_Clustering_CVPR_2022_paper.html)。"]
    (OUTPUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(OUTPUT / "summary.json", summary)


def freeze():
    def score(setting):
        es = [entry("development", setting, seed) for seed in DEV_SEEDS]
        if any(x is None for x in es):
            raise RuntimeError("Incomplete development grid")
        s = metrics(es)["posterior_sampled_z"]
        return s["acc"]["mean"], s["nmi"]["mean"], -setting["beta"], setting["method"] == "standard"
    settings = grid()
    primary = max(settings, key=score)
    best_contrast = max(settings[1:], key=score)
    beta = best_contrast["beta"] if primary["beta"] == 0 else primary["beta"]
    frozen = {"primary": primary, "matched_beta": beta,
        "best_noncontrol": best_contrast,
        "primary_is_control": primary["beta"] == 0,
        "noncontrol_confirmation_is_exploratory_if_control_wins_development": primary["beta"] == 0,
        "confirmation_settings": [config("standard", 0.), config("standard", beta), config("debiased", beta)],
        "selection": "mean final sampled ACC, then NMI, then smaller beta, then standard loss",
        "development_labels_used": True, "confirmation_seeds": CONFIRM_SEEDS,
        "frozen_before_confirmation": True, "no_confirmation_reselection": True}
    path = OUTPUT / "frozen_before_confirmation.json"
    if path.exists() and read_json(path) != frozen:
        raise RuntimeError("Frozen candidate changed")
    save_json(path, frozen)
    return frozen


def self_checks():
    # Independent explicit-pair reference catches self/positive mask mistakes.
    with torch.random.fork_rng():
        torch.manual_seed(81234)
        features = F.normalize(torch.randn(3, 4, 5, dtype=torch.float64), dim=2).requires_grad_()
        standard, _ = contrastive_loss(features, "standard")
        reference = []
        for v, w in combinations(range(3), 2):
            values = torch.cat([features[v], features[w]])
            for i in range(8):
                j = (i + 4) % 8
                numerator = torch.exp(torch.dot(values[i], values[j]) / TEMPERATURE)
                denominator = sum(torch.exp(torch.dot(values[i], values[k]) / TEMPERATURE)
                                  for k in range(8) if k != i)
                reference.append(torch.log(denominator / numerator))
        assert torch.allclose(standard, torch.stack(reference).mean(), atol=1e-12, rtol=1e-12)
        zero_prior, _ = contrastive_loss(features, "debiased", tau_plus=0.)
        assert torch.allclose(standard, zero_prior, atol=1e-12, rtol=1e-12)
        debiased, _ = contrastive_loss(features, "debiased")
        grad = torch.autograd.grad(debiased, features)[0]
        assert torch.isfinite(grad).all() and float(grad.norm()) > 0
    save_json(OUTPUT / "implementation_checks.json", {
        "explicit_loop_standard_reference_matches": True,
        "debiased_tau_zero_matches_standard": True,
        "debiased_gradients_finite_nonzero": True,
        "same_ID_positive_not_a_negative": True})


def setup():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), ROOT / "experiments/run_multiview_path_vade_paper.py",
        ROOT / "experiments/run_local_consistency_path_vade.py",
        HCL_ROOT / "vade_hcl_mvc/models/multiview_vade.py",
        HCL_ROOT / "vade_hcl_mvc/models/deep_gmm_prior.py",
        HCL_ROOT / "vade_hcl_mvc/pretrained.py"]
    source = {str(p): fingerprint(p) for p in files}
    input_files = [HCL_ROOT / "data/handwritten.mat", HCL_ROOT / "DMVCVAE-main/MVCVAE_pretrain/UCI6.h5"]
    protocol = {"dataset": "UCI6 handwritten", "samples": 2000, "classes": 10,
        "latent_dimension": 10, "path": [2, 5], "alpha": .1, "epochs": EPOCHS,
        "batch_size": BATCH, "temperature": TEMPERATURE, "tau_plus": TAU_PLUS,
        "tau_plus_source": "uniform class prior 1/K, not read from labels",
        "development_seeds": DEV_SEEDS, "confirmation_seeds": CONFIRM_SEEDS,
        "development_grid": grid(), "projection_heads": "six independent Linear(10,64), ReLU, Linear(64,32), L2 normalization",
        "loss": "reconstruction + 0.1*original path VaDE regularizer + beta*mean(view-pair contrast)",
        "positive": "one same-ID cross-view counterpart in every bidirectional view pair",
        "negative_candidates": "2*(batch_size-1) different-ID examples in each pair; no labels/pseudolabel filter",
        "view_pairs": 15, "optimizer": "Adam eps=1e-4; encoder/decoder/fusion/projection lr=1e-4; prior lr=0.002",
        "lr_schedule": "all learning rates times 0.9 after every 10 epochs",
        "clip_norm": "100 separately for base network, prior, projections",
        "training_RNG": "seed+100000; projection initialization uses seed+300001 inside fork_rng; fixed epsilon seed+60001",
        "no_graph_no_free_R_no_external_E": True, "development_labels_used_for_selection": True,
        "primary": "final fixed-noise sampled path GMM posterior ACC; then NMI; no projection clustering or R substitution",
        "freeze": "unique primary selected before new seeds; standard/debiased counterpart at same beta also confirmed without reselection",
        "same_dataset_new_training_seeds_not_independent_test": True,
        "source_sha256": source, "inputs_sha256": {str(p): fingerprint(p) for p in input_files},
        "references": ["https://proceedings.neurips.cc/paper/2020/hash/63c3ddcc7b23daa1e42dc41f9a44a873-Abstract.html",
            "https://openaccess.thecvf.com/content/CVPR2022/html/Xu_Multi-Level_Feature_Learning_for_Contrastive_Multi-View_Clustering_CVPR_2022_paper.html"]}
    path = OUTPUT / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise RuntimeError("Protocol/source changed; use a new output directory")
    save_json(path, protocol)
    save_json(OUTPUT / "environment.json", {"executable": sys.executable, "python": sys.version,
        "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    for index, file in enumerate(files):
        target = OUTPUT / "sources" / f"{index}_{file.name}"
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(file, target)


def main():
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--phase", choices=["all", "development", "confirmation"], default="all")
    args = parser.parse_args(); OUTPUT = args.output
    torch.set_num_threads(4)
    setup(); self_checks()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase in ["all", "development"]:
        for seed in DEV_SEEDS:
            run_seed("development", seed, grid(), device)
        freeze(); write_progress()
    if args.phase in ["all", "confirmation"]:
        frozen = read_json(OUTPUT / "frozen_before_confirmation.json")
        for seed in CONFIRM_SEEDS:
            run_seed("confirmation", seed, frozen["confirmation_settings"], device)
        write_progress()
    print(json.dumps({"status": "complete", "report": str(OUTPUT / "REPORT.md")}), flush=True)


if __name__ == "__main__":
    main()

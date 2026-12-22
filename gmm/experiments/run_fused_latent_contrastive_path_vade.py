"""Paired direct SupCon on fused mu versus the actual reconstruction/GMM z.

True class labels define relations: this is a supervised diagnostic only.
No projection heads, second z draw, duplicated views, or replacement readout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_multiview_path_vade_paper import (
    HCL_ROOT, MultiViewVaDE, TrainablePathPrior, data_spec, read_data, seed_all,
)
from experiments.run_local_consistency_path_vade import save_json, fingerprint, gaussian_kl_matrix
from experiments.run_cross_view_contrastive_path_vade import evaluate

OUT = ROOT / "results/fused_latent_contrastive_path_vade"
ARCHIVE = ROOT / "results/cluster_positive_path_vade/confirmation"
ORACLE = ROOT / "results/oracle_relations_path_vade"
SEEDS = [15, 16, 17]
NEW_ARMS = ["fused_mu", "fused_z"]
ALL_ARMS = ["path_original", "projected_oracle"] + NEW_ARMS
EPOCHS, BATCH, BETA, TEMPERATURE = 100, 200, .5, .2


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def folder(arm, seed):
    if arm == "path_original":
        return ARCHIVE / arm / f"seed{seed}"
    if arm == "projected_oracle":
        return ORACLE / "oracle_class_positives" / f"seed{seed}"
    return OUT / arm / f"seed{seed}"


def direct_supcon(representation, labels, temperature=TEMPERATURE):
    """One fused vector per ID: all same-class OTHER IDs are positive.

    L2 normalization only in this loss branch; raw z stays unchanged for VaDE.
    Anchors without another same-class sample are skipped and counted.
    """
    n = len(labels)
    if n != len(representation) or n < 2:
        raise ValueError("Need >=2 aligned fused representations and labels")
    h = F.normalize(representation, dim=1)
    logits = h @ h.T / temperature
    not_self = ~torch.eye(n, device=h.device, dtype=torch.bool)
    positive = (labels[:, None] == labels[None, :]) & not_self
    count = positive.sum(1)
    valid = count > 0
    if not valid.any():
        return representation.sum() * 0., {"valid_anchors": 0, "positive_positions": 0,
                                          "mean_positive_positions": 0.}
    denominator = logits.exp().masked_fill(~not_self, 0.).sum(1)
    positive_logit = logits.masked_fill(~positive, 0.).sum(1) / count.clamp_min(1)
    loss = (denominator.log() - positive_logit)[valid].mean()
    return loss, {"valid_anchors": int(valid.sum()), "positive_positions": int(count.sum()),
                  "mean_positive_positions": float(count.float().mean())}


def loss_terms(model, prior, batch, labels, arm):
    _, _, _, mu, lv = model.encode(batch)
    noise = torch.randn_like(mu)
    z = mu + noise * (.5 * lv).exp()
    reconstruction = sum(F.mse_loss(d(z), x, reduction="none").sum(1).mean()
                         for d, x in zip(model.decoders, batch))
    regularizer = prior.vae_regularizer(mu, lv, prior.responsibilities(z))
    base = reconstruction + .1 * regularizer
    source = None
    stats = {"valid_anchors": 0, "positive_positions": 0, "mean_positive_positions": 0.}
    if arm == "path_original":
        contrast = base.new_zeros(())
    else:
        source = mu if arm == "fused_mu" else z
        if arm not in NEW_ARMS:
            raise ValueError(arm)
        contrast, stats = direct_supcon(source, labels)
        if arm == "fused_z":
            assert source is z
    return base + BETA * contrast, base, contrast, reconstruction, regularizer, {
        "mu": mu, "logvar": lv, "z": z, "noise": noise, "contrast_source": source,
        "same_z_for_contrast_reconstruction_and_prior": source is z, **stats}


def create_models(seed, views, device):
    state = torch.load(ARCHIVE / f"initial_seed{seed}/model_prior.pt", map_location="cpu", weights_only=False)
    seed_all(seed + 100000)
    args = ([v.shape[1] for v in views], 10, [500, 500, 2000], 10, data_spec("uci6")["activation"])
    model = MultiViewVaDE(*args).to(device); model.load_state_dict(state["model"])
    prior = TrainablePathPrior(10, 10).to(device); prior.load_state_dict(state["prior"])
    assert all(torch.equal(t.cpu(), state["model"][k]) for k, t in model.state_dict().items())
    assert all(torch.equal(t.cpu(), state["prior"][k]) for k, t in prior.state_dict().items())
    # Old projection initialization was isolated in fork_rng, so omitting it
    # here does not change the training RNG state.
    return model, prior, state["epsilon"].to(device)


def gradient_check(model, prior, views, labels, arm, device):
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        _, base, contrast, _, _, context = loss_terms(model, prior, views, labels, arm)
        p = list(model.encoders.parameters()) + [model.view_logits]
        gb = torch.autograd.grad(base, p, retain_graph=True)
        gc = torch.autograd.grad(BETA * contrast, p, retain_graph=True)
        gm, gl = torch.autograd.grad(contrast, [context["mu"], context["logvar"]],
                                    retain_graph=True, allow_unused=True)
        def norm(values):
            terms = [x.detach().double().square().sum() for x in values if x is not None]
            return float(torch.stack(terms).sum().sqrt()) if terms else 0.
        bn, cn = norm(gb), norm(gc)
        dot = float(sum((x.detach().double() * y.detach().double()).sum() for x, y in zip(gb, gc)))
        per_view, offset = [], 0
        for encoder in model.encoders:
            n = len(list(encoder.parameters()))
            per_view.append(norm(gc[offset:offset+n])); offset += n
        return {"base_encoder_and_fusion_norm": bn, "weighted_contrast_encoder_and_fusion_norm": cn,
            "weighted_contrast_to_base_ratio": cn / max(bn, 1e-30),
            "base_contrast_cosine": dot / max(bn * cn, 1e-30),
            "weighted_contrast_norm_per_encoder": per_view,
            "weighted_fusion_logits_gradient_norm": norm([gc[-1]]),
            "contrast_gradient_to_fused_mu": norm([gm]),
            "contrast_gradient_to_fused_logvar": norm([gl]),
            "contrast_logvar_gradient_is_none": gl is None,
            "same_z_object": context["same_z_for_contrast_reconstruction_and_prior"],
            "fixed_batch_classes": int(torch.unique(labels).numel())}


@torch.no_grad()
def save_predictions(output, model, prior, views, truth, epsilon):
    _, _, _, mu, lv = model.encode(views)
    z = mu + epsilon * (.5 * lv).exp()
    r0 = (prior.log_path_probabilities[None] - gaussian_kl_matrix(prior, mu, lv)).softmax(1)
    sp = prior.log_joint(z).argmax(1).cpu().numpy()
    ap = r0.argmax(1).cpu().numpy()
    table = np.zeros((10, 10), dtype=np.int64)
    np.add.at(table, (ap, truth), 1)
    rows, cols = linear_sum_assignment(-table)
    mapping = np.arange(10); mapping[rows] = cols
    groups = read_json(ROOT / "results/local_consistency_path_vade_edge_deletion/fixed_groups.json")
    groups["all_samples_2000"] = list(range(len(truth)))
    subgroup = {g: {"n": len(ids), "sampled_errors": int((mapping[sp[ids]] != truth[ids]).sum()),
        "analytic_errors": int((mapping[ap[ids]] != truth[ids]).sum())} for g, ids in groups.items()}
    y = torch.as_tensor(truth, device=mu.device)
    diagnostics = {}
    for name, value in [("mu", mu), ("fixed_eval_z", z)]:
        h = F.normalize(value, dim=1)
        similarities = h @ h.T
        same = y[:, None] == y[None]
        diagonal = torch.eye(len(truth), device=mu.device, dtype=torch.bool)
        diagnostics[name] = {"same_class_other_ID_mean_cosine": float(similarities[same & ~diagonal].mean()),
            "different_class_mean_cosine": float(similarities[~same].mean()),
            "mean_norm": float(value.norm(dim=1).mean())}
        similarities.fill_diagonal_(-torch.inf)
        diagnostics[name]["different_ID_class_nearest_neighbor_accuracy"] = float((y[similarities.argmax(1)] == y).float().mean())
    save_json(output / "posthoc.json", {"subgroups": subgroup,
        "subgroup_mapping": "one full-dataset analytic Hungarian mapping for both readouts",
        "latent_diagnostics": diagnostics, "mean_posterior_variance": float(lv.exp().mean()),
        "scope": "true-label training-set diagnostics, not independent generalization"})
    np.savez_compressed(output / "predictions.npz", labels=truth, sampled=sp, analytic=ap,
        r0=r0.cpu().numpy(), mu=mu.cpu().numpy(), logvar=lv.cpu().numpy(),
        mapping=mapping, sample_ids=np.arange(len(truth)))


def run(seed, arm, device, replay=False):
    output = OUT / "replay_baseline_seed15" if replay else folder(arm, seed)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "result.json"
    if path.exists() and read_json(path).get("complete"):
        print(json.dumps({"seed": seed, "arm": arm, "status": "existing_complete"}), flush=True)
        return
    views, truth = read_data("uci6", device)
    y = torch.as_tensor(truth, dtype=torch.long, device=device)
    model, prior, epsilon = create_models(seed, views, device)
    initial = evaluate(model, prior, views, truth, epsilon)
    assert initial == read_json(folder("path_original", seed) / "result.json")["initial"]
    mixed_ids = np.concatenate([np.flatnonzero(truth == c)[:20] for c in np.unique(truth)])
    mixed = torch.as_tensor(mixed_ids, device=device)
    grad_initial = None if replay else gradient_check(model, prior, [v[mixed] for v in views], y[mixed], arm, device)
    network = list(model.encoders.parameters()) + list(model.decoders.parameters()) + [model.view_logits]
    optimizer = torch.optim.Adam([{"params": network, "lr": 1e-4, "name": "network"},
        {"params": list(prior.parameters()), "lr": .002, "name": "prior"}], eps=1e-4)
    save_json(output / "config.json", {"seed": seed, "arm": arm, "epochs": EPOCHS, "batch_size": BATCH,
        "beta": 0. if replay else BETA, "alpha": .1, "temperature": TEMPERATURE,
        "true_class_labels_in_training_loss": not replay, "projection_heads": False,
        "initial_file": str(ARCHIVE / f"initial_seed{seed}/model_prior.pt"),
        "initial_sha256": fingerprint(ARCHIVE / f"initial_seed{seed}/model_prior.pt"),
        "same_z_used_for_reconstruction_prior_and_contrast": arm == "fused_z"})
    history, batch_records = [], []
    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(truth), device=device)
        order_hash = hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
        noise_digest = hashlib.sha256()
        losses, anchors, positives, same_z_batches = [], 0, 0, 0
        for ids in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            total, base, contrast, rec, reg, context = loss_terms(model, prior, [v[ids] for v in views], y[ids], arm)
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite {seed} {arm} epoch{epoch}")
            noise_digest.update(context["noise"].detach().cpu().numpy().tobytes())
            anchors += context["valid_anchors"]
            positives += context["positive_positions"]
            same_z_batches += int(context["same_z_for_contrast_reconstruction_and_prior"])
            total.backward()
            torch.nn.utils.clip_grad_norm_(network, 100.)
            torch.nn.utils.clip_grad_norm_(prior.parameters(), 100.)
            optimizer.step()
            losses.append(torch.stack([total.detach(), rec.detach(), reg.detach(), contrast.detach()]))
        batch_records.append({"epoch": epoch, "order_sha256": order_hash,
            "all_training_epsilon_sha256": noise_digest.hexdigest(), "valid_anchors": anchors,
            "skipped_anchors": 0 if replay else len(truth) - anchors,
            "positive_positions": positives, "mean_positive_positions": positives / len(truth),
            "same_z_object_batches": same_z_batches})
        if epoch % 10 == 0:
            for group in optimizer.param_groups:
                group["lr"] *= .9
        if epoch == 1 or epoch % 10 == 0:
            current = evaluate(model, prior, views, truth, epsilon)
            parts = torch.stack(losses).mean(0).cpu().tolist()
            row = {"epoch": epoch, "loss": parts[0], "reconstruction": parts[1],
                "regularizer": parts[2], "contrastive": parts[3],
                "seconds": time.perf_counter() - start, **current}
            history.append(row)
            save_json(path, {"complete": False, "seed": seed, "arm": arm, "history": history})
            print(json.dumps({"seed": seed, "arm": arm, "replay": replay, "epoch": epoch,
                "sampled_ACC": current["posterior_sampled_z"]["acc"],
                "analytic_ACC": current["posterior_analytic"]["acc"],
                "CL": round(parts[3], 4), "variance": current["mean_posterior_variance"],
                "seconds": round(row["seconds"], 1)}), flush=True)
    final = evaluate(model, prior, views, truth, epsilon)
    if replay:
        assert final == read_json(folder("path_original", seed) / "result.json")["final"]
        old = torch.load(folder("path_original", seed) / "final.pt", map_location="cpu", weights_only=False)
        for key, module in [("model", model), ("prior", prior)]:
            assert all(torch.equal(t.cpu(), old[key][k]) for k, t in module.state_dict().items()), key
    grad_final = None if replay else gradient_check(model, prior, [v[mixed] for v in views], y[mixed], arm, device)
    if not replay:
        torch.save({"model": model.state_dict(), "prior": prior.state_dict(), "seed": seed, "arm": arm,
            "eval_epsilon": epsilon.cpu(), "sample_ids": torch.arange(len(truth)),
            "projection_heads": False, "label_assisted_diagnostic": True}, output / "final.pt")
        save_predictions(output, model, prior, views, truth, epsilon)
    save_json(output / "batch_records.json", batch_records)
    save_json(path, {"complete": True, "seed": seed, "arm": arm, "epochs": EPOCHS,
        "initial": initial, "final": final, "history": history, "alpha": .1,
        "beta": 0. if replay else BETA, "projection_heads": False,
        "label_assisted_diagnostic": not replay,
        "gradient_initial": grad_initial, "gradient_final": grad_final,
        "baseline_replay_all_final_tensors_bitwise_equal": True if replay else None,
        "seconds": time.perf_counter() - start})
    report()


def report():
    summary = {"seeds": SEEDS, "label_assisted_diagnostic": True, "arms": {}, "paired_differences_pp": {}}
    lines = ["# 融合均值μ与同次采样z直接对比", "", "真实类别构造正负关系，仅为标签辅助诊断。μ/z两组取消投影头，各样本每批只有一份融合表示；对比支路做L2归一化，VaDE使用原始潜变量。固定beta=0.5、温度0.2、100轮、批量200。", "",
        "| 方法 | 完成种子 | 采样ACC% | 解析ACC% | 采样NMI | 采样ARI | 后验方差均值 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for arm in ALL_ARMS:
        entries = [(s, read_json(folder(arm, s) / "result.json")) for s in SEEDS
                   if (folder(arm, s) / "result.json").exists()]
        entries = [(s, e) for s, e in entries if e.get("complete")]
        if not entries:
            continue
        metrics = {r: {m: {"values": [e["final"][r][m] for _, e in entries],
            "mean": float(np.mean([e["final"][r][m] for _, e in entries])),
            "std": float(np.std([e["final"][r][m] for _, e in entries], ddof=1)) if len(entries) > 1 else 0.}
            for m in ["acc", "nmi", "ari"]} for r in ["posterior_sampled_z", "posterior_analytic"]}
        variance = [e["final"]["mean_posterior_variance"] for _, e in entries]
        summary["arms"][arm] = {"completed_seeds": [s for s,_ in entries], "metrics": metrics,
            "mean_posterior_variance": {"values": variance, "mean": float(np.mean(variance))}}
        a, b = metrics["posterior_sampled_z"], metrics["posterior_analytic"]
        lines.append(f"| {arm} | {[s for s,_ in entries]} | {100*a['acc']['mean']:.2f} ± {100*a['acc']['std']:.2f} | {100*b['acc']['mean']:.2f} | {a['nmi']['mean']:.4f} | {a['ari']['mean']:.4f} | {np.mean(variance):.6f} |")
    for treatment, control in [("fused_mu", "path_original"), ("fused_z", "path_original"),
                               ("fused_z", "fused_mu"), ("fused_mu", "projected_oracle"),
                               ("fused_z", "projected_oracle")]:
        if any(a not in summary["arms"] or len(summary["arms"][a]["completed_seeds"]) != 3 for a in [treatment, control]):
            continue
        result = {}
        for readout in ["posterior_sampled_z", "posterior_analytic"]:
            a = summary["arms"][treatment]["metrics"][readout]["acc"]["values"]
            b = summary["arms"][control]["metrics"][readout]["acc"]["values"]
            result[readout] = [100 * (x-y) for x,y in zip(a,b)]
        summary["paired_differences_pp"][f"{treatment}_minus_{control}"] = result
        d = result["posterior_sampled_z"]
        lines += ["", f"- {treatment} − {control}（采样百分点）：{', '.join(f'{x:+.2f}' for x in d)}；均值{np.mean(d):+.2f}。"]
    lines += ["", "μ/z两组严格配对。与旧投影组的比较同时改变了表示空间及每锚点候选/正例结构，不能把全部差异唯一归因于取消投影头。固定同一数据集三个种子，无新权重搜索；标签辅助收益不能当作无监督收益。"]
    save_json(OUT / "summary.json", summary)
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), ROOT / "experiments/audit_fused_latent_contrastive_path_vade.py",
        ROOT / "experiments/run_cross_view_contrastive_path_vade.py",
        ROOT / "experiments/run_multiview_path_vade_paper.py", ROOT / "experiments/run_local_consistency_path_vade.py",
        HCL_ROOT / "vade_hcl_mvc/models/multiview_vade.py", HCL_ROOT / "vade_hcl_mvc/models/deep_gmm_prior.py"]
    archived = {}
    for seed in SEEDS:
        for p in [ARCHIVE / f"initial_seed{seed}/model_prior.pt"] + [
            folder(arm, seed) / name for arm in ALL_ARMS[:2] for name in ["result.json", "final.pt", "predictions.npz"]]:
            archived[str(p)] = fingerprint(p)
    protocol = {"purpose": "direct fused-mu vs actual sampled-z SupCon; label-assisted diagnostic",
        "dataset": "uci6", "seeds": SEEDS, "epochs": EPOCHS, "batch_size": BATCH,
        "alpha": .1, "beta": BETA, "temperature": TEMPERATURE, "new_arms": NEW_ARMS,
        "projection_heads": False, "one_fused_representation_per_sample": True,
        "relations": "true same-class different-ID positives; true different-class negatives; no self",
        "no_positive_anchor": "skip anchor, count explicitly; all-no-positive batch returns differentiable zero",
        "contrast_normalization": "L2 only in contrast branch; reconstruction/prior receive raw z",
        "z_sampling": "one randn_like per batch; exact same z object used by decoder/prior/contrast in z arm",
        "mu_sampling": "VaDE still samples once; contrast uses fused mu directly",
        "optimizer": "Adam eps1e-4 network1e-4 prior.002; decay.9/10epochs; clip100 separately",
        "comparison": "mu vs z exact matched settings; old projection comparison also changes candidate structure",
        "criterion": "final epoch100 fixed-noise sampled original path ACC, report analytic/NMI/ARI; no best epoch",
        "hyperparameter_search": False, "unsupervised_claim": False, "independent_test_dataset": False,
        "paired_rng": "seed+100000, same initialization/eval epsilon, save every epoch order+training noise hashes",
        "replay": "head-free baseline seed15 must exactly match archived final model and prior",
        "sources": {str(p): fingerprint(p) for p in files}, "archive_sha256": archived,
        "data_sha256": fingerprint(HCL_ROOT / "data/handwritten.mat")}
    path = OUT / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise RuntimeError("Protocol/source mismatch; preserve old experiment and use new directory")
    save_json(path, protocol)
    for i, p in enumerate(files):
        dest = OUT / "sources" / f"{i}_{p.name}"
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(p, dest)
    save_json(OUT / "environment.json", {"python": sys.version, "executable": sys.executable,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "setup", "replay", "contrast"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(4)
    setup()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.stage in ["all", "replay"]:
        run(15, "path_original", device, replay=True)
    if args.stage in ["all", "contrast"]:
        replay = read_json(OUT / "replay_baseline_seed15/result.json")
        assert replay["complete"] and replay["baseline_replay_all_final_tensors_bitwise_equal"]
        for seed in SEEDS:
            for arm in NEW_ARMS:
                run(seed, arm, device)
    report()
    print(json.dumps({"status": "complete", "stage": args.stage, "report": str(OUT / "REPORT.md")}), flush=True)


if __name__ == "__main__":
    main()

"""Fixed best-model E target, paired M matching weights .5/1/2.

All fitting and readouts use X and the saved unsupervised R only.
Truth is loaded by report() after all fits finish. No old source is edited.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import shutil
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_r_raw_view_em as parent
from experiments.run_r_m_absorption_probe import posterior_kl

e = parent.e
d = parent.d
OUT = ROOT / "results/r_fixed_target_absorption"
WEIGHTS = [.5, 1., 2.]
STEPS = [0, 1, 5, 10, 25, 50, 100]


def folder(seed, weight): return OUT / f"eta{weight:g}" / f"seed{seed}"
def source(seed, name): return parent.OUT / "dynamic" / f"seed{seed}" / name


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = e.read(parent.OUT / "protocol.json")
    sources = [Path(__file__), Path(parent.__file__), Path(d.full.match.__file__),
               ROOT / "experiments/run_r_m_absorption_probe.py"]
    inputs = [source(s, name) for s in d.SEEDS for name in ["latest_checkpoint.pt", "final200.pt", "fresh_E200.npz"]]
    inputs += [e.ref.folder(s, "path_original") / "latest_checkpoint.pt" for s in d.SEEDS]
    protocol = {"seeds": d.SEEDS, "matching_weights": WEIGHTS, "snapshots_M_passes": STEPS,
        "start": "same consensus200 model/prior/optimizer/CPU+CUDA RNG/end100 LR for each weight; fresh post-M200 R fixed for entire100 added M passes",
        "M": "unchanged reconstruction + .1VaDE(fixedR) + eta KL(fixedR||current analytic P); update same encoder/decoder/fusion/prior groups",
        "target": "exact saved fresh_E200.r, not stale last_train_r; detached and SHA checked every M pass; no E/graph refresh",
        "pairing": "actual order and all epsilon bytes matched to original500 baseline records201:300",
        "readouts": "fixed eval epsilon; model sampled-z primary, analytic P secondary, target KL/agreement, deterministic fixed-noise objective; teacher R reported separately",
        "budget": "common100 added M passes, total300; no per-seed best-epoch selection; budget does not establish M global convergence",
        "followthrough_gate": "at M+100 eta>0.5 must have mean primary ACC>eta0.5 by >=1/6000 minus roundoff and >=initial mean, no seed worse than eta0.5; select highest mean then smaller eta. If passes, validate in refreshed-E/M continuation200:300 with same start/RNG",
        "labels_in_fit": False, "label_use": "report-only same-data development; historical high seeds and configuration selection not heldout",
        "sources": {**previous["sources"], **{str(p): e.base.fingerprint(p) for p in sources}},
        "inputs": {str(p): e.base.fingerprint(p) for p in inputs}, "data_sha256": previous["data_sha256"]}
    path = OUT / "protocol.json"
    if path.exists(): assert e.read(path) == protocol, "Fixed-target study frozen"
    else:
        e.save(path, protocol); (OUT / "sources").mkdir(exist_ok=True)
        for p in sources: shutil.copy2(p, OUT / "sources" / p.name)
    for path, sha in {**protocol["sources"], **protocol["inputs"]}.items(): assert e.base.fingerprint(Path(path)) == sha, path
    assert e.base.fingerprint(e.ref.HCL_ROOT / "data/handwritten.mat") == protocol["data_sha256"]


def network_parameters(model):
    return list(model.encoders.parameters())+list(model.decoders.parameters())+[model.view_logits]


def optimizer_for(model, prior):
    return torch.optim.Adam([{"params": network_parameters(model), "lr": 1e-4},
        {"params": list(prior.parameters()), "lr": .002}], eps=1e-4)


@torch.no_grad()
def measure(model, prior, views, epsilon, target, weight, path):
    model.eval(); lp, _, _, _, _ = d.full.ORIGINAL_POSTERIOR(model, prior, views, need_consensus=False)
    kl, _ = posterior_kl(prior, *e.ref.encode_all(model, views), target)
    mu, lv = e.ref.encode_all(model, views)
    sampled = prior.log_joint(mu+epsilon*(.5*lv).exp()).argmax(1)
    parts = []
    for start in range(0, len(target), 200):
        ids = slice(start, start+200)
        batch = [x[ids] for x in views]
        _, _, _, bm, bl = model.encode(batch)
        z = bm+epsilon[ids]*(.5*bl).exp()
        rec = sum(F.mse_loss(decoder(z), x, reduction="none").sum(1).mean() for decoder, x in zip(model.decoders, batch))
        reg = prior.vae_regularizer(bm, bl, target[ids])
        fit, _ = posterior_kl(prior, bm, bl, target[ids])
        parts.append([float(rec), float(reg), float(fit)])
    rec, reg, fit = np.mean(parts, axis=0)
    assert abs(fit-float(kl)) < 1e-10
    np.savez_compressed(path, logp=lp.cpu().numpy(), analytic=lp.argmax(1).cpu().numpy(), sampled=sampled.cpu().numpy())
    return {"target_KL": float(kl), "target_argmax_agreement": float((lp.argmax(1) == target.argmax(1)).double().mean()),
        "fixed_noise_reconstruction": float(rec), "fixed_target_regularizer": float(reg),
        "fixed_noise_objective": float(rec+.1*reg+weight*fit),
        "model_sha256": e.model_sha(model, prior), "output_sha256": e.base.fingerprint(path)}


def fit(device):
    d.full.match.configure()
    for seed in d.SEEDS:
        reference = torch.load(e.ref.folder(seed, "path_original") / "latest_checkpoint.pt", map_location="cpu", weights_only=False)["records"]
        for weight in WEIGHTS:
            dest = folder(seed, weight); dest.mkdir(parents=True, exist_ok=True)
            if (dest / "complete.json").exists(): continue
            views = e.features_only(device)
            model, prior, epsilon = e.ref.create_models(seed, views, device)
            opt = optimizer_for(model, prior)
            cp = torch.load(source(seed, "latest_checkpoint.pt"), map_location="cpu", weights_only=False)
            assert cp["epoch"] == 200
            model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"]); opt.load_state_dict(cp["optimizer"])
            torch.set_rng_state(cp["cpu_rng"])
            if device.type == "cuda": torch.cuda.set_rng_state(cp["cuda_rng"], device)
            del cp
            with np.load(source(seed, "fresh_E200.npz")) as file:
                target = torch.as_tensor(file["r"], device=device, dtype=torch.float64).detach()
                original_lp = file["logp"]
            assert not target.requires_grad and target.grad_fn is None
            target_sha = e.base.tensor_sha(target)
            d.full.match.ETA = weight
            history = [{"M_pass": 0, **measure(model, prior, views, epsilon, target, weight, dest / "pass0.npz")}]
            with np.load(dest / "pass0.npz") as file: assert np.array_equal(file["logp"], original_lp)
            records = []; network = network_parameters(model); started = time.perf_counter()
            for step in range(1, 101):
                model.train(); order = torch.randperm(len(target), device=device)
                noise = hashlib.sha256(); losses = []
                for ids in order.split(200):
                    opt.zero_grad(set_to_none=True)
                    total, _, contrast, rec, reg, ctx = e.base.loss_terms(model, prior, [x[ids] for x in views], target[ids], "em_only")
                    assert torch.isfinite(total) and float(contrast) == 0.
                    noise.update(ctx["noise"].detach().cpu().numpy().tobytes())
                    total.backward(); torch.nn.utils.clip_grad_norm_(network, 100.); torch.nn.utils.clip_grad_norm_(prior.parameters(), 100.)
                    opt.step(); losses.append(float(total.detach()))
                record = {"epoch": 200+step, "order_sha256": e.base.tensor_sha(order), "all_training_epsilon_sha256": noise.hexdigest()}
                assert record == reference[200+step-1], (seed, weight, step, "RNG mismatch")
                records.append(record)
                assert not target.requires_grad and target.grad is None and e.base.tensor_sha(target) == target_sha
                if step in STEPS:
                    row = {"M_pass": step, **measure(model, prior, views, epsilon, target, weight, dest / f"pass{step}.npz"),
                        "training_total": float(np.mean(losses))}
                    history.append(row)
                    e.save(dest / "progress.json", {"seed": seed, "weight": weight, "M_pass": step, "latest": row})
                if step % 25 == 0: print({"seed": seed, "weight": weight, "M_pass": step,
                    "target_KL": history[-1]["target_KL"], "seconds": round(time.perf_counter()-started, 1)}, flush=True)
            state = {"model": model.state_dict(), "prior": prior.state_dict(), "eval_epsilon": epsilon.cpu(), "optimizer": opt.state_dict(),
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
            torch.save(state, dest / "final100.pt")
            e.save(dest / "complete.json", {"seed": seed, "weight": weight, "history": history, "records": records,
                "target_sha256": target_sha, "R_detached_fixed": True, "labels_loaded": False})
            del model, prior, opt, views, target, state, network
            gc.collect()
            if device.type == "cuda": torch.cuda.empty_cache()
    print({"fit_complete": True, "labels_loaded": False}, flush=True)


def report(device):
    _, truth = e.ref.read_data("uci6", torch.device("cpu"))
    rows = []; checks = []; common = {}
    for seed in d.SEEDS:
        with np.load(source(seed, "fresh_E200.npz")) as file: teacher, original_lp = file["r"], file["logp"]
        baseline_prediction = original_lp.argmax(1)
        mapping = d.full.probe.controls.alignment(baseline_prediction, truth, 10)
        baseline_correct = mapping[baseline_prediction] == truth
        teacher_correct = mapping[teacher.argmax(1)] == truth
        repaired = ~baseline_correct & teacher_correct
        teacher_new = baseline_correct & ~teacher_correct
        for weight in WEIGHTS:
            dest = folder(seed, weight); completed = e.read(dest / "complete.json")
            if seed in common: assert completed["records"] == common[seed]
            else: common[seed] = completed["records"]
            assert completed["R_detached_fixed"]
            for h in completed["history"]:
                path = dest / f"pass{h['M_pass']}.npz"; assert e.base.fingerprint(path) == h["output_sha256"]
                with np.load(path) as file: data = dict(file)
                analytic = e.base.evaluate_labels(data["analytic"], truth); sampled = e.base.evaluate_labels(data["sampled"], truth)
                correct = mapping[data["analytic"]] == truth
                row = {"seed": seed, "weight": weight, **h, "sampled": sampled, "analytic": analytic,
                    "teacher_ACC": float(teacher_correct.mean()), "teacher_repaired_total": int(repaired.sum()),
                    "teacher_repaired_learned": int((repaired & correct).sum()),
                    "teacher_new_error_total": int(teacher_new.sum()), "teacher_new_errors_inherited": int((teacher_new & ~correct).sum()),
                    "corrected_vs_initialP": int((~baseline_correct & correct).sum()), "new_errors_vs_initialP": int((baseline_correct & ~correct).sum())}
                rows.append(row)
            # Independently recompute final model predictions and fixed-target objective.
            views = e.features_only(device); model, prior, epsilon = e.ref.create_models(seed, views, device)
            cp = torch.load(dest / "final100.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"])
            target = torch.as_tensor(teacher, device=device, dtype=torch.float64).detach()
            audit_path = dest / "audit_final.npz"
            measured = measure(model, prior, views, epsilon, target, weight, audit_path)
            final = completed["history"][-1]
            for key in ["target_KL", "fixed_noise_objective", "target_argmax_agreement", "model_sha256"]: assert measured[key] == final[key], key
            with np.load(audit_path) as file, np.load(dest / "pass100.npz") as saved:
                assert all(np.array_equal(file[k], saved[k]) for k in saved.files)
            metric = e.base.evaluate(model, prior, views, truth, epsilon)
            assert metric["posterior_sampled_z"] == rows[-1]["sampled"] and metric["posterior_analytic"] == rows[-1]["analytic"]
            checks.append({"seed": seed, "weight": weight, "model_metrics_objective_recomputed": True})
            del model, prior, cp, views, target
    means = {}; lines = ["# 固定最终R：M步匹配权重对照", "", "三个种子从同一共识200轮模型、优化器和随机状态开始；固定各自最终R，追加相同100次M遍历。训练只用X和原算法生成的R，标签仅在本报告用于开发评价。", "",
        "| 匹配权重 | 追加M次数 | 模型ACC% | 解析P ACC% | 目标KL | E纠正样本已学会/总数 | 相对初始P纠正/新增错误 |", "|---|---:|---:|---:|---:|---|---|"]
    for weight in WEIGHTS:
        means[f"eta{weight:g}"] = {}
        for step in STEPS:
            selected = [x for x in rows if x["weight"] == weight and x["M_pass"] == step]
            item = {"sampled_ACC": float(np.mean([x["sampled"]["acc"] for x in selected])),
                "analytic_ACC": float(np.mean([x["analytic"]["acc"] for x in selected])),
                "target_KL": float(np.mean([x["target_KL"] for x in selected])),
                "target_agreement": float(np.mean([x["target_argmax_agreement"] for x in selected])),
                "per_seed_sampled": [x["sampled"]["acc"] for x in selected],
                **{key: sum(x[key] for x in selected) for key in ["teacher_repaired_total", "teacher_repaired_learned", "teacher_new_errors_inherited", "corrected_vs_initialP", "new_errors_vs_initialP"]}}
            means[f"eta{weight:g}"][str(step)] = item
            lines.append(f"| {weight:g} | {step} | {100*item['sampled_ACC']:.3f} | {100*item['analytic_ACC']:.3f} | {item['target_KL']:.6f} | {item['teacher_repaired_learned']}/{item['teacher_repaired_total']} | {item['corrected_vs_initialP']}/{item['new_errors_vs_initialP']} |")
    control = means["eta0.5"]["100"]; initial = means["eta0.5"]["0"]
    eligible = [w for w in WEIGHTS[1:] if means[f"eta{w:g}"]["100"]["sampled_ACC"] > control["sampled_ACC"]+1e-12
        and means[f"eta{w:g}"]["100"]["sampled_ACC"] >= initial["sampled_ACC"]-1e-12
        and all(a >= b-1e-12 for a, b in zip(means[f"eta{w:g}"]["100"]["per_seed_sampled"], control["per_seed_sampled"]))]
    eligible.sort(key=lambda w: (-round(means[f"eta{w:g}"]["100"]["sampled_ACC"], 12), w))
    selected = eligible[0] if eligible else None
    lines += ["", f"原固定R目标的平均ACC为97.900%；它是教师输出，不能混称模型成绩。按预先门槛选中的完整E/M验证权重：{selected}。", "",
        "本实验100次追加M均固定同一份R，没有刷新图/E。固定R对照不能直接代替完整E/M结果。所有种子用相同遍历数，不按各自最好ACC拼接。数值变化不保证M全局收敛。选权重属于同数据开发。"]
    (OUT / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    e.save(OUT / "summary.json", {"rows": rows, "means": means, "selected_for_EM": selected,
        "teacher_mean_ACC": float(np.mean([x["teacher_ACC"] for x in rows if x["M_pass"] == 0])), "labels_in_training": False})
    e.save(OUT / "FINAL_AUDIT.json", {"passed": True, "recomputed_final_models": checks, "actual_M_passes": 900,
        "actual_order_epsilon_paired": True, "R_detached_fixed_every_pass": True, "sources_inputs_data_verified": True,
        "labels_in_training": False})
    print({"M100": {key: value["100"] for key, value in means.items()}, "selected_for_EM": selected}, flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("phase", choices=["fit", "report"])
    args = parser.parse_args(); torch.set_num_threads(2); setup()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase == "fit": fit(device)
    else: report(device)


if __name__ == "__main__": main()

"""Frozen-model temperature E screen and label-free aligned per-view evidence.

prepare/fit read X only. Truth is loaded solely by report().
This is development on the same dataset and historically selected seeds.
"""
from pathlib import Path
import argparse
import shutil
import sys
import time
import numpy as np
import torch
from scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_r_dynamic_graph_em as d

e = d.e
OUT = ROOT / "results/r_temperature_view_probe"
TEMPERATURES = [1., 1.5, 2., 4., 8.]
GMM = dict(n_components=10, covariance_type="full", n_init=5,
           max_iter=1000, tol=1e-4, reg_covar=1e-4)


def folder(seed): return OUT / f"seed{seed}"
def trace_path(seed): return d.OUT / "fresh_readouts" / f"dynamic_rebuilt_seed{seed}.npz"
def tempered(logp, temperature):
    if temperature == 1.: return logp.copy()
    value = np.asarray(logp, dtype=np.float64) / temperature
    return value - logsumexp(value, axis=1, keepdims=True)


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = e.read(d.OUT / "protocol.json")
    sources = [Path(__file__), Path(d.__file__), Path(d.full.solver.__file__)]
    inputs = [p for s in d.SEEDS for p in [trace_path(s), d.folder(s, "dynamic") / "final200.pt"]]
    protocol = {
        "seeds": d.SEEDS, "source": "every-M dynamic graph models after M200",
        "temperatures": TEMPERATURES, "E": "same anchor.1 SKL.3 negative1; replace anchor P by softmax(logP/T) only",
        "pair_policy": "positive AND negative pairs/weights frozen from original untempered model; no confidence threshold on tempered P",
        "solver": "unchanged exact-row stationary residual<=1e-5; T1 bitwise replay required",
        "model_updates": False, "training_labels": False,
        "view_readouts": ["each individual q_v scored by SAME trained prior", "independent full-cov GMM on each raw view mu, aligned to fused P via soft contingency Hungarian WITHOUT truth"],
        "view_GMM": GMM, "view_GMM_seed": "seed+310000+view_index",
        "combination": "unweighted arithmetic mean and hard vote of six aligned posteriors; ties broken by original fused logP",
        "warning": "any-view correct is posthoc oracle coverage, not a deployable selector; per-view models share trained encoders and are not statistically independent",
        "selection": "same-data development using historically high seeds; screen can guide later full EM, not a heldout result",
        "next_EM_gate": "if a T>1 increases mean R ACC over T1 without decreasing any seed, choose highest mean then smaller T; warm T to1 by epoch100, same200 M and optional common300 check",
        "sources": {**previous["sources"], **{str(p): e.base.fingerprint(p) for p in sources}},
        "inputs": {str(p): e.base.fingerprint(p) for p in inputs},
        "initials": previous["initials"], "data_sha256": previous["data_sha256"]}
    path = OUT / "protocol.json"
    if path.exists(): assert e.read(path) == protocol, "Frozen probe protocol changed"
    else:
        e.save(path, protocol)
        (OUT / "sources").mkdir(exist_ok=True)
        for p in sources: shutil.copy2(p, OUT / "sources" / p.name)


def verify_sources():
    protocol = e.read(OUT / "protocol.json")
    for path, sha in {**protocol["sources"], **protocol["inputs"], **protocol["initials"]}.items():
        assert e.base.fingerprint(Path(path)) == sha, path
    assert e.base.fingerprint(e.ref.HCL_ROOT / "data/handwritten.mat") == protocol["data_sha256"]


@torch.no_grad()
def prepare(device):
    views = e.features_only(device)
    for seed in d.SEEDS:
        dest = folder(seed); dest.mkdir(exist_ok=True)
        if (dest / "views.json").exists(): continue
        model, prior, _ = e.ref.create_models(seed, views, device)
        cp = torch.load(d.folder(seed, "dynamic") / "final200.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"])
        sha = e.model_sha(model, prior)
        lp, _, _, _, _ = d.full.ORIGINAL_POSTERIOR(model, prior, views, need_consensus=False)
        with np.load(trace_path(seed)) as original:
            assert np.array_equal(lp.cpu().numpy(), original["logp"])
        means, logvars, _, _, _ = model.encode(views)
        shared = []; independent = []; info = []
        fused = lp.exp().cpu().numpy()
        for v, (mu, lv) in enumerate(zip(means, logvars)):
            score = prior.log_path_probabilities[None] - e.base.gaussian_kl_matrix(prior, mu, lv)
            shared.append(score.softmax(1).cpu().numpy())
            x = mu.cpu().numpy().astype(np.float64)
            start = time.perf_counter()
            with threadpool_limits(limits=2):
                gm = GaussianMixture(**GMM, random_state=seed+310000+v).fit(x)
                q = gm.predict_proba(x)
            source, target = linear_sum_assignment(-(q.T @ fused))
            aligned = np.zeros_like(q); aligned[:, target] = q[:, source]
            independent.append(aligned)
            info.append({"view": v, "converged": bool(gm.converged_), "iterations": int(gm.n_iter_),
                         "lower_bound": float(gm.lower_bound_), "component_to_fused": dict(zip(map(str, source), map(int, target))),
                         "seconds": time.perf_counter()-start})
        assert e.model_sha(model, prior) == sha
        output = dest / "views.npz"
        np.savez_compressed(output, logp=lp.cpu().numpy(), shared=np.stack(shared), independent=np.stack(independent))
        e.save(dest / "views.json", {"seed": seed, "source_model_sha256": sha, "model_unchanged": True,
                                      "labels_loaded": False, "GMMs": info, "output_sha256": e.base.fingerprint(output)})
        print({"prepared_seed": seed, "GMMs_converged": sum(x["converged"] for x in info)}, flush=True)
        del model, prior, cp
    print({"prepare_complete": True, "labels_loaded": False}, flush=True)


def fit():
    for seed in d.SEEDS:
        dest = folder(seed); dest.mkdir(exist_ok=True)
        with np.load(trace_path(seed)) as file: original = dict(file)
        for temperature in TEMPERATURES:
            name = f"T{temperature:g}"
            if (dest / f"{name}.json").exists(): continue
            trace = {**original, "logp": tempered(original["logp"], temperature)}
            assert np.array_equal(trace["logp"].argmax(1), original["logp"].argmax(1))
            r, stats = d.full.solver.solve(trace)
            assert stats["converged"], (seed, temperature, stats)
            if temperature == 1.: assert np.array_equal(r, original["r"])
            output = dest / f"{name}.npz"
            np.savez_compressed(output, r=r, logp=trace["logp"])
            e.save(dest / f"{name}.json", {"seed": seed, "temperature": temperature, "stats": stats,
                "labels_loaded": False, "pairs_unchanged": True, "T1_exact_replay": temperature == 1.,
                "source_sha256": e.base.fingerprint(trace_path(seed)), "output_sha256": e.base.fingerprint(output)})
            print({"seed": seed, "temperature": temperature, "changes": stats["argmax_changes"],
                   "seconds": round(stats["seconds"], 2)}, flush=True)
    print({"fit_complete": True, "labels_loaded": False}, flush=True)


def combine(probabilities, logp):
    predictions = probabilities.argmax(2)
    votes = np.eye(probabilities.shape[2])[predictions].sum(0)
    vote = np.where(votes == votes.max(1, keepdims=True), logp, -np.inf).argmax(1)
    return probabilities.mean(0).argmax(1), vote


def report():
    verify_sources()
    # All label-free inference is complete before truth enters.
    _, truth = e.ref.read_data("uci6", torch.device("cpu"))
    rows = []; evidence = []
    for seed in d.SEEDS:
        with np.load(trace_path(seed)) as file: original = dict(file)
        lp = original["logp"]; pred = lp.argmax(1)
        mapping = d.full.probe.controls.alignment(pred, truth, lp.shape[1])
        raw_correct = mapping[pred] == truth
        positive = d.full.probe.controls.pair_arrays(original, "pos")
        for temperature in TEMPERATURES:
            name = f"T{temperature:g}"; meta = e.read(folder(seed) / f"{name}.json")
            assert e.base.fingerprint(folder(seed) / f"{name}.npz") == meta["output_sha256"]
            with np.load(folder(seed) / f"{name}.npz") as file: r = file["r"]
            diag = d.full.probe.controls.diagnose(lp, r, positive, truth, False)
            optimal = e.base.evaluate_labels(r.argmax(1), truth)
            assert abs(optimal["acc"] - diag["acc"]) < 1e-12
            rows.append({"seed": seed, "temperature": temperature, **diag, "stats": meta["stats"]})
        path = folder(seed) / "views.npz"; meta = e.read(folder(seed) / "views.json")
        assert e.base.fingerprint(path) == meta["output_sha256"]
        with np.load(path) as file: data = dict(file)
        for kind in ["shared", "independent"]:
            q = data[kind]; vp = q.argmax(2)
            correct = mapping[vp] == truth[None, :]
            mean, vote = combine(q, lp)
            row = {"seed": seed, "kind": kind, "raw_errors": int((~raw_correct).sum()),
                   "any_view_correct_on_errors": int((correct.any(0) & ~raw_correct).sum()),
                   "at_least3_views_correct_on_errors": int(((correct.sum(0) >= 3) & ~raw_correct).sum()),
                   "at_least4_views_correct_on_errors": int(((correct.sum(0) >= 4) & ~raw_correct).sum()),
                   "all_views_wrong_on_errors": int((~correct.any(0) & ~raw_correct).sum()),
                   "view_acc_fused_mapping": correct.mean(1).tolist(),
                   "view_acc_posthoc_optimal_mapping": [e.base.evaluate_labels(vp[v], truth)["acc"] for v in range(6)]}
            for name, value in [("mean", mean), ("vote", vote)]:
                good = mapping[value] == truth
                row[name] = {"acc": float(good.mean()), "corrected": int((good & ~raw_correct).sum()),
                             "new_errors": int((~good & raw_correct).sum()), "net_corrected": int(good.sum()-raw_correct.sum())}
            evidence.append(row)
    panels = {}
    for t in TEMPERATURES:
        group = [x for x in rows if x["temperature"] == t]
        panels[f"T{t:g}"] = {"temperature": t, "mean_acc": float(np.mean([x["acc"] for x in group])),
            "per_seed_acc": [x["acc"] for x in group],
            **{k: sum(x[k] for x in group) for k in ["corrected", "new_errors", "net_corrected", "raw_errors"]}}
    baseline = panels["T1"]
    eligible = [x for x in panels.values() if x["temperature"] > 1 and x["mean_acc"] > baseline["mean_acc"]+1e-12
                and all(a >= b-1e-12 for a, b in zip(x["per_seed_acc"], baseline["per_seed_acc"]))]
    selected = sorted(eligible, key=lambda x: (-x["mean_acc"], x["temperature"]))
    summary = {"panels": panels, "rows": rows, "view_evidence": evidence,
               "selected_temperature_for_EM": selected[0]["temperature"] if selected else None,
               "gate_passed": bool(selected), "model_updates": False, "same_data_development": True}
    e.save(OUT / "summary.json", summary)
    lines = ["# 温度 E 步与单视图纠错证据", "", "固定当前动态图200轮模型、原始正负边，仅改变E锚定概率。不是完整E/M训练结果；R与模型ACC分开。真实类别仅在本报告用于开发评价。", "",
             "| 温度 | R平均ACC% | 种子6/5/7 ACC% | 纠正 | 新增错误 | 净纠正（相对原始P） |", "|---|---:|---|---:|---:|---:|"]
    for item in panels.values():
        seeds = "/".join(f"{100*x:.2f}" for x in item["per_seed_acc"])
        lines.append(f"| {item['temperature']:g} | {100*item['mean_acc']:.3f} | {seeds} | {item['corrected']} | {item['new_errors']} | {item['net_corrected']} |")
    lines += ["", "## 单视图诊断", "", "shared表示单视图q直接使用同一个已训练先验；independent表示各单视图mu独立拟合GMM，再以与融合P的软重合对齐簇编号，全程不看真实类别。编码器仍来自同一已训练模型，不声称视图统计独立。", "", "至少一个视图正确属于事后oracle覆盖；实际可用读出是无标签均值/投票。覆盖和纠错次数按三个种子累计，同一样本可能重复。", "",
              "| 读出 | 原P错分 | 至少1视图正确 | 至少3视图正确 | 至少4视图正确 | 均值ACC%（纠正/新增） | 投票ACC%（纠正/新增） |", "|---|---:|---:|---:|---:|---|---|"]
    for kind in ["shared", "independent"]:
        group = [x for x in evidence if x["kind"] == kind]
        aggregate = {k: sum(x[k] for x in group) for k in ["raw_errors", "any_view_correct_on_errors", "at_least3_views_correct_on_errors", "at_least4_views_correct_on_errors"]}
        text = []
        for method in ["mean", "vote"]:
            text.append(f"{100*np.mean([x[method]['acc'] for x in group]):.3f} ({sum(x[method]['corrected'] for x in group)}/{sum(x[method]['new_errors'] for x in group)})")
        lines.append(f"| {kind} | {aggregate['raw_errors']} | {aggregate['any_view_correct_on_errors']} | {aggregate['at_least3_views_correct_on_errors']} | {aggregate['at_least4_views_correct_on_errors']} | {text[0]} | {text[1]} |")
    lines += ["", f"预先指定的完整EM门槛：平均R优于T1且三个种子均不下降。本轮选中温度：{summary['selected_temperature_for_EM']}。", "", "本实验不证明温度退火完整训练有效，也不能将oracle视图覆盖当作已实现增益。"]
    (OUT / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    e.save(OUT / "FINAL_AUDIT.json", {"passed": True, "source_and_input_hashes_verified": True,
        "T1_bitwise_replays": 3, "E_solutions": len(rows), "unconverged": sum(not x["stats"]["converged"] for x in rows),
        "GMM_converged": sum(x["converged"] for s in d.SEEDS for x in e.read(folder(s)/"views.json")["GMMs"]),
        "labels_only_in_report": True, "training_model_updates": False})
    print({"panels": panels, "selected_temperature_for_EM": summary["selected_temperature_for_EM"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("phase", choices=["prepare", "fit", "report"])
    args = parser.parse_args(); torch.set_num_threads(2); setup(); verify_sources()
    if args.phase == "prepare": prepare(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    elif args.phase == "fit": fit()
    else: report()


if __name__ == "__main__": main()

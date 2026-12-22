"""Frozen-model E comparison: quadratic graph versus old symmetric KL.

Only X is read during preparation/optimization. Labels enter report() only.
"""
from pathlib import Path
import argparse
import shutil
import sys
import time
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_r_strength_em as parent
from experiments import run_r_e_step_controls as controls
from experiments import r_directed_kl_solver as rowsolver

e = parent.exp
OUT = ROOT / "results/r_graph_divergence_probe"
MODELS = ROOT / "results/r_m_alignment_curriculum/delay0.5"
SEEDS = [6, 5, 7]
STAGES = [100, 200]
VARIANTS = {"quadratic": {"quadratic": 1., "skl": 0.}}
for weight in [.03, .1, .3, 1.]:
    VARIANTS[f"replace_skl{weight:g}"] = {"quadratic": 0., "skl": weight}
for weight in [.03, .1]:
    VARIANTS[f"add_skl{weight:g}"] = {"quadratic": 1., "skl": weight}
ANCHOR = .1


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), Path(parent.__file__), Path(controls.__file__),
               Path(rowsolver.__file__), Path(e.__file__),
               ROOT / "experiments/run_local_consistency_path_vade.py"]
    inputs = [MODELS / f"seed{s}/final{stage}.pt" for s in SEEDS for stage in STAGES]
    inputs += [parent.OUT / "geometry" / f"seed{s}.npz" for s in SEEDS]
    protocol = {"seeds": SEEDS, "stages": STAGES, "variants": VARIANTS,
        "source_models": str(MODELS), "anchor": ANCHOR, "negative_weight": 1.,
        "positive_graph": parent.GEOMETRY,
        "positive_loss": "quadratic*sum(w*||Ri-Rj||^2) + skl*.5*sum(w*(Ri-Rj)*(logRi-logRj))",
        "same_pairs_per_context": True, "weights_separately_sum_one": True,
        "labels_in_prepare_or_fit": False, "model_updates": False,
        "solver": "quadratic reference mirror; SKL analytic sparse logit L-BFGS max500 followed by at most2000 damped exact row responses; row residual<=1e-5",
        "start": "log(max(P,1e-6)) normalized, only initialization; P energy never clipped; retain original P if objective lower",
        "row_numerics": "row response uses Lambert W; log(max(R,1e-300)) for underflow only, P energy unchanged",
        "convergence": "row-minimizer fixed-point probability residual<=1e-5; logit gradient also saved; no claim of global minimum",
        "selection": "all settings fixed before labels; exploratory development on same dataset, historically selected seeds",
        "sources": {str(p): e.base.fingerprint(p) for p in sources},
        "inputs": {str(p): e.base.fingerprint(p) for p in inputs}}
    path = OUT / "protocol.json"
    if path.exists():
        assert e.read(path) == protocol, "Frozen graph divergence protocol changed"
    else:
        e.save(path, protocol)
        (OUT / "sources").mkdir(exist_ok=True)
        for p in sources:
            shutil.copy2(p, OUT / "sources" / p.name)


def operators(trace):
    n = len(trace["logp"])
    adjacency = controls.adjacency(controls.pair_arrays(trace, "pos"), n)
    degree = np.asarray(adjacency.sum(1)).ravel()
    laplacian = sparse.diags(degree) - adjacency
    negative = controls.adjacency(controls.pair_arrays(trace, "neg"), n)
    return adjacency, degree, laplacian, negative


def objective(flat, logp, ops, config):
    n, k = logp.shape
    logits = flat.reshape(n, k)
    logr = logits - logsumexp(logits, axis=1, keepdims=True)
    r = np.exp(logr)
    adjacency, degree, lap, negative = ops
    lr, ll, nr = lap @ r, lap @ logr, negative @ r
    kl = float(np.sum(r * (logr - logp)) / n)
    quadratic = float(np.sum(r * lr))
    skl = float(.5 * np.sum(r * ll))
    neg = float(.5 * np.sum(r * nr))
    q, s = config["quadratic"], config["skl"]
    raw = ANCHOR / n * (logr - logp) + 2 * q * lr + nr + .5 * s * ll
    grad = r * (raw - np.sum(r * raw, axis=1, keepdims=True))
    grad += .5 * s * (lr - r * lr.sum(1, keepdims=True))
    value = ANCHOR * kl + q * quadratic + s * skl + neg
    return float(n * value), (n * grad).ravel(), {
        "anchor_kl": kl, "quadratic_graph": quadratic, "symmetric_kl_graph": skl,
        "negative_overlap": neg}


def row_candidate(logr, logp, ops, config):
    adjacency, degree, lap, negative = ops
    r = np.exp(logr)
    q, s = config["quadratic"], config["skl"]
    coefficient = ANCHOR / len(r) + .5 * s * degree[:, None]
    logits = (ANCHOR / len(r) * logp + .5 * s * (adjacency @ logr)
              - 2 * q * (lap @ r) - negative @ r) / coefficient
    logits -= logsumexp(logits, axis=1, keepdims=True)
    teacher = .5 * s * (adjacency @ r) / coefficient
    return rowsolver.row_solution(logits, np.zeros_like(r), teacher)


def row_residual(logr, logp, ops, config):
    return float(np.max(abs(row_candidate(logr, logp, ops, config) - np.exp(logr))))


def solve(trace, config, limit=500):
    started = time.perf_counter()
    if config["skl"] == 0:
        r, stats, _ = controls.solve(trace, controls.VARIANTS["anchor0.1"])
        return r, np.log(np.maximum(r, 1e-300)), stats
    logp = trace["logp"].astype(np.float64)
    ops = operators(trace)
    n, k = logp.shape
    def fun(x):
        value, grad, _ = objective(x, logp, ops, config)
        return value, grad
    before = fun(logp.ravel())[0] / n
    start = np.maximum(logp, np.log(1e-6))
    start -= logsumexp(start, axis=1, keepdims=True)
    attempts = []
    for budget in [limit]:
        opt = minimize(fun, start.ravel(), method="L-BFGS-B", jac=True,
            options={"maxiter": budget, "maxls": 50, "ftol": 1e-15,
                     "gtol": 1e-8, "maxcor": 20})
        logr = opt.x.reshape(n, k)
        logr -= logsumexp(logr, axis=1, keepdims=True)
        residual = row_residual(logr, logp, ops, config)
        attempts.append({"iterations": int(opt.nit), "evaluations": int(opt.nfev),
                         "message": str(opt.message), "residual": residual})
        start = logr
        if residual <= 1e-5:
            break
    # Logit gradients can vanish at tiny probabilities before R is stationary.
    # Exact row responses measure and remove that saturation without labels.
    row_updates = 0
    value = objective(logr.ravel(), logp, ops, config)[0]
    for iteration in range(2000):
        r = np.exp(logr)
        candidate = row_candidate(logr, logp, ops, config)
        residual = float(np.max(abs(candidate-r)))
        if residual <= 1e-5:
            break
        step = 1.
        for backtrack in range(40):
            trial = (1-step)*r + step*candidate
            trial_log = np.log(np.maximum(trial, 1e-300))
            trial_log -= logsumexp(trial_log, axis=1, keepdims=True)
            trial_value = objective(trial_log.ravel(), logp, ops, config)[0]
            if trial_value <= value + 1e-11:
                break
            step *= .5
        else:
            break
        logr, value = trial_log, trial_value
        row_updates = iteration + 1
    residual = row_residual(logr, logp, ops, config)
    value, gradient, terms = objective(logr.ravel(), logp, ops, config)
    if value / n > before:
        logr = logp.copy()
        value, gradient, terms = objective(logr.ravel(), logp, ops, config)
        residual = row_residual(logr, logp, ops, config)
    r = np.exp(logr)
    assert np.isfinite(r).all() and value / n <= before + 1e-9
    assert np.max(abs(r.sum(1) - 1)) < 1e-10
    stats = {"objective_before": before, "objective_after": value / n, **terms,
        "attempts": attempts, "row_updates": row_updates,
        "residual": residual, "converged": residual <= 1e-5,
        "max_scaled_logit_gradient": float(abs(gradient).max()),
        "argmax_changes": int((r.argmax(1) != logp.argmax(1)).sum()),
        "mean_l1_change": float(np.mean(abs(r - np.exp(logp)).sum(1))),
        "seconds": time.perf_counter() - started}
    return r, logr, stats


def prepare(device):
    views = e.features_only(device)
    for seed in SEEDS:
        model, prior, _ = e.ref.create_models(seed, views, device)
        graph = dict(np.load(parent.OUT / "geometry" / f"seed{seed}.npz"))
        pos = e.positive_pairs(graph, parent.GEOMETRY, device)
        near = torch.as_tensor(graph["near"], device=device)
        priority = e.negative_priority(len(views[0]), seed, device)
        for stage in STAGES:
            out = OUT / f"seed{seed}/stage{stage}"
            out.mkdir(parents=True, exist_ok=True)
            if (out / "input.json").exists():
                continue
            state = torch.load(MODELS / f"seed{seed}/final{stage}.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            prior.load_state_dict(state["prior"])
            sha = e.model_sha(model, prior)
            logp, agreement, _, _, _ = e.posterior(model, prior, views)
            neg = e.negative_pairs(logp, agreement, near, priority, .9)
            assert e.model_sha(model, prior) == sha
            np.savez_compressed(out / "input.npz", logp=logp.cpu().numpy(),
                agreement=agreement.cpu().numpy(),
                **{f"{name}_{key}": x.cpu().numpy() for name, pair in [("pos", pos), ("neg", neg)]
                   for key, x in zip(["src", "dst", "weight"], pair)})
            e.save(out / "input.json", {"model_unchanged": True, "model_sha256": sha,
                "input_sha256": e.base.fingerprint(out / "input.npz"), "labels_loaded": False})
            print({"prepared_seed": seed, "stage": stage}, flush=True)


def fit():
    for seed in SEEDS:
        for stage in STAGES:
            out = OUT / f"seed{seed}/stage{stage}"
            meta = e.read(out / "input.json")
            assert e.base.fingerprint(out / "input.npz") == meta["input_sha256"]
            with np.load(out / "input.npz") as source:
                trace = dict(source)
            for name, config in VARIANTS.items():
                if (out / f"{name}.json").exists():
                    continue
                r, logr, stats = solve(trace, config)
                np.savez_compressed(out / f"{name}.npz", r=r, logr=logr)
                e.save(out / f"{name}.json", {"seed": seed, "stage": stage, "variant": name,
                    "stats": stats, "input_sha256": meta["input_sha256"],
                    "output_sha256": e.base.fingerprint(out / f"{name}.npz"), "labels_loaded": False})
                print({"seed": seed, "stage": stage, "variant": name, "stats": stats}, flush=True)


def report():
    protocol = e.read(OUT / "protocol.json")
    for path, sha in {**protocol["sources"], **protocol["inputs"]}.items():
        assert e.base.fingerprint(Path(path)) == sha
    _, truth = e.ref.read_data("uci6", torch.device("cpu"))
    results = []
    for seed in SEEDS:
        for stage in STAGES:
            out = OUT / f"seed{seed}/stage{stage}"
            meta = e.read(out / "input.json")
            assert e.base.fingerprint(out / "input.npz") == meta["input_sha256"]
            with np.load(out / "input.npz") as data:
                trace = dict(data)
            pos = controls.pair_arrays(trace, "pos")
            for name in VARIANTS:
                info = e.read(out / f"{name}.json")
                assert e.base.fingerprint(out / f"{name}.npz") == info["output_sha256"]
                with np.load(out / f"{name}.npz") as data:
                    diag = controls.diagnose(trace["logp"], data["r"], pos, truth, False)
                results.append({**info, **diag})
    panels = {}
    lines = ["# 同一邻居图上的二次距离与对称KL对照", "",
        "固定当前较好版本delay0.5的100/200轮模型；相同模型P、相同正负边、anchor=0.1、负例权重1，只改变正例图损失。真实标签仅在本报告中读取。", "",
        "当前二次项本身就是图平滑。SKL=.5×加权(Ri−Rj)·(logRi−logRj)，沿用旧版对称KL形式；替换或叠加不引入新邻居信息。两个损失量纲不同，系数不能直接等同比较。", ""]
    for stage in STAGES:
        panel = {}
        panels[str(stage)] = panel
        lines += [f"## 模型阶段{stage}", "", "| E正例约束 | R平均ACC% | 种子6/5/7 ACC% | 纠正 | 新增错误 | 净纠正 | 未达E容差 |",
                  "|---|---:|---|---:|---:|---:|---:|"]
        for name in VARIANTS:
            group = [x for x in results if x["stage"] == stage and x["variant"] == name]
            item = {key: sum(x[key] for x in group) for key in ["corrected", "new_errors", "net_corrected", "raw_errors"]}
            item.update({"mean_acc": float(np.mean([x["acc"] for x in group])),
                "per_seed_acc": [x["acc"] for x in group],
                "unconverged": sum(not x["stats"]["converged"] for x in group),
                "max_residual": max(x["stats"]["residual"] for x in group)})
            panel[name] = item
            per_seed = "/".join(f"{100*x:.2f}" for x in item["per_seed_acc"])
            lines.append(f"| {name} | {100*item['mean_acc']:.3f} | {per_seed} | {item['corrected']} | {item['new_errors']} | {item['net_corrected']} | {item['unconverged']} |")
    lines += ["", "这是固定模型后的R读出，不能当成完整E/M训练后的模型ACC。E收敛判据是逐行最优响应的最大概率差≤1e-5，不声称非凸目标全局最优；未达容差的行不作确定性优劣结论。", "",
        "仍属同数据开发比较，3个种子是历史筛选子集，无独立测试集。图错误边仍可能被对称KL放大；不使用真实标签删边或选训练正负例。"]
    e.save(OUT / "summary.json", {"rows": results, "panels": panels})
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    e.save(OUT / "AUDIT.json", {"results": len(results), "hashes_verified": True,
        "all_models_unchanged": True, "labels_in_fit": False,
        "unconverged": sum(not x["stats"]["converged"] for x in results),
        "max_residual": max(x["stats"]["residual"] for x in results)})
    print(panels, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "fit", "report"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    setup()
    if args.phase == "prepare":
        prepare(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    elif args.phase == "fit":
        fit()
    else:
        report()


if __name__ == "__main__":
    main()

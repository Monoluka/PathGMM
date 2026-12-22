"""Full paired EM: raw-view consensus corrects E anchors after epoch100.

First100 is exact original dynamic graph, checked bitwise at model/prior.
The selected view models use no truth and are fixed; their cluster numbering
is aligned to current fused P by soft contingency in each E step.
"""
from pathlib import Path
import argparse
import shutil
import sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_r_raw_view_e_step as screen

d = screen.d
e = d.e
OUT = ROOT / "results/r_raw_view_em"
BASELINE = ROOT / "results/r_dynamic_graph_em"
ORIGINAL_SOLVE = d.full.solver.solve
CURRENT_EPOCH = 0
RAW = None
CONFIG = {"votes": 4, "mix": 1.}


def align_raw(logp):
    p = np.exp(logp); aligned = []; mappings = []
    for q in RAW:
        source, target = linear_sum_assignment(-(q.T @ p))
        value = np.zeros_like(q); value[:, target] = q[:, source]
        aligned.append(value); mappings.append(target.tolist())
    return np.stack(aligned), mappings


def solve_epoch(trace, epoch):
    if epoch <= 100:
        r, stats = ORIGINAL_SOLVE(trace)
        return r, {**stats, "view_anchor_active": False, "gated_rows": 0}
    q, mappings = align_raw(trace["logp"])
    anchor, gate = screen.adjusted_anchor(trace["logp"], q, CONFIG)
    assert np.array_equal(anchor[~gate], trace["logp"][~gate])
    r, stats = ORIGINAL_SOLVE({**trace, "logp": anchor})
    return r, {**stats, "view_anchor_active": True, "gated_rows": int(gate.sum()),
        "raw_component_to_current_cluster": mappings,
        "argmax_changes_vs_original_P": int((r.argmax(1) != trace["logp"].argmax(1)).sum()),
        "original_P_preserved_in_saved_trace": True}


def live_solver(trace, *args, **kwargs):
    global CURRENT_EPOCH
    assert not args and not kwargs
    CURRENT_EPOCH += 1
    return solve_epoch(trace, CURRENT_EPOCH)


def setup():
    global RAW
    OUT.mkdir(parents=True, exist_ok=True)
    previous = e.read(screen.OUT / "protocol.json")
    selection = e.read(screen.OUT / "summary.json")
    assert selection["selected_for_EM"] == "votes4_mix1"
    sources = [Path(__file__), Path(screen.__file__), Path(d.__file__)]
    inputs = [screen.OUT / "summary.json", screen.OUT / "FINAL_AUDIT.json"]
    inputs += [BASELINE / "dynamic" / f"seed{s}" / name for s in d.SEEDS
               for name in ["final100.pt", "final200.pt", "trained200.json"]]
    protocol = {"seeds": d.SEEDS, "budget_M": 200, "view_config": CONFIG,
        "E_policy": "first100 exact original dynamic graph; E101:200 raw feature GMM consensus>=4 and disagreeing current P replaces ONLY affected anchor rows by smoothed vote count distribution, then same graph E solve",
        "alignment": "recompute raw component-to-current fused P Hungarian soft alignment each E, no labels; raw feature GMM probabilities fixed",
        "labels_in_training": False, "development": "same-data label-assisted configuration selection and historical high seeds, not heldout",
        "training_loop": "reuse frozen dynamic.run; same current graph and originalP negative rules; same actual M RNG, init, optimizer/LR and M loss; R fixed detached during M",
        "saved_traces": "original P and E result saved; replay calls solve_epoch with snapshot epoch and same raw probabilities",
        "control": "original dynamic100/200; require model+prior100 bitwise same; 200 model primary, analytic and freshR separate",
        "stopping": "common200; if model or finalR improves consider paired common300 extension, no per-seed best epochs",
        "sources": {**previous["sources"], **{str(p): e.base.fingerprint(p) for p in sources}},
        "inputs": {**previous["inputs"], **{str(p): e.base.fingerprint(p) for p in inputs}},
        "initials": previous["initials"], "data_sha256": previous["data_sha256"]}
    path = OUT / "protocol.json"
    if path.exists(): assert e.read(path) == protocol
    else:
        e.save(path, protocol); (OUT / "sources").mkdir(exist_ok=True)
        for p in sources: shutil.copy2(p, OUT / "sources" / p.name)
    for path, sha in {**protocol["sources"], **protocol["inputs"], **protocol["initials"]}.items():
        assert e.base.fingerprint(Path(path)) == sha, path
    assert e.base.fingerprint(e.ref.HCL_ROOT / "data/handwritten.mat") == protocol["data_sha256"]
    with np.load(screen.evidence.OUT / "raw_unaligned.npz") as file: RAW = file["probabilities"]


def train(device):
    global CURRENT_EPOCH
    d.OUT = OUT; d.full.solver.solve = live_solver
    try:
        for seed in d.SEEDS:
            checkpoint = d.folder(seed, "dynamic") / "latest_checkpoint.pt"
            CURRENT_EPOCH = 0
            if checkpoint.exists():
                cp = torch.load(checkpoint, map_location="cpu", weights_only=False)
                CURRENT_EPOCH = cp["epoch"]; del cp
            d.run(seed, "dynamic", device)
            current = torch.load(d.folder(seed, "dynamic") / "final100.pt", map_location="cpu", weights_only=False)
            old = torch.load(BASELINE / "dynamic" / f"seed{seed}" / "final100.pt", map_location="cpu", weights_only=False)
            for key in ["model", "prior"]:
                assert all(torch.equal(value, old[key][name]) for name, value in current[key].items())
            e.save(d.folder(seed, "dynamic") / "PREFIX100_AUDIT.json", {"passed": True, "model_prior_bitwise_baseline": True})
            del current, old
    finally: d.full.solver.solve = ORIGINAL_SOLVE
    print({"training_complete": True, "labels_loaded": False}, flush=True)


def report(device):
    views = e.features_only(device); fresh = {}; snapshots = []; all_history = []
    for seed in d.SEEDS:
        dest = OUT / "dynamic" / f"seed{seed}"
        assert e.read(dest / "PREFIX100_AUDIT.json")["passed"]
        trained = e.read(dest / "trained200.json")
        old = e.read(BASELINE / "dynamic" / f"seed{seed}" / "trained200.json")
        assert trained["records"] == old["records"]
        assert all(x["R_detached_unchanged_in_M"] and x["e"]["converged"] for x in trained["history"])
        all_history.extend(trained["history"])
        for epoch in d.SNAPSHOTS:
            with np.load(dest / f"e_trace{epoch}.npz") as file: trace = dict(file)
            r, stats = solve_epoch(trace, epoch)
            assert np.array_equal(r, trace["r"]), (seed, epoch)
            actual = dict(np.load(dest / f"graph{epoch}.npz"))
            witness = d.witness_geometry(dest / f"representations{epoch}.npz")
            for key in ["src", "dst", "near", "support"]: assert np.array_equal(actual[key], witness[key])
            assert np.allclose(actual["weight"], witness["weight"], atol=1e-10, rtol=1e-10)
            snapshots.append({"seed": seed, "epoch": epoch, "E_replay_exact": True, "graph_reconstructed": True,
                "gated_rows": stats["gated_rows"], "residual": stats["residual"]})
        model, prior, _ = e.ref.create_models(seed, views, device)
        cp = torch.load(dest / "final200.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"])
        sha = e.model_sha(model, prior)
        graph = e.geometry(model, views)
        logp, agreement, _, _, _ = d.full.ORIGINAL_POSTERIOR(model, prior, views)
        positive = e.positive_pairs(graph, d.GEOMETRY, device)
        negative = e.negative_pairs(logp, agreement, torch.as_tensor(graph["near"], device=device),
                                    e.negative_priority(len(logp), seed, device), .9)
        trace = d.trace_input(logp, agreement, positive, negative)
        r, stats = solve_epoch(trace, 201); assert stats["converged"]
        plain, ps = ORIGINAL_SOLVE(trace); assert ps["converged"]
        np.savez_compressed(dest / "fresh_E200.npz", r=r, plain_r=plain, **trace)
        e.save(dest / "fresh_E200.json", {"stats": stats, "plain_stats": ps, "labels_loaded": False})
        fresh[seed] = {"view": r.argmax(1), "plain": plain.argmax(1)}
        assert e.model_sha(model, prior) == sha
        del model, prior, cp
    # Truth enters only after every fresh E prediction has been generated.
    _, truth = e.ref.read_data("uci6", torch.device("cpu"))
    old_rows = e.read(BASELINE / "summary.json")["rows"]; rows = []
    for seed in d.SEEDS:
        dest = OUT / "dynamic" / f"seed{seed}"
        model, prior, epsilon = e.ref.create_models(seed, views, device)
        trained = e.read(dest / "trained200.json")
        for epoch in [100, 200]:
            cp = torch.load(dest / f"final{epoch}.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"])
            metric = e.base.evaluate(model, prior, views, truth, epsilon)
            fixed = d.full.ORIGINAL_FIXED(model, prior, views, "em_only", seed, device)
            assert fixed == trained["history"][epoch-1]["fixed_objective"]
            old = next(x["final"] for x in old_rows if x["seed"] == seed and x["arm"] == "dynamic" and x["epoch"] == epoch)
            row = {"seed": seed, "epoch": epoch, "final": metric, "baseline": old, "fixed_objective": fixed}
            if epoch == 200:
                row.update({"fresh_R": e.base.evaluate_labels(fresh[seed]["view"], truth),
                            "plain_R": e.base.evaluate_labels(fresh[seed]["plain"], truth)})
            rows.append(row); e.save(dest / f"epoch{epoch}.json", row)
        del model, prior, cp
    means = {}
    for epoch in [100, 200]:
        group = [x for x in rows if x["epoch"] == epoch]
        means[str(epoch)] = {f"{arm}_{kind}": float(np.mean([x[arm][kind]["acc"] for x in group]))
            for arm in ["final", "baseline"] for kind in ["posterior_sampled_z", "posterior_analytic"]}
    summary = {"rows": rows, "means": means,
        **{key: float(np.mean([x[key]["acc"] for x in rows if x["epoch"] == 200])) for key in ["fresh_R", "plain_R"]},
        "labels_in_training": False, "same_data_development": True}
    e.save(OUT / "summary.json", summary)
    e.save(OUT / "FINAL_AUDIT.json", {"passed": True, "snapshots": snapshots, "first100_bitwise_baseline_all3": True,
        "E_steps": len(all_history), "unconverged": sum(not x["e"]["converged"] for x in all_history),
        "max_E_residual": max(x["e"]["residual"] for x in all_history),
        "all_M_rng_paired": True, "R_detached_fixed": True, "source_and_data_hashes_verified": True})
    lines = ["# 原始多视图共识：完整E/M", "", "前三个高分种子，前100轮完全复现原动态图；后100轮在E中引入固定原始视图GMM共识，仅修改与融合P冲突且至少4/6视图同意的锚定行。之后同样优化R、固定R更新M。模型与R分开报告。", "",
             "| 共同轮数 | 原动态图模型ACC% | 新模型ACC% | 原解析P% | 新解析P% |", "|---|---:|---:|---:|---:|"]
    for epoch, m in means.items():
        lines.append(f"| {epoch} | {100*m['baseline_posterior_sampled_z']:.3f} | {100*m['final_posterior_sampled_z']:.3f} | {100*m['baseline_posterior_analytic']:.3f} | {100*m['final_posterior_analytic']:.3f} |")
    lines += ["", f"最终M200后重新E：共识+图R平均{100*summary['fresh_R']:.3f}%，仅图R平均{100*summary['plain_R']:.3f}%。原动态图共识接入前R为97.400%。", "",
              "| 种子 | 原模型200 ACC% | 新模型200 ACC% | 新最终R ACC% |", "|---|---:|---:|---:|"]
    for x in rows:
        if x["epoch"] == 200:
            lines.append(f"| {x['seed']} | {100*x['baseline']['posterior_sampled_z']['acc']:.2f} | {100*x['final']['posterior_sampled_z']['acc']:.2f} | {100*x['fresh_R']['acc']:.2f} |")
    lines += ["", "训练、视图对齐、样本筛选均不使用真实类别；配置选择与历史种子选择使用同数据开发评价。结果尚非独立测试。训练预算相同，E数值精度与M实际随机序列已核对；不保证M完全收敛。"]
    (OUT / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print({"means": means, "fresh_R": summary["fresh_R"], "plain_R": summary["plain_R"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("phase", choices=["train", "report"])
    args = parser.parse_args(); torch.set_num_threads(2); setup(); d.full.match.configure()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase == "train": train(device)
    else: report(device)


if __name__ == "__main__": main()

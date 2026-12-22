"""Full paired E/M comparison of SKL, quadratic, and staged SKL->quadratic.

Training and target inference read X only; evaluation is a separate phase.
"""
from pathlib import Path
import argparse
import shutil
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_r_m_alignment_em as match
from experiments import run_r_graph_divergence_probe as probe
from experiments import r_symmetric_kl_fast_solver as solver

e = match.e
OUT = ROOT / "results/r_skl_curriculum_em"
BASELINE = ROOT / "results/r_m_alignment_curriculum/delay0.5"
SEEDS = [6, 5, 7]
ARMS = ["skl_all", "skl_then_quadratic"]
ORIGINAL_POSTERIOR = e.posterior
ORIGINAL_FIXED = e.base.fixed_objective
ACTIVE = None
EPOCH = 0
TRAINING = False
LAST_TARGET = None
LAST_LOGP = None
CURRENT_SEED = None


def use_skl(arm, epoch):
    return arm in ["warm_skl", "skl_all"] or (arm == "skl_then_quadratic" and epoch <= 100)


def timed_posterior(model, prior, views, need_consensus=True):
    global EPOCH
    EPOCH += 1
    match.ETA = .5 if EPOCH > 100 else 0.
    return ORIGINAL_POSTERIOR(model, prior, views, need_consensus)


def solve_trace(trace, arm, epoch):
    if use_skl(arm, epoch):
        return solver.solve(trace)
    r, stats, _ = match.parent.controls.solve(trace, match.parent.controls.VARIANTS["anchor0.1"])
    return r, {**stats, "accepted": True}


def live_solver(logp, positive, negative, steps=None, strength=1.):
    global LAST_TARGET, LAST_LOGP
    trace = {"logp": logp.cpu().numpy(), "agreement": np.zeros(len(logp), dtype=np.int64)}
    for name, pair in [("pos", positive), ("neg", negative)]:
        trace.update({f"{name}_{key}": x.cpu().numpy()
                      for key, x in zip(["src", "dst", "weight"], pair)})
    r, stats = solve_trace(trace, ACTIVE, EPOCH)
    assert stats["converged"], (CURRENT_SEED, ACTIVE, EPOCH, stats)
    stats["graph_loss"] = "skl0.3" if use_skl(ACTIVE, EPOCH) else "quadratic1"
    stats["M_alignment_weight"] = match.ETA
    LAST_TARGET = torch.as_tensor(r, device=logp.device, dtype=logp.dtype).detach()
    LAST_LOGP = logp.detach().clone()
    return LAST_TARGET, stats


def fixed_with_absorption(model, prior, views, arm, seed, device):
    values = ORIGINAL_FIXED(model, prior, views, arm, seed, device)
    if TRAINING:
        with torch.no_grad():
            after, _, _, _, _ = ORIGINAL_POSTERIOR(model, prior, views, need_consensus=False)
            logr = LAST_TARGET.clamp_min(1e-300).log()
            before_kl = float((LAST_TARGET*(logr-LAST_LOGP)).sum(1).mean())
            after_kl = float((LAST_TARGET*(logr-after)).sum(1).mean())
            before_agree = float((LAST_TARGET.argmax(1) == LAST_LOGP.argmax(1)).double().mean())
            after_agree = float((LAST_TARGET.argmax(1) == after.argmax(1)).double().mean())
        e.save(e.folder(seed, ACTIVE)/f"absorption{EPOCH}.json", {
            "epoch": EPOCH, "target_KL_before_M": before_kl, "target_KL_after_M": after_kl,
            "target_argmax_agreement_before": before_agree, "target_argmax_agreement_after": after_agree,
            "target_sha256": e.base.tensor_sha(LAST_TARGET), "labels_loaded": False})
    return values


def configure():
    match.configure()
    e.OUT = OUT
    e.PROFILES = {key: match.parent.GEOMETRY for key in ["medium", "quadratic_replay", "warm_skl"]+ARMS}
    e.posterior = timed_posterior
    e.solve_r = live_solver
    e.base.fixed_objective = fixed_with_absorption


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = e.read(ROOT/"results/r_m_alignment_curriculum/protocol.json")
    files = [Path(__file__), Path(solver.__file__), Path(probe.__file__)]
    inputs = [BASELINE/f"seed{s}"/f"final{epoch}.pt" for s in SEEDS for epoch in [100, 200]]
    inputs += [BASELINE/f"seed{s}"/f"epoch{epoch}.json" for s in SEEDS for epoch in [100, 200]]
    geometry = [match.parent.OUT/"geometry"/f"seed{s}.npz" for s in SEEDS]
    protocol = {"seeds": SEEDS, "arms": ["quadratic_control"]+ARMS,
        "E": {"anchor": .1, "negative": 1., "quadratic_weight": 1., "skl_weight": .3,
              "switch": "skl_then_quadratic uses SKL epochs1:100, quadratic101:200"},
        "M": "same original reconstruction+.1 VaDE(fixedR); eta0 epochs1:100, eta.5 epochs101:200 KL(fixedR||analytic_model_P)",
        "geometry": match.parent.GEOMETRY, "positive_edges": "same frozen pretrained graph",
        "negative_pairs": "same rule, refreshed from each current model; sets may differ across trajectories",
        "budget": 200, "snapshots": [100, 200], "early_stopping_by_ACC": False,
        "quadratic_control": "reuse archived same200 delay0.5 controls; seed6 full200 bitwise replay required",
        "shared_prefix": "two SKL branches share same100 model, optimizer and RNG; each evaluated trajectory has exactly200 M epochs",
        "solver": "SKL sparse exact row responses, Wright-omega + bracketed Newton normalization, tol1e-5 max2000; frozen LBFGS/row solver recovery; quadratic unchanged",
        "solver_start": "each E starts from current P with1e-6 smoothing only for initialization, no previous-R warmstart; original P energy never clipped",
        "absorption": "label-free target KL and argmax agreement before/after M at epochs1 and multiples10; does not alter optimizer/RNG",
        "labels_in_training": False,
        "selection": "SKL.3 and switch100 chosen from label-based same-dataset fixed-model diagnostics; historical high-seed subset; no heldout claim",
        "sources": {**previous["sources"], **{str(p): e.base.fingerprint(p) for p in files}},
        "initials": previous["initials"], "data_sha256": previous["data_sha256"],
        "inputs": {str(p): e.base.fingerprint(p) for p in inputs+geometry}}
    path = OUT/"protocol.json"
    if path.exists():
        assert e.read(path) == protocol, "Frozen SKL training sources changed"
    else:
        e.save(path, protocol)
        (OUT/"sources").mkdir(exist_ok=True)
        for p in files:
            shutil.copy2(p, OUT/"sources"/p.name)
        (OUT/"geometry").mkdir(exist_ok=True)
        for p in geometry:
            shutil.copy2(p, OUT/"geometry"/p.name)


def run_one(seed, arm, device, target):
    global ACTIVE, EPOCH, TRAINING, CURRENT_SEED
    ACTIVE, CURRENT_SEED = arm, seed
    checkpoint = e.folder(seed, arm)/"latest_checkpoint.pt"
    EPOCH = torch.load(checkpoint, map_location="cpu", weights_only=False)["epoch"] if checkpoint.exists() else 0
    TRAINING = True
    e.run(seed, arm, device, target=target)
    TRAINING = False


def train(device):
    run_one(6, "quadratic_replay", device, 200)
    for epoch in [100, 200]:
        current = torch.load(e.folder(6, "quadratic_replay")/f"final{epoch}.pt", map_location="cpu", weights_only=False)
        old = torch.load(BASELINE/f"seed6/final{epoch}.pt", map_location="cpu", weights_only=False)
        for key in ["model", "prior"]:
            assert all(torch.equal(v, old[key][name]) for name, v in current[key].items())
        del current, old
    e.save(OUT/"REPLAY.json", {"passed": True, "seed6_model_prior_bitwise_100_200": True})
    for seed in SEEDS:
        run_one(seed, "warm_skl", device, 100)
        source = e.folder(seed, "warm_skl")
        for arm in ARMS:
            dest = e.folder(seed, arm)
            dest.mkdir(parents=True, exist_ok=True)
            if not (dest/"latest_checkpoint.pt").exists():
                for name in ["latest_checkpoint.pt", "final100.pt", "trained100.json", "e_trace1.npz", "e_trace50.npz", "e_trace100.npz"]:
                    assert not (dest/name).exists()
                    shutil.copy2(source/name, dest/name)
                for src in source.glob("absorption*.json"):
                    shutil.copy2(src, dest/src.name)
            run_one(seed, arm, device, 200)
    print({"full_training_complete": True, "labels_loaded": False}, flush=True)


def report(device):
    global TRAINING
    TRAINING = False
    protocol = e.read(OUT/"protocol.json")
    for path, sha in {**protocol["sources"], **protocol["initials"], **protocol["inputs"]}.items():
        assert e.base.fingerprint(Path(path)) == sha
    assert e.base.fingerprint(e.ref.HCL_ROOT/"data/handwritten.mat") == protocol["data_sha256"]
    assert e.read(OUT/"REPLAY.json")["passed"]
    views = e.features_only(device)
    fresh, snapshot_info = {}, {}
    # Produce every new E target before opening evaluation labels.
    for seed in SEEDS:
        graph = dict(np.load(OUT/"geometry"/f"seed{seed}.npz"))
        pos = e.positive_pairs(graph, match.parent.GEOMETRY, device)
        priority = e.negative_priority(len(views[0]), seed, device)
        near = torch.as_tensor(graph["near"], device=device)
        for arm in ["quadratic_control"]+ARMS:
            folder = BASELINE/f"seed{seed}" if arm == "quadratic_control" else e.folder(seed, arm)
            for epoch in [100, 200]:
                model, prior, epsilon = e.ref.create_models(seed, views, device)
                cp = torch.load(folder/f"final{epoch}.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(cp["model"])
                prior.load_state_dict(cp["prior"])
                sha = e.model_sha(model, prior)
                match.ETA = .5 if epoch > 100 else 0.
                fixed = ORIGINAL_FIXED(model, prior, views, "em_only", seed, device)
                snapshot_info[(seed, arm, epoch)] = {"fixed_objective": fixed, "model_sha256": sha}
                if epoch == 200:
                    logp, agreement, _, _, _ = ORIGINAL_POSTERIOR(model, prior, views)
                    neg = e.negative_pairs(logp, agreement, near, priority, .9)
                    trace = {"logp": logp.cpu().numpy(), "agreement": agreement.cpu().numpy(),
                        **{f"{name}_{key}": x.cpu().numpy() for name, pair in [("pos", pos), ("neg", neg)]
                           for key, x in zip(["src", "dst", "weight"], pair)}}
                    r, stats = solve_trace(trace, arm, 200)
                    common, common_stats = solve_trace(trace, "quadratic_control", 200)
                    dest = OUT/"fresh_readouts"/f"{arm}_seed{seed}.npz"
                    dest.parent.mkdir(exist_ok=True)
                    np.savez_compressed(dest, r=r, common_quadratic=common, **trace)
                    fresh[(seed, arm)] = {"raw": logp.argmax(1).cpu().numpy(), "r": r.argmax(1),
                        "common": common.argmax(1), "stats": stats, "common_stats": common_stats,
                        "sha256": e.base.fingerprint(dest)}
                assert e.model_sha(model, prior) == sha
                del model, prior, cp
    _, truth = e.ref.read_data("uci6", torch.device("cpu"))
    rows, diagnostics, absorption = [], [], []
    for seed in SEEDS:
        reference = e.read(e.base.folder(seed, "em_only")/"batch_records.json")
        for arm in ["quadratic_control"]+ARMS:
            folder = BASELINE/f"seed{seed}" if arm == "quadratic_control" else e.folder(seed, arm)
            trained = e.read(folder/"trained200.json")
            assert trained["records"] == reference
            assert all(x["R_detached_unchanged_in_M"] and x["e"]["accepted"] for x in trained["history"])
            diagnostics.extend(x["e"] for x in trained["history"])
            if arm != "quadratic_control":
                assert all(x["e"]["graph_loss"] == ("skl0.3" if use_skl(arm, x["epoch"]) else "quadratic1") for x in trained["history"])
                for src in sorted(folder.glob("absorption*.json")):
                    absorption.append({"seed": seed, "arm": arm, **e.read(src)})
            for epoch in [100, 200]:
                match.ETA = .5 if epoch > 100 else 0.
                model, prior, epsilon = e.ref.create_models(seed, views, device)
                cp = torch.load(folder/f"final{epoch}.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(cp["model"])
                prior.load_state_dict(cp["prior"])
                metrics = e.base.evaluate(model, prior, views, truth, epsilon)
                assert snapshot_info[(seed, arm, epoch)]["fixed_objective"] == trained["history"][epoch-1]["fixed_objective"]
                with np.load(folder/f"e_trace{epoch}.npz") as source:
                    trace = dict(source)
                assert np.array_equal(trace["r"], cp["last_train_r"].numpy())
                replay, stats = solve_trace(trace, arm, epoch)
                assert np.array_equal(replay, trace["r"]), (seed, arm, epoch, "E replay mismatch")
                row = {"seed": seed, "arm": arm, "epoch": epoch, "final": metrics,
                       **snapshot_info[(seed, arm, epoch)], "E_replay_exact": True}
                if epoch == 200:
                    value = fresh[(seed, arm)]
                    row["fresh_E"] = {"raw": e.base.evaluate_labels(value["raw"], truth),
                        "refined": e.base.evaluate_labels(value["r"], truth),
                        "common_quadratic": e.base.evaluate_labels(value["common"], truth),
                        "stats": value["stats"], "readout_sha256": value["sha256"]}
                rows.append(row)
                e.save(OUT/"metrics"/f"{arm}_seed{seed}_epoch{epoch}.json", row)
                del model, prior, cp
            print({"audited_seed": seed, "arm": arm}, flush=True)
    means = {}
    lines = ["# 对称KL与分阶段图损失：完整E/M200轮", "",
        "三种子6/5/7；相同初始化、实际M排列和噪声、图规则、200轮预算。所有方法M均前100轮eta0、后100轮eta0.5。正例图固定；负例随各自模型刷新。训练不读取标签，开发选参和历史种子选择使用了同数据标签。", "",
        "二次项控制复用原delay0.5模型，种子6已完整200轮逐位复现。两个SKL分支共享前100轮模型、优化器和随机状态；每条方法路径仍是200轮。", "",
        "| 方法 | 100轮模型ACC% | 200轮模型ACC% | 200轮解析ACC% | 最终本方法E的R ACC% | 统一二次E的R ACC% |",
        "|---|---:|---:|---:|---:|---:|"]
    for arm in ["quadratic_control"]+ARMS:
        group100 = [x for x in rows if x["arm"] == arm and x["epoch"] == 100]
        group200 = [x for x in rows if x["arm"] == arm and x["epoch"] == 200]
        value = {"sampled100": float(np.mean([x["final"]["posterior_sampled_z"]["acc"] for x in group100])),
            "sampled200": float(np.mean([x["final"]["posterior_sampled_z"]["acc"] for x in group200])),
            "analytic200": float(np.mean([x["final"]["posterior_analytic"]["acc"] for x in group200])),
            "fresh_R200": float(np.mean([x["fresh_E"]["refined"]["acc"] for x in group200])),
            "common_R200": float(np.mean([x["fresh_E"]["common_quadratic"]["acc"] for x in group200])),
            "per_seed200": [x["final"]["posterior_sampled_z"]["acc"] for x in group200]}
        means[arm] = value
        lines.append(f"| {arm} | {100*value['sampled100']:.3f} | {100*value['sampled200']:.3f} | {100*value['analytic200']:.3f} | {100*value['fresh_R200']:.3f} | {100*value['common_R200']:.3f} |")
    lines += ["", "| 种子 | 当前二次项模型ACC% | 全程SKL模型ACC% | SKL→二次项模型ACC% |", "|---:|---:|---:|---:|"]
    for i, seed in enumerate(SEEDS):
        values = [100*means[a]["per_seed200"][i] for a in ["quadratic_control"]+ARMS]
        lines.append(f"| {seed} | {values[0]:.2f} | {values[1]:.2f} | {values[2]:.2f} |")
    lines += ["", "主指标为固定epsilon的模型采样GMM读出；R为次要输出。E达到1e-5驻点判据不等于M完全收敛。统一200轮且不按各种子最好ACC截断，没有独立测试集结论。M吸收诊断单独保存在absorption.json。"]
    e.save(OUT/"summary.json", {"rows": rows, "means": means})
    e.save(OUT/"absorption.json", {"rows": absorption})
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    e.save(OUT/"FINAL_AUDIT.json", {"passed": len(rows) == 18, "models_recomputed": len(rows),
        "E_epochs_including_shared_prefix_per_branch": len(diagnostics),
        "unconverged_E": sum(not x["converged"] for x in diagnostics),
        "max_E_residual": max(x["residual"] for x in diagnostics),
        "E_snapshot_replays_exact": True, "paired_actual_M_RNG": True,
        "all_training_R_detached_fixed": True, "labels_in_training": False})
    print({"means": means}, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["train", "report"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    configure()
    setup()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase == "train":
        train(device)
    else:
        report(device)


if __name__ == "__main__":
    main()

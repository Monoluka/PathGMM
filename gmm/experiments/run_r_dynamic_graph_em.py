"""Rebuild the full SKL positive/negative-exclusion graph after every M pass.

Only this graph policy differs from the archived fixed-graph SKL control.
Training and inference load X only; Y is restricted to report().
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
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_r_skl_curriculum_em as full

e = full.e
OUT = ROOT/"results/r_dynamic_graph_em"
FIXED = full.OUT/"skl_all"
GEOMETRY = full.match.parent.GEOMETRY
SEEDS = [6, 5, 7]
SNAPSHOTS = [1, 25, 50, 100, 150, 200]


def folder(seed, arm): return OUT/arm/f"seed{seed}"


def graph_keys(pair, n): return pair[0]*n+pair[1]


def graph_summary(graph, positive, previous, n):
    a, b, w = positive
    keys = graph_keys(positive, n)
    degree = np.bincount(np.r_[a, b], minlength=n)
    old = keys if previous is None else previous
    common = np.intersect1d(keys, old, assume_unique=True)
    union = len(keys)+len(old)-len(common)
    return {"positive_edges": len(a), "covered_samples": int((degree > 0).sum()),
        "isolated_samples": int((degree == 0).sum()), "sigma": float(graph["sigma"]),
        "new_edges": int(len(keys)-len(common)), "removed_edges": int(len(old)-len(common)),
        "jaccard_with_previous": float(len(common)/union) if union else 1.}


def positive_arrays(graph):
    keep = (graph["weight"] >= GEOMETRY["kernel"]) & (graph["support"] >= GEOMETRY["support"])
    return tuple(graph[key][keep] for key in ["src", "dst", "weight"])


def trace_input(logp, agreement, positive, negative):
    return {"logp": logp.cpu().numpy(), "agreement": agreement.cpu().numpy(),
        **{f"{name}_{key}": x.cpu().numpy() for name, pair in [("pos", positive), ("neg", negative)]
           for key, x in zip(["src", "dst", "weight"], pair)}}


@torch.no_grad()
def witness(model, views, path):
    means, _, _, mu, _ = model.encode(views)
    np.savez_compressed(path, fused_mu=mu.cpu().numpy(),
        **{f"view_mu{i}": x.cpu().numpy() for i, x in enumerate(means)})


def witness_geometry(path):
    """Independent reconstruction from saved current-model means, no labels."""
    with np.load(path) as data:
        fused = data["fused_mu"]
        views = [data[f"view_mu{i}"] for i in range(6)]
    n = len(fused)
    def knn(values):
        x = F.normalize(torch.as_tensor(values).double(), dim=1).numpy()
        ds, ids = NearestNeighbors(n_neighbors=11).fit(x).kneighbors(x)
        chosen = np.stack([row[row != i][:10] for i, row in enumerate(ids)])
        distance = np.stack([d[row != i][:10] for i, (d, row) in enumerate(zip(ds, ids))])
        adjacency = np.zeros((n, n), bool)
        adjacency[np.arange(n)[:, None], chosen] = True
        return x, distance, adjacency
    x, distance, adjacency = knn(fused)
    support = np.zeros((n, n), np.uint8)
    for mean in views:
        _, _, individual = knn(mean)
        support += individual | individual.T
    a, b = np.where(np.triu(adjacency & adjacency.T, 1))
    sigma = float(np.median(distance[:, -1][distance[:, -1] > 1e-12]))
    weights = np.exp(-np.square(x[a]-x[b]).sum(1)/(2*sigma**2))
    return {"src": a, "dst": b, "weight": weights, "support": support[a, b],
            "near": adjacency | adjacency.T, "sigma": sigma}


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = e.read(full.OUT/"protocol.json")
    inputs = [FIXED/f"seed{s}"/f"final{stage}.pt" for s in SEEDS for stage in [100, 200]]
    inputs += [FIXED/f"seed{s}/trained200.json" for s in SEEDS]
    inputs += [full.OUT/"geometry"/f"seed{s}.npz" for s in SEEDS]
    files = [Path(__file__), Path(full.__file__), Path(full.solver.__file__)]
    protocol = {"seeds": SEEDS, "arms": ["fixed_control", "dynamic"], "M_epochs": 200,
        "policy": "E_t rebuilds entire graph from theta after M_(t-1), initial E1 uses original pretrained theta; graph fixed during E_t and M_t; no cached old-edge union, teacher, temporal filter or new threshold",
        "geometry": GEOMETRY, "rules": "same normalized fused mutualk10; current per-viewk10 support>=1; Gaussian kernel>=.5 with current median10th-neighbor bandwidth",
        "negative": "same confidence>=.9 and LOO>=5/6 rule and fixed seed ranking; exclude CURRENT graph near mask, refreshed each E",
        "E": "anchor.1 + SKL.3 positives + negative overlap1; unchanged exact row solver tol1e-5",
        "M": "same reconstruction+.1VaDE(fixedR); eta0 first100, eta.5 KL(fixedR||modelP) last100; same optimizer/LR/order/epsilon",
        "training_labels": False, "evaluation": "true-label edge quality and corrective coverage evaluated only after all training/inference",
        "fixed_control": "reuse archived fullSKL three-seed controls; replay seed6 full200 with new loop and require model/prior bitwise100/200",
        "snapshots": SNAPSHOTS, "primary": "common200 model sampled-z GMM ACC; R separate",
        "selection": "current best same-data developed SKL settings, historical selected seeds; no heldout claim",
        "stopping": "fixed200 for initial comparison, no per-seed best-ACC stopping",
        "sources": {**previous["sources"], **{str(p): e.base.fingerprint(p) for p in files}},
        "inputs": {str(p): e.base.fingerprint(p) for p in inputs},
        "initials": previous["initials"], "data_sha256": previous["data_sha256"]}
    path = OUT/"protocol.json"
    if path.exists(): assert e.read(path) == protocol, "Frozen dynamic graph protocol changed"
    else:
        e.save(path, protocol); (OUT/"sources").mkdir(exist_ok=True)
        for p in files: shutil.copy2(p, OUT/"sources"/p.name)


def run(seed, arm, device):
    dest = folder(seed, arm); dest.mkdir(parents=True, exist_ok=True)
    if (dest/"trained200.json").exists(): return
    views = e.features_only(device)
    model, prior, epsilon = e.ref.create_models(seed, views, device)
    initial = dict(np.load(full.OUT/"geometry"/f"seed{seed}.npz"))
    priority = e.negative_priority(len(views[0]), seed, device)
    network = list(model.encoders.parameters())+list(model.decoders.parameters())+[model.view_logits]
    optimizer = torch.optim.Adam([{"params": network, "lr": 1e-4},
        {"params": list(prior.parameters()), "lr": .002}], eps=1e-4)
    baseline = e.read(FIXED/f"seed{seed}/trained200.json")["records"]
    start = 0; history = []; records = []; previous_keys = None
    checkpoint = dest/"latest_checkpoint.pt"
    if checkpoint.exists():
        cp = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"])
        optimizer.load_state_dict(cp["optimizer"])
        start, history, records = cp["epoch"], cp["history"], cp["records"]
        previous_keys = cp["last_positive_keys"]
        torch.set_rng_state(cp["cpu_rng"])
        if device.type == "cuda": torch.cuda.set_rng_state(cp["cuda_rng"], device)
        del cp
    started = time.perf_counter()
    for epoch in range(start+1, 201):
        for obj in [model, prior]: obj.zero_grad(set_to_none=True)
        full.match.ETA = .5 if epoch > 100 else 0.
        graph_started = time.perf_counter()
        graph = e.geometry(model, views) if arm == "dynamic" else initial
        graph_seconds = time.perf_counter()-graph_started
        if epoch == 1:
            for key in ["src", "dst", "support", "near"]: assert np.array_equal(graph[key], initial[key])
            assert np.allclose(graph["weight"], initial["weight"], atol=1e-12, rtol=1e-12)
        positive = e.positive_pairs(graph, GEOMETRY, device)
        near = torch.as_tensor(graph["near"], device=device)
        logp, agreement, _, _, _ = full.ORIGINAL_POSTERIOR(model, prior, views)
        negative = e.negative_pairs(logp, agreement, near, priority, .9)
        assert near[positive[0], positive[1]].all() and not near[negative[0], negative[1]].any()
        trace = trace_input(logp, agreement, positive, negative)
        r_np, stats = full.solver.solve(trace)
        assert stats["converged"], (seed, arm, epoch, stats)
        r = torch.as_tensor(r_np, device=device, dtype=logp.dtype).detach()
        assert all(p.grad is None for obj in [model, prior] for p in obj.parameters())
        r_sha = e.base.tensor_sha(r)
        graph_info = graph_summary(graph, positive_arrays(graph), previous_keys, len(r))
        graph_info.update({"source_completed_M_epoch": epoch-1, "rebuilt": arm == "dynamic", "seconds": graph_seconds})
        previous_keys = graph_keys(positive_arrays(graph), len(r))
        if epoch in SNAPSHOTS:
            sha = e.model_sha(model, prior)
            e.save_trace(dest/f"e_trace{epoch}.npz", logp, r, agreement, positive, negative)
            np.savez_compressed(dest/f"graph{epoch}.npz", **graph)
            if arm == "dynamic": witness(model, views, dest/f"representations{epoch}.npz")
            assert e.model_sha(model, prior) == sha
            e.save(dest/f"graph{epoch}.json", {"source_model_sha256": sha, **graph_info,
                "geometry_sha256": e.base.fingerprint(dest/f"graph{epoch}.npz"), "labels_loaded": False})
        model.train(); order = torch.randperm(len(r), device=device)
        noise_sha = hashlib.sha256(); losses = []
        for ids in order.split(200):
            optimizer.zero_grad(set_to_none=True)
            total, _, cl, rec, reg, ctx = e.base.loss_terms(model, prior, [v[ids] for v in views], r[ids], "em_only")
            assert float(cl) == 0 and torch.isfinite(total)
            noise_sha.update(ctx["noise"].detach().cpu().numpy().tobytes())
            total.backward()
            torch.nn.utils.clip_grad_norm_(network, 100.)
            torch.nn.utils.clip_grad_norm_(prior.parameters(), 100.)
            optimizer.step()
            losses.append([float(total.detach()), float(rec.detach()), float(reg.detach())])
        assert not r.requires_grad and r.grad is None and e.base.tensor_sha(r) == r_sha
        record = {"epoch": epoch, "order_sha256": e.base.tensor_sha(order), "all_training_epsilon_sha256": noise_sha.hexdigest()}
        assert record == baseline[epoch-1], (seed, arm, epoch, "unpaired actual RNG")
        records.append(record)
        if epoch <= 100 and epoch % 10 == 0:
            for group in optimizer.param_groups: group["lr"] *= .9
        row = {"epoch": epoch, "e": stats, "graph": graph_info, "r_sha256": r_sha,
            "R_detached_unchanged_in_M": True, "negative_pairs": len(negative[0]),
            "training_total": float(np.mean(losses, axis=0)[0]),
            "training_reconstruction": float(np.mean(losses, axis=0)[1]),
            "training_regularizer": float(np.mean(losses, axis=0)[2])}
        if epoch == 1 or epoch % 10 == 0:
            row["fixed_objective"] = full.ORIGINAL_FIXED(model, prior, views, "em_only", seed, device)
            with torch.no_grad():
                after, _, _, _, _ = full.ORIGINAL_POSTERIOR(model, prior, views, need_consensus=False)
                lr = r.clamp_min(1e-300).log()
                row["absorption"] = {"target_KL_before_M": float((r*(lr-logp)).sum(1).mean()),
                    "target_KL_after_M": float((r*(lr-after)).sum(1).mean())}
        history.append(row)
        e.save(dest/"progress.json", {"seed": seed, "arm": arm, "epoch": epoch, "target": 200, "latest": row})
        if epoch == 1 or epoch % 25 == 0:
            print({"seed": seed, "arm": arm, "epoch": epoch, "edges": graph_info["positive_edges"],
                "new_edges": graph_info["new_edges"], "E_changes": stats["argmax_changes"],
                "seconds": round(time.perf_counter()-started, 1)}, flush=True)
        if epoch % 100 == 0:
            state = {"model": model.state_dict(), "prior": prior.state_dict(), "eval_epsilon": epsilon.cpu(),
                "last_train_r": r.cpu(), "last_m_order": order.cpu()}
            torch.save(state, dest/f"final{epoch}.pt")
            torch.save({**state, "optimizer": optimizer.state_dict(), "epoch": epoch,
                "history": history, "records": records, "last_positive_keys": previous_keys,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}, checkpoint)
            e.save(dest/f"trained{epoch}.json", {"complete": True, "features_only_training": True,
                "epoch": epoch, "history": history, "records": records})
            if arm == "fixed_replay":
                old = torch.load(FIXED/f"seed{seed}/final{epoch}.pt", map_location="cpu", weights_only=False)
                for key in ["model", "prior"]:
                    assert all(torch.equal(v.cpu(), old[key][name]) for name, v in state[key].items())
                e.save(dest/f"REPLAY{epoch}.json", {"passed": True, "model_prior_bitwise_match": True})
                del old
    del model, prior, optimizer, views, network
    gc.collect()
    if device.type == "cuda": torch.cuda.empty_cache()


def train(device):
    run(6, "fixed_replay", device)
    for seed in SEEDS: run(seed, "dynamic", device)
    print({"complete_training": True, "labels_loaded": False}, flush=True)


def report(device):
    protocol = e.read(OUT/"protocol.json")
    for path, sha in {**protocol["sources"], **protocol["inputs"], **protocol["initials"]}.items():
        assert e.base.fingerprint(Path(path)) == sha
    assert e.base.fingerprint(e.ref.HCL_ROOT/"data/handwritten.mat") == protocol["data_sha256"]
    for epoch in [100, 200]: assert e.read(folder(6, "fixed_replay")/f"REPLAY{epoch}.json")["passed"]
    views = e.features_only(device); fresh = {}; witness_checks = []
    for seed in SEEDS:
        initial = dict(np.load(full.OUT/"geometry"/f"seed{seed}.npz"))
        priority = e.negative_priority(len(views[0]), seed, device)
        for arm in ["fixed", "dynamic"]:
            path = FIXED/f"seed{seed}" if arm == "fixed" else folder(seed, arm)
            model, prior, _ = e.ref.create_models(seed, views, device)
            cp = torch.load(path/"final200.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"])
            sha = e.model_sha(model, prior)
            current = e.geometry(model, views)
            logp, agreement, _, _, _ = full.ORIGINAL_POSTERIOR(model, prior, views)
            for kind, graph in [("fixed", initial), ("rebuilt", current)]:
                pos = e.positive_pairs(graph, GEOMETRY, device)
                neg = e.negative_pairs(logp, agreement, torch.as_tensor(graph["near"], device=device), priority, .9)
                trace = trace_input(logp, agreement, pos, neg)
                r, stats = full.solver.solve(trace)
                output = OUT/"fresh_readouts"/f"{arm}_{kind}_seed{seed}.npz"
                output.parent.mkdir(exist_ok=True)
                np.savez_compressed(output, r=r, **trace)
                fresh[(seed, arm, kind)] = {"pred": r.argmax(1), "stats": stats, "sha256": e.base.fingerprint(output)}
            assert e.model_sha(model, prior) == sha
            del model, prior, cp
        for epoch in SNAPSHOTS:
            dest = folder(seed, "dynamic")
            meta = e.read(dest/f"graph{epoch}.json")
            assert e.base.fingerprint(dest/f"graph{epoch}.npz") == meta["geometry_sha256"]
            with np.load(dest/f"graph{epoch}.npz") as file: actual = dict(file)
            reconstructed = witness_geometry(dest/f"representations{epoch}.npz")
            for key in ["src", "dst", "near", "support"]: assert np.array_equal(actual[key], reconstructed[key]), (seed, epoch, key)
            weight_error = float(abs(actual["weight"]-reconstructed["weight"]).max())
            assert weight_error < 1e-10
            witness_checks.append({"seed": seed, "epoch": epoch, "indices_support_near_exact": True, "max_weight_error": weight_error})
    # Evaluation labels are opened only after all new graphs/R have been inferred.
    _, truth = e.ref.read_data("uci6", torch.device("cpu")); rows = []; graph_rows = []; all_stats = []
    for seed in SEEDS:
        for arm in ["fixed", "dynamic"]:
            path = FIXED/f"seed{seed}" if arm == "fixed" else folder(seed, arm)
            trained = e.read(path/"trained200.json")
            assert trained["records"] == e.read(FIXED/f"seed{seed}/trained200.json")["records"]
            assert all(x["R_detached_unchanged_in_M"] for x in trained["history"])
            all_stats.extend(x["e"] for x in trained["history"])
            for epoch in [100, 200]:
                full.match.ETA = .5 if epoch > 100 else 0.
                model, prior, epsilon = e.ref.create_models(seed, views, device)
                cp = torch.load(path/f"final{epoch}.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"])
                metrics = e.base.evaluate(model, prior, views, truth, epsilon)
                fixed = full.ORIGINAL_FIXED(model, prior, views, "em_only", seed, device)
                assert fixed == trained["history"][epoch-1]["fixed_objective"]
                with np.load(path/f"e_trace{epoch}.npz") as source: trace = dict(source)
                assert np.array_equal(trace["r"], cp["last_train_r"].numpy())
                replay, stats = full.solver.solve(trace)
                assert np.array_equal(replay, trace["r"])
                result = {"seed": seed, "arm": arm, "epoch": epoch, "final": metrics,
                    "fixed_objective": fixed, "E_replay_exact": True}
                if epoch == 200:
                    result["fresh_E"] = {kind: {"metrics": e.base.evaluate_labels(fresh[(seed, arm, kind)]["pred"], truth),
                        "stats": fresh[(seed, arm, kind)]["stats"]} for kind in ["fixed", "rebuilt"]}
                rows.append(result); e.save(OUT/"metrics"/f"{arm}_seed{seed}_epoch{epoch}.json", result)
                del model, prior, cp
        for epoch in SNAPSHOTS:
            with np.load(folder(seed, "dynamic")/f"e_trace{epoch}.npz") as source: trace = dict(source)
            replay, stats = full.solver.solve(trace)
            assert np.array_equal(replay, trace["r"])
            positive = full.probe.controls.pair_arrays(trace, "pos")
            diag = full.probe.controls.diagnose(trace["logp"], trace["r"], positive, truth, False)
            a, b, w = positive; same = truth[a] == truth[b]; n = len(truth)
            degree = np.bincount(np.r_[a, b], minlength=n)
            baddegree = np.bincount(np.r_[a[~same], b[~same]], minlength=n)
            mass = np.bincount(np.r_[a, b], weights=np.r_[w, w], minlength=n)
            badmass = np.bincount(np.r_[a[~same], b[~same]], weights=np.r_[w[~same], w[~same]], minlength=n)
            graph_rows.append({"seed": seed, "epoch": epoch, **diag,
                "wrong_edges": int((~same).sum()), "weighted_edge_precision": float(np.average(same, weights=w)),
                "isolated_samples": int((degree == 0).sum()),
                "all_neighbors_wrong": int(((degree > 0) & (degree == baddegree)).sum()),
                "majority_wrong_weight": int(((mass > 0) & (badmass > .5*mass)).sum())})
        print({"audited_seed": seed}, flush=True)
    means = {}; lines = ["# 每轮重建整张邻居图：完整200轮E/M", "",
        "唯一策略变化是图随当前表示刷新：E_t使用M_(t-1)后的融合/各视图均值重建图，正例图与负例排除近邻集同步更新。近邻数、阈值、E/M损失、初始化、实际M排列/噪声和200轮预算相同。真实标签只用于本报告和开发评价。", "",
        "| 方法 | 100轮模型ACC% | 200轮模型ACC% | 200轮解析ACC% | 最终固定图R ACC% | 最终重建图R ACC% |", "|---|---:|---:|---:|---:|---:|"]
    for arm in ["fixed", "dynamic"]:
        group100 = [x for x in rows if x["arm"] == arm and x["epoch"] == 100]
        group200 = [x for x in rows if x["arm"] == arm and x["epoch"] == 200]
        item = {"sampled100": float(np.mean([x["final"]["posterior_sampled_z"]["acc"] for x in group100])),
            "sampled200": float(np.mean([x["final"]["posterior_sampled_z"]["acc"] for x in group200])),
            "analytic200": float(np.mean([x["final"]["posterior_analytic"]["acc"] for x in group200])),
            "per_seed200": [x["final"]["posterior_sampled_z"]["acc"] for x in group200],
            "R_fixed": float(np.mean([x["fresh_E"]["fixed"]["metrics"]["acc"] for x in group200])),
            "R_rebuilt": float(np.mean([x["fresh_E"]["rebuilt"]["metrics"]["acc"] for x in group200]))}
        means[arm] = item
        lines.append(f"| {arm} | {100*item['sampled100']:.3f} | {100*item['sampled200']:.3f} | {100*item['analytic200']:.3f} | {100*item['R_fixed']:.3f} | {100*item['R_rebuilt']:.3f} |")
    lines += ["", "| 种子 | 固定图模型ACC% | 每轮重建图模型ACC% |", "|---:|---:|---:|"]
    for i, seed in enumerate(SEEDS): lines.append(f"| {seed} | {100*means['fixed']['per_seed200'][i]:.2f} | {100*means['dynamic']['per_seed200'][i]:.2f} |")
    lines += ["", "## 动态训练图的事后质量", "",
        "该表图来自各次E之前的模型，E200图对应完成199次M，不与M200后新图混用。覆盖按当时原始解析P的错误统计，三种子错误次数可重复涉及同一数据样本。", "",
        "| E轮次 | 平均正边数 | 同类边比例% | 加权同类比例% | 错分同类供体覆盖% | 全异类邻居节点均数 | 净纠正合计 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for epoch in SNAPSHOTS:
        group = [x for x in graph_rows if x["epoch"] == epoch]
        coverage = sum(x["bridge_covered_errors"] for x in group)/sum(x["raw_errors"] for x in group)
        lines.append(f"| {epoch} | {np.mean([x['selected_edges'] for x in group]):.0f} | {100*np.mean([x['edge_precision'] for x in group]):.3f} | {100*np.mean([x['weighted_edge_precision'] for x in group]):.3f} | {100*coverage:.2f} | {np.mean([x['all_neighbors_wrong'] for x in group]):.1f} | {sum(x['net_corrected'] for x in group)} |")
    lines += ["", "R为固定模型后的附加推断输出，不替代模型主指标。E/图过程不反传模型参数，M内R固定停止梯度。18个动态表示快照独立重建图并核对索引/支持/权重；固定图seed6新流程100/200轮逐位复现原模型。M未声明完全收敛；单次200轮比较不代表所有动态图策略结论，种子和既有参数属于同数据开发选择。"]
    e.save(OUT/"summary.json", {"rows": rows, "means": means, "graph_rows": graph_rows})
    e.save(OUT/"GRAPH_WITNESS_AUDIT.json", {"rows": witness_checks})
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    e.save(OUT/"FINAL_AUDIT.json", {"passed": len(rows) == 12, "models_recomputed": len(rows),
        "E_steps_in_panel": len(all_stats), "unconverged_E": sum(not x["converged"] for x in all_stats),
        "max_E_residual": max(x["residual"] for x in all_stats), "R_fixed_and_detached_in_M": True,
        "paired_actual_M_RNG": True, "graph_witnesses": len(witness_checks),
        "positive_negative_near_conflicts": 0, "training_labels": False})
    print({"means": means}, flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("phase", choices=["train", "report"])
    args = parser.parse_args(); torch.set_num_threads(2); setup(); full.match.configure()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase == "train": train(device)
    else: report(device)


if __name__ == "__main__": main()

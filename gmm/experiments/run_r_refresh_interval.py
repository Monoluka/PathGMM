"""Paired 200:300 M continuation with E targets held for 1/5/10 M passes.

No old source changes. E anchors, graph and negatives are rebuilt together
only on scheduled refreshes. Truth is restricted to report after generation.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_r_stronger_matching_em as old

screen, r, d, e = old.screen, old.r, old.d, old.e
OUT = ROOT / "results/r_refresh_interval"
WEIGHTS = [.5, 1.]
INTERVALS = [1, 5, 10]
EPOCHS = [250, 300]


def arm(weight, interval): return f"eta{weight:g}_every{interval}"
def folder(seed, weight, interval): return OUT / arm(weight, interval) / f"seed{seed}"
def baseline(seed, weight):
    return old.CONTROL / f"seed{seed}" if weight == .5 else old.OUT / "eta1" / f"seed{seed}"
def checkpoint(seed, weight, interval, epoch):
    root = baseline(seed, weight) if interval == 1 else folder(seed, weight, interval)
    return root / f"final{epoch}.pt"


def setup():
    r.setup(); OUT.mkdir(parents=True, exist_ok=True)
    previous = e.read(old.OUT / "protocol.json")
    sources = [Path(__file__), Path(old.__file__)]
    inputs = [old.OUT / "FINAL_AUDIT.json", old.CONTROL / "FINAL_AUDIT.json"]
    inputs += [baseline(seed, w) / name for seed in d.SEEDS for w in WEIGHTS
               for name in ["final250.pt", "final300.pt", "epoch250.json", "epoch300.json", "trained300.json"]]
    protocol = {
        "seeds": d.SEEDS, "matching_weights": WEIGHTS, "refresh_intervals_M": INTERVALS,
        "start_M": 200, "end_M": 300, "common_readouts": EPOCHS,
        "start": "original consensus200 model/prior/optimizer/CPU+CUDA RNG/end100 LR; not a fixed-target student",
        "schedule": "refresh before M201 and then before M(201+k*interval); hold exact detached R for interval M passes; rebuild P/alignment/graph/negative pairs together only at refresh",
        "E": "unmodified raw4mix1 anchor/current graph/originalP negatives/row solver tolerance1e-5; no warmstart change",
        "M": "same rec+.1VaDE(R)+eta KL(R||analyticP); all learning rates, actual order and epsilon paired with original records201:300",
        "control": "reuse every1 archived 3 seeds for each weight; new every1 seed6 replay at BOTH weights must reproduce model/prior bitwise at250/300",
        "budget": "100 added M for each new run, not equal number of E solves; final fresh E after M250/300 evaluated for all arms, held training R also reported separately",
        "readouts": "historical fixed-epsilon sampled model primary; analytic P and final freshR separate; supplementary paired32 draws; no seed-specific epoch stitching",
        "diagnosis": "original E18 repairs retained, targetKL, refresh argmax/soft changes; true labels report only",
        "decision": "compare freshR and model at common250/300 against same-weight every1 and original200; do not replace default on a tiny single-epsilon-only gain",
        "labels_in_training": False, "scope": "same-data development and historical high seeds, no independent end-to-end test; budget not proof of M global convergence",
        "sources": {**previous["sources"], **{str(p): e.base.fingerprint(p) for p in sources}},
        "inputs": {**previous["inputs"], **{str(p): e.base.fingerprint(p) for p in inputs}},
        "data_sha256": previous["data_sha256"]}
    path = OUT / "protocol.json"
    if path.exists(): assert e.read(path) == protocol, "Refresh study frozen"
    else:
        e.save(path, protocol); (OUT / "sources").mkdir(exist_ok=True)
        for p in sources: shutil.copy2(p, OUT / "sources" / p.name)
    for path, sha in {**protocol["sources"], **protocol["inputs"]}.items():
        assert e.base.fingerprint(Path(path)) == sha, path
    assert e.base.fingerprint(e.ref.HCL_ROOT / "data/handwritten.mat") == protocol["data_sha256"]
    return protocol


@torch.no_grad()
def infer(model, prior, views, priority, epoch):
    graph = e.geometry(model, views)
    positive = e.positive_pairs(graph, d.GEOMETRY, views[0].device)
    logp, agreement, _, _, _ = d.full.ORIGINAL_POSTERIOR(model, prior, views)
    negative = e.negative_pairs(logp, agreement, torch.as_tensor(graph["near"], device=logp.device), priority, .9)
    assert not graph["near"][negative[0].cpu().numpy(), negative[1].cpu().numpy()].any()
    trace = d.trace_input(logp, agreement, positive, negative)
    probability, stats = r.solve_epoch(trace, epoch)
    assert stats["converged"]
    return torch.as_tensor(probability, device=logp.device, dtype=logp.dtype).detach(), trace, stats, graph


def train_one(seed, weight, interval, device, replay=False):
    dest = folder(seed, weight, interval); dest.mkdir(parents=True, exist_ok=True)
    if (dest / "trained300.json").exists(): return
    views = e.features_only(device); model, prior, epsilon = e.ref.create_models(seed, views, device)
    opt = screen.optimizer_for(model, prior)
    cp = torch.load(screen.source(seed, "latest_checkpoint.pt"), map_location="cpu", weights_only=False)
    assert cp["epoch"] == 200
    model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"]); opt.load_state_dict(cp["optimizer"])
    records = cp["records"].copy(); previous_keys = cp["last_positive_keys"]
    torch.set_rng_state(cp["cpu_rng"])
    if device.type == "cuda": torch.cuda.set_rng_state(cp["cuda_rng"], device)
    del cp
    reference = torch.load(e.ref.folder(seed, "path_original") / "latest_checkpoint.pt", map_location="cpu", weights_only=False)["records"]
    assert records == reference[:200]
    priority = e.negative_priority(len(views[0]), seed, device)
    d.full.match.ETA = weight; network = screen.network_parameters(model)
    history = []; started = time.perf_counter(); target = None; target_epoch = None
    for epoch in range(201, 301):
        for obj in [model, prior]: obj.zero_grad(set_to_none=True)
        refresh = (epoch-201) % interval == 0
        if refresh:
            new_target, trace, stats, graph = infer(model, prior, views, priority, epoch)
            if epoch == 201:
                with np.load(screen.source(seed, "fresh_E200.npz")) as file:
                    assert np.array_equal(new_target.cpu().numpy(), file["r"])
            delta = None if target is None else {"argmax_changes": int((target.argmax(1) != new_target.argmax(1)).sum()),
                "mean_row_L1": float(abs(target-new_target).sum(1).mean())}
            target = new_target; target_epoch = epoch; target_sha = e.base.tensor_sha(target)
            graph_info = d.graph_summary(graph, d.positive_arrays(graph), previous_keys, len(target))
            previous_keys = d.graph_keys(d.positive_arrays(graph), len(target))
            np.savez_compressed(dest / f"e_trace{epoch}.npz", r=target.cpu().numpy(), **trace)
            # Three predetermined witnesses per run, including the last refresh.
            if epoch in [201, 201+5*interval, 301-interval]:
                np.savez_compressed(dest / f"graph{epoch}.npz", **graph)
                d.witness(model, views, dest / f"representations{epoch}.npz")
            assert all(p.grad is None for obj in [model, prior] for p in obj.parameters())
        else: delta = None
        model.train(); order = torch.randperm(len(target), device=device); noise = hashlib.sha256(); losses = []
        for ids in order.split(200):
            opt.zero_grad(set_to_none=True)
            total, _, contrast, rec, reg, ctx = e.base.loss_terms(model, prior, [x[ids] for x in views], target[ids], "em_only")
            assert float(contrast) == 0 and torch.isfinite(total)
            noise.update(ctx["noise"].detach().cpu().numpy().tobytes())
            total.backward(); torch.nn.utils.clip_grad_norm_(network, 100.); torch.nn.utils.clip_grad_norm_(prior.parameters(), 100.)
            opt.step(); losses.append(float(total.detach()))
        assert not target.requires_grad and target.grad is None and e.base.tensor_sha(target) == target_sha
        record = {"epoch": epoch, "order_sha256": e.base.tensor_sha(order), "all_training_epsilon_sha256": noise.hexdigest()}
        assert record == reference[epoch-1], (seed, weight, interval, epoch, "RNG mismatch")
        records.append(record)
        row = {"epoch": epoch, "refresh": refresh, "target_epoch": target_epoch, "target_age_M": epoch-target_epoch,
            "R_sha256": target_sha, "R_detached_fixed_in_M": True, "training_total": float(np.mean(losses))}
        if refresh: row.update({"e": stats, "graph": graph_info, "target_delta": delta})
        if epoch % 25 == 0:
            with torch.no_grad():
                kl, _ = screen.posterior_kl(prior, *e.ref.encode_all(model, views), target)
            row["KL_to_held_R_after_M"] = float(kl)
            print({"arm": arm(weight, interval), "seed": seed, "epoch": epoch, "seconds": round(time.perf_counter()-started, 1)}, flush=True)
        history.append(row); e.save(dest / "progress.json", {"seed": seed, "weight": weight, "interval": interval, "epoch": epoch, "latest": row})
        if epoch in EPOCHS:
            state = {"model": model.state_dict(), "prior": prior.state_dict(), "eval_epsilon": epsilon.cpu(), "last_train_r": target.cpu(), "target_epoch": target_epoch}
            torch.save(state, dest / f"final{epoch}.pt")
            if replay:
                archived = torch.load(baseline(seed, weight) / f"final{epoch}.pt", map_location="cpu", weights_only=False)
                for key in ["model", "prior"]:
                    assert all(torch.equal(value.cpu(), archived[key][name]) for name, value in state[key].items()), (weight, epoch, key)
                e.save(dest / f"REPLAY{epoch}.json", {"passed": True, "model_prior_bitwise_archived": True})
                del archived
            if epoch == 300:
                torch.save({**state, "optimizer": opt.state_dict(), "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    "epoch": epoch, "records": records, "history": history, "last_positive_keys": previous_keys}, dest / "latest_checkpoint.pt")
                e.save(dest / "trained300.json", {"complete": True, "seed": seed, "weight": weight, "interval": interval,
                    "history": history, "records": records, "labels_loaded": False, "replay": replay})
    del model, prior, opt, network, views, target, priority
    gc.collect()
    if device.type == "cuda": torch.cuda.empty_cache()


def train(device):
    d.full.match.configure()
    for weight in WEIGHTS: train_one(6, weight, 1, device, replay=True)
    for interval in [5, 10]:
        for weight in WEIGHTS:
            for seed in d.SEEDS: train_one(seed, weight, interval, device)
    print({"training_complete": True, "new_M_passes": 1400, "labels_loaded": False}, flush=True)


def report(device):
    views = e.features_only(device); history = []; replays = []; generated = []; witnesses = []
    for weight in WEIGHTS:
        for epoch in EPOCHS:
            proof = e.read(folder(6, weight, 1) / f"REPLAY{epoch}.json"); assert proof["passed"]
            replays.append({"weight": weight, "epoch": epoch, **proof})
    for interval in INTERVALS:
        for weight in WEIGHTS:
            for seed in d.SEEDS:
                dest = folder(seed, weight, interval); dest.mkdir(parents=True, exist_ok=True)
                if interval > 1 or seed == 6:
                    trained = e.read(dest / "trained300.json")
                    reference = torch.load(e.ref.folder(seed, "path_original") / "latest_checkpoint.pt", map_location="cpu", weights_only=False)["records"]
                    assert trained["records"] == reference[:300]
                    h = trained["history"]; assert len(h) == 100
                    assert all(x["R_detached_fixed_in_M"] and x["refresh"] == ((x["epoch"]-201) % interval == 0) for x in h)
                    for x in h:
                        assert x["target_epoch"] == 201+((x["epoch"]-201)//interval)*interval
                        if not x["refresh"]: assert x["R_sha256"] == h[x["epoch"]-202]["R_sha256"]
                        else:
                            assert x["e"]["converged"]
                            with np.load(dest / f"e_trace{x['epoch']}.npz") as file: trace = dict(file)
                            after, stats = r.solve_epoch(trace, x["epoch"])
                            assert np.array_equal(after, trace["r"])
                    history.extend(h)
                    for refresh_epoch in sorted({201, 201+5*interval, 301-interval}):
                        actual = dict(np.load(dest / f"graph{refresh_epoch}.npz"))
                        rebuilt = d.witness_geometry(dest / f"representations{refresh_epoch}.npz")
                        for key in ["src", "dst", "near", "support"]: assert np.array_equal(actual[key], rebuilt[key])
                        assert np.allclose(actual["weight"], rebuilt["weight"], atol=1e-10, rtol=1e-10)
                        witnesses.append({"seed": seed, "weight": weight, "interval": interval, "epoch": refresh_epoch, "graph_rebuilt": True})
                for epoch in EPOCHS:
                    model, prior, epsilon = e.ref.create_models(seed, views, device)
                    cp = torch.load(checkpoint(seed, weight, interval, epoch), map_location="cpu", weights_only=False)
                    assert torch.equal(cp["eval_epsilon"].cpu(), epsilon.cpu())
                    model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"]); sha = e.model_sha(model, prior)
                    target, trace, stats, graph = infer(model, prior, views, e.negative_priority(len(views[0]), seed, device), epoch+1)
                    out = dest / f"fresh_E{epoch}.npz"
                    np.savez_compressed(out, r=target.cpu().numpy(), held_r=cp["last_train_r"].cpu().numpy(), **trace)
                    mu, lv = e.ref.encode_all(model, views)
                    sampled = prior.log_joint(mu+epsilon*(.5*lv).exp()).argmax(1).detach().cpu().numpy()
                    heldkl, _ = screen.posterior_kl(prior, mu, lv, cp["last_train_r"].to(device))
                    freshkl, _ = screen.posterior_kl(prior, mu, lv, target)
                    np.savez_compressed(dest / f"predictions{epoch}.npz", sampled=sampled, analytic=trace["logp"].argmax(1), fresh=target.argmax(1).cpu().numpy())
                    assert e.model_sha(model, prior) == sha
                    generated.append({"seed": seed, "weight": weight, "interval": interval, "epoch": epoch,
                        "fresh_E_stats": stats, "held_target_KL": float(heldkl), "fresh_target_KL": float(freshkl),
                        "checkpoint": str(checkpoint(seed, weight, interval, epoch)), "model_sha256": sha,
                        "predictions_sha256": e.base.fingerprint(dest / f"predictions{epoch}.npz")})
                    del model, prior, cp, target, mu, lv
    # Every fit and all new predictions are completed before truth enters.
    _, truth = e.ref.read_data("uci6", torch.device("cpu")); rows = []; panels = {}
    for item in generated:
        seed, weight, interval, epoch = [item[k] for k in ["seed", "weight", "interval", "epoch"]]
        dest = folder(seed, weight, interval)
        with np.load(dest / f"predictions{epoch}.npz") as file: pred = dict(file)
        with np.load(dest / f"fresh_E{epoch}.npz") as file: data = dict(file)
        with np.load(screen.source(seed, "fresh_E200.npz")) as file: initial = dict(file)
        mapping = d.full.probe.controls.alignment(initial["logp"].argmax(1), truth, 10)
        initial_good = mapping[initial["logp"].argmax(1)] == truth
        teacher_good = mapping[initial["r"].argmax(1)] == truth
        correct = mapping[pred["analytic"]] == truth; final_good = mapping[pred["fresh"]] == truth
        repaired = ~initial_good & teacher_good
        row = {**item, **{kind: e.base.evaluate_labels(pred[kind], truth) for kind in ["sampled", "analytic", "fresh"]},
            "held_R": e.base.evaluate_labels(data["held_r"].argmax(1), truth),
            "original_E_repairs": int(repaired.sum()), "original_E_repairs_learned": int((repaired & correct).sum()),
            "original_E_repairs_retained_in_R": int((repaired & final_good).sum()),
            "original_R_correct_to_wrong": int((teacher_good & ~final_good).sum()),
            "original_R_wrong_to_correct": int((~teacher_good & final_good).sum())}
        rows.append(row); e.save(dest / f"epoch{epoch}.json", row)
        if interval == 1:
            archived = e.read(baseline(seed, weight) / f"epoch{epoch}.json")
            assert row["sampled"] == archived["final"]["posterior_sampled_z"]
            assert row["analytic"] == archived["final"]["posterior_analytic"]
            assert row["fresh"] == archived["fresh_R"]
    lines = ["# R刷新间隔：配对实验", "", "相同共识200轮起点，继续到共同250/300轮。只改变每次R连续用于多少次M，权重0.5/1分开对照；图、原始视图对齐、负例在刷新时一并重建。训练只用X和无监督R，标签在所有新预测生成后用于开发评价。", "",
        "| 总轮数 | M权重 | 每多少M刷新 | 模型ACC% | 解析P% | 最终新算R% | 训练持有R% | 原E纠错学会/18 |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for epoch in EPOCHS:
        for weight in WEIGHTS:
            for interval in INTERVALS:
                group = [x for x in rows if (x["epoch"], x["weight"], x["interval"]) == (epoch, weight, interval)]
                key = f"{arm(weight, interval)}_epoch{epoch}"
                p = {kind: float(np.mean([x[kind]["acc"] for x in group])) for kind in ["sampled", "analytic", "fresh", "held_R"]}
                p.update({"per_seed_sampled": [x["sampled"]["acc"] for x in group], "per_seed_fresh": [x["fresh"]["acc"] for x in group],
                    "original_repairs_learned": sum(x["original_E_repairs_learned"] for x in group),
                    "original_R_correct_to_wrong": sum(x["original_R_correct_to_wrong"] for x in group),
                    "original_R_wrong_to_correct": sum(x["original_R_wrong_to_correct"] for x in group),
                    "held_target_KL": float(np.mean([x["held_target_KL"] for x in group])), "fresh_target_KL": float(np.mean([x["fresh_target_KL"] for x in group]))})
                panels[key] = p
                lines.append(f"| {epoch} | {weight:g} | {interval} | {100*p['sampled']:.3f} | {100*p['analytic']:.3f} | {100*p['fresh']:.3f} | {100*p['held_R']:.3f} | {p['original_repairs_learned']}/18 |")
    lines += ["", "每1M基准复用之前全部三个种子，并以新实现对两种权重的种子6做250/300逐位复现。每5/10M使用同数量M、较少E求解；最终R统一在最后一次M后新算，不能用旧训练目标代替。共同300轮停止，无各种子最好轮次拼接。延长预算不证明M全局收敛；本轮是同数据开发，无独立泛化声明。"]
    (OUT / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    e.save(OUT / "summary.json", {"rows": rows, "panels": panels, "labels_in_training": False})
    refreshes = [x for x in history if x["refresh"]]
    assert len(history) == 1400 and len(refreshes) == 380
    e.save(OUT / "FINAL_AUDIT.json", {"passed": True, "new_M_passes": len(history), "new_training_E_solves": len(refreshes),
        "unconverged_E": sum(not x["e"]["converged"] for x in refreshes), "all_refresh_E_replayed_exact": True,
        "replay_controls": replays, "graph_witnesses": witnesses, "fresh_readouts": len(generated),
        "actual_order_epsilon_paired": True, "R_held_exact_between_refreshes": True, "labels_in_training": False})
    print({"panels": panels}, flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("phase", choices=["train", "report"])
    args = parser.parse_args(); torch.set_num_threads(2); setup()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase == "train": train(device)
    else: report(device)


if __name__ == "__main__": main()

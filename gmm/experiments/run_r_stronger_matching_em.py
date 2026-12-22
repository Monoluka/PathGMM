"""Conditional refreshed-E/M validation of the fixed-R matching screen.

Continue identical best200 states to300; only lateM ETA changes.
Replay ETA.5 seed6 must reproduce archived250/300 model/prior bitwise.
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
from experiments import run_r_fixed_target_absorption as screen

r = screen.parent
d = r.d
e = r.e
OUT = ROOT / "results/r_stronger_matching_em"
CONTROL = ROOT / "results/r_raw_view_budget300"


def folder(seed, arm): return OUT / arm / f"seed{seed}"


def setup():
    r.setup()
    decision = e.read(screen.OUT / "summary.json")
    weight = decision["selected_for_EM"]
    assert weight in [1., 2.], "Predeclared fixed-R benefit gate did not pass"
    OUT.mkdir(parents=True, exist_ok=True)
    previous = e.read(screen.OUT / "protocol.json")
    sources = [Path(__file__), Path(screen.__file__), Path(r.__file__)]
    inputs = [screen.OUT / "summary.json", screen.OUT / "FINAL_AUDIT.json", screen.OUT / "measurement_amendment.json"]
    inputs += [CONTROL / f"seed{s}" / name for s in d.SEEDS for name in ["final250.pt", "final300.pt", "epoch250.json", "epoch300.json"]]
    inputs += [screen.source(s, name) for s in d.SEEDS for name in ["latest_checkpoint.pt", "fresh_E200.npz"]]
    protocol = {"seeds": d.SEEDS, "selected_matching_weight": weight, "start_total_M": 200, "end_total_M": 300,
        "validation": "unmodified current E everyM, raw view4mix1 and current graph rebuild; originalP negative rules; only M extra posterior match ETA changes from.5 to selected weight",
        "start": "preserve original consensus200 model,prior,optimizer,CPU+CUDA RNG,end100 LR; NOT initialized from fixed-R screen output",
        "control": "reuse archived eta.5 consensus300; new seed6 full100-step eta.5 replay must be BITWISE at250/300 model/prior",
        "pairing": "actual order/epsilon original500 records201:300, R detached fixed inside each individual M",
        "initial_E": "E201 R bitwise equal original fresh_E200.r for every arm",
        "budget": "common300, evaluate250/300; no per-seed best epoch stitching; no claim M globally converged",
        "label_use": "fit/E use X only; report-only same-data development, no independent test",
        "sources": {**previous["sources"], **{str(p): e.base.fingerprint(p) for p in sources}},
        "inputs": {**previous["inputs"], **{str(p): e.base.fingerprint(p) for p in inputs}},
        "data_sha256": previous["data_sha256"]}
    path = OUT / "protocol.json"
    if path.exists(): assert e.read(path) == protocol, "Stronger matching protocol frozen"
    else:
        e.save(path, protocol); (OUT / "sources").mkdir(exist_ok=True)
        for p in sources: shutil.copy2(p, OUT / "sources" / p.name)
    for path, sha in {**protocol["sources"], **protocol["inputs"]}.items(): assert e.base.fingerprint(Path(path)) == sha, path
    assert e.base.fingerprint(e.ref.HCL_ROOT / "data/handwritten.mat") == protocol["data_sha256"]
    return weight


def train_one(seed, weight, arm, device):
    dest = folder(seed, arm); dest.mkdir(parents=True, exist_ok=True)
    if (dest / "trained300.json").exists(): return
    views = e.features_only(device)
    model, prior, epsilon = e.ref.create_models(seed, views, device)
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
    history = []; started = time.perf_counter()
    for epoch in range(201, 301):
        for obj in [model, prior]: obj.zero_grad(set_to_none=True)
        graph = e.geometry(model, views)
        pos = e.positive_pairs(graph, d.GEOMETRY, device)
        near = torch.as_tensor(graph["near"], device=device)
        logp, agreement, _, _, _ = d.full.ORIGINAL_POSTERIOR(model, prior, views)
        neg = e.negative_pairs(logp, agreement, near, priority, .9)
        assert not near[neg[0], neg[1]].any()
        trace = d.trace_input(logp, agreement, pos, neg)
        probability, stats = r.solve_epoch(trace, epoch); assert stats["converged"]
        if epoch == 201:
            with np.load(screen.source(seed, "fresh_E200.npz")) as saved: assert np.array_equal(probability, saved["r"])
        target = torch.as_tensor(probability, device=device, dtype=logp.dtype).detach()
        target_sha = e.base.tensor_sha(target)
        assert all(p.grad is None for obj in [model, prior] for p in obj.parameters())
        graph_info = d.graph_summary(graph, d.positive_arrays(graph), previous_keys, len(target))
        previous_keys = d.graph_keys(d.positive_arrays(graph), len(target))
        if epoch in [201, 250, 300]:
            e.save_trace(dest / f"e_trace{epoch}.npz", logp, target, agreement, pos, neg)
            np.savez_compressed(dest / f"graph{epoch}.npz", **graph)
            d.witness(model, views, dest / f"representations{epoch}.npz")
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
        assert record == reference[epoch-1]; records.append(record)
        row = {"epoch": epoch, "M_matching_weight": weight, "e": stats, "graph": graph_info,
            "training_total": float(np.mean(losses)), "R_sha256": target_sha, "R_detached_fixed_in_M": True}
        if epoch % 25 == 0:
            with torch.no_grad():
                kl, _ = screen.posterior_kl(prior, *e.ref.encode_all(model, views), target)
            row["target_KL_after_M"] = float(kl)
            print({"arm": arm, "seed": seed, "epoch": epoch, "seconds": round(time.perf_counter()-started, 1)}, flush=True)
        history.append(row)
        e.save(dest / "progress.json", {"seed": seed, "arm": arm, "epoch": epoch, "latest": row})
        if epoch in [250, 300]:
            state = {"model": model.state_dict(), "prior": prior.state_dict(), "eval_epsilon": epsilon.cpu(), "last_train_r": target.cpu()}
            torch.save(state, dest / f"final{epoch}.pt")
            if arm == "control_replay":
                old = torch.load(CONTROL / f"seed{seed}" / f"final{epoch}.pt", map_location="cpu", weights_only=False)
                for key in ["model", "prior"]:
                    assert all(torch.equal(value.cpu(), old[key][name]) for name, value in state[key].items()), (epoch, key)
                e.save(dest / f"REPLAY{epoch}.json", {"passed": True, "model_prior_bitwise_archived": True})
                del old
            if epoch == 300:
                torch.save({**state, "optimizer": opt.state_dict(), "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    "epoch": epoch, "records": records, "history": history}, dest / "latest_checkpoint.pt")
                e.save(dest / "trained300.json", {"complete": True, "seed": seed, "weight": weight, "history": history,
                    "records": records, "labels_loaded": False})
    del model, prior, opt, network, views
    gc.collect()
    if device.type == "cuda": torch.cuda.empty_cache()


def train(weight, device):
    d.full.match.configure()
    train_one(6, .5, "control_replay", device)
    for seed in d.SEEDS: train_one(seed, weight, f"eta{weight:g}", device)
    print({"training_complete": True, "labels_loaded": False}, flush=True)


def report(weight, device):
    for epoch in [250, 300]: assert e.read(folder(6, "control_replay") / f"REPLAY{epoch}.json")["passed"]
    views = e.features_only(device); fresh = {}; witnesses = []; history = []
    for arm, seeds in [("control_replay", [6]), (f"eta{weight:g}", d.SEEDS)]:
        for seed in seeds:
            dest = folder(seed, arm); trained = e.read(dest / "trained300.json")
            reference = torch.load(e.ref.folder(seed, "path_original") / "latest_checkpoint.pt", map_location="cpu", weights_only=False)["records"]
            assert trained["records"] == reference[:300]
            assert all(x["e"]["converged"] and x["R_detached_fixed_in_M"] for x in trained["history"])
            history.extend(trained["history"])
            for epoch in [201, 250, 300]:
                with np.load(dest / f"e_trace{epoch}.npz") as file: trace = dict(file)
                inferred, stats = r.solve_epoch(trace, epoch); assert np.array_equal(inferred, trace["r"])
                actual = dict(np.load(dest / f"graph{epoch}.npz")); rebuilt = d.witness_geometry(dest / f"representations{epoch}.npz")
                for key in ["src", "dst", "near", "support"]: assert np.array_equal(actual[key], rebuilt[key])
                assert np.allclose(actual["weight"], rebuilt["weight"], atol=1e-10, rtol=1e-10)
                witnesses.append({"arm": arm, "seed": seed, "epoch": epoch, "E_replay_exact": True, "graph_reconstructed": True})
            if arm == "control_replay": continue
            for epoch in [250, 300]:
                model, prior, _ = e.ref.create_models(seed, views, device)
                cp = torch.load(dest / f"final{epoch}.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"]); sha = e.model_sha(model, prior)
                graph = e.geometry(model, views)
                logp, agreement, _, _, _ = d.full.ORIGINAL_POSTERIOR(model, prior, views)
                pos = e.positive_pairs(graph, d.GEOMETRY, device)
                neg = e.negative_pairs(logp, agreement, torch.as_tensor(graph["near"], device=device), e.negative_priority(len(logp), seed, device), .9)
                trace = d.trace_input(logp, agreement, pos, neg)
                inferred, stats = r.solve_epoch(trace, epoch+1); assert stats["converged"]
                np.savez_compressed(dest / f"fresh_E{epoch}.npz", r=inferred, **trace)
                fresh[(seed, epoch)] = inferred.argmax(1)
                assert e.model_sha(model, prior) == sha
                del model, prior, cp
    # All new graph/E readouts were generated before truth is loaded.
    _, truth = e.ref.read_data("uci6", torch.device("cpu")); rows = []; means = {}
    for seed in d.SEEDS:
        dest = folder(seed, f"eta{weight:g}")
        model, prior, epsilon = e.ref.create_models(seed, views, device)
        for epoch in [250, 300]:
            cp = torch.load(dest / f"final{epoch}.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"])
            row = {"seed": seed, "epoch": epoch, "weight": weight, "final": e.base.evaluate(model, prior, views, truth, epsilon),
                "fresh_R": e.base.evaluate_labels(fresh[(seed, epoch)], truth), "baseline": e.read(CONTROL / f"seed{seed}" / f"epoch{epoch}.json")["final"]}
            rows.append(row); e.save(dest / f"epoch{epoch}.json", row)
        del model, prior, cp
    lines = ["# 加强M匹配：刷新E的完整续跑验证", "", f"从原共识200轮模型出发，继续到300轮；E按原规则每轮刷新，M额外匹配权重由0.5改为{weight:g}。与原版使用相同优化器、学习率、实际样本顺序及噪声。原0.5新流程种子6在250/300轮模型逐位复现。", "",
        "| 总轮数 | 原版模型ACC% | 加强版模型ACC% | 加强版解析P% | 加强版最终R% |", "|---|---:|---:|---:|---:|"]
    for epoch in [250, 300]:
        selected = [x for x in rows if x["epoch"] == epoch]
        item = {"baseline_sampled": float(np.mean([x["baseline"]["posterior_sampled_z"]["acc"] for x in selected])),
            "sampled": float(np.mean([x["final"]["posterior_sampled_z"]["acc"] for x in selected])),
            "analytic": float(np.mean([x["final"]["posterior_analytic"]["acc"] for x in selected])),
            "R": float(np.mean([x["fresh_R"]["acc"] for x in selected])),
            "per_seed_sampled": [x["final"]["posterior_sampled_z"]["acc"] for x in selected]}
        means[str(epoch)] = item
        lines.append(f"| {epoch} | {100*item['baseline_sampled']:.3f} | {100*item['sampled']:.3f} | {100*item['analytic']:.3f} | {100*item['R']:.3f} |")
    lines += ["", "训练/构图/E求解不使用真实类别；固定R阶段选权重以及本报告属于同数据开发。此次只验证从200轮起改变后期M权重，不是从头训练全程使用该权重；共同300轮停止，不拼接各种子最好轮次，不保证M全局收敛。"]
    (OUT / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    e.save(OUT / "summary.json", {"weight": weight, "rows": rows, "means": means, "labels_in_training": False})
    e.save(OUT / "FINAL_AUDIT.json", {"passed": True, "control_seed6_bitwise250_300": True, "actual_M_passes": len(history),
        "unconverged_E": sum(not x["e"]["converged"] for x in history), "max_E_residual": max(x["e"]["residual"] for x in history),
        "witnesses": witnesses, "all_M_actual_order_epsilon_paired": True, "R_fixed_detached_in_each_M": True})
    print({"weight": weight, "means": means}, flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("phase", choices=["train", "report"])
    args = parser.parse_args(); torch.set_num_threads(2); weight = setup()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase == "train": train(weight, device)
    else: report(weight, device)


if __name__ == "__main__": main()

"""Long-budget convergence control for pure VaDE / direct fused mu / z.

All three seeds and arms reach the same common budget. Minimum500; extend
all nine runs to1000 if any fixed-noise training objective fails plateau.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_fused_latent_contrastive_path_vade as short
from experiments.run_multiview_path_vade_paper import read_data, HCL_ROOT
from experiments.run_local_consistency_path_vade import save_json, fingerprint
from experiments.run_cross_view_contrastive_path_vade import evaluate

OUT = ROOT / "results/fused_latent_training_budget"
SEEDS = short.SEEDS
ARMS = ["path_original", "fused_mu", "fused_z"]
BUDGETS = [500, 1000]


def folder(seed, arm):
    return OUT / arm / f"seed{seed}"


@torch.no_grad()
def fixed_objective(model, prior, views, labels, arm, seed, device):
    """Ten fixed mixed batches + identical fixed epsilon at every checkpoint."""
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed + 80001)
        gen = torch.Generator(device="cpu").manual_seed(seed + 70001)
        order = torch.randperm(len(labels), generator=gen).to(device)
        values = []
        model.eval()
        for ids in order.split(short.BATCH):
            total, base, cl, rec, reg, _ = short.loss_terms(model, prior, [v[ids] for v in views], labels[ids], arm)
            values.append(torch.stack([total, base, rec, reg, cl]))
        mean = torch.stack(values).mean(0).cpu().tolist()
    return dict(zip(["total", "base", "reconstruction", "regularizer", "contrastive"], mean))


def convergence(history, arm, end):
    rows = [r for r in history if end - 100 <= r["epoch"] <= end]
    if len(rows) < 11:
        return {"plateau": False, "reason": "need11 checkpoints spanning100epochs"}
    components = ["base", "reconstruction", "regularizer"] + ([] if arm == "path_original" else ["contrastive"])
    diagnostics = {}
    for key in components:
        x = np.asarray([r["epoch"] for r in rows], dtype=float)
        y = np.asarray([r["fixed_objective"][key] for r in rows])
        scale = max(float(np.abs(y).mean()), 1.)
        trend = float(np.polyfit(x-x[0], y, 1)[0] * 100 / scale)
        spread = float(np.ptp(y) / scale)
        diagnostics[key] = {"relative_linear_change_per100epochs": trend,
            "relative_range_last100epochs": spread, "start": float(y[0]), "end": float(y[-1]),
            "plateau": abs(trend) <= .005 and spread <= .02}
    return {"plateau": all(d["plateau"] for d in diagnostics.values()), "components": diagnostics,
            "scope": "operational loss plateau; not proof of a global optimum"}


def save_checkpoint(path, model, prior, optimizer, epsilon, epoch, history, records, device):
    temp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "prior": prior.state_dict(), "optimizer": optimizer.state_dict(),
        "eval_epsilon": epsilon.cpu(), "epoch": epoch, "history": history, "records": records,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}, temp)
    temp.replace(path)


def run(seed, arm, target, device):
    output = folder(seed, arm)
    output.mkdir(parents=True, exist_ok=True)
    result_file = output / f"epoch{target}.json"
    if result_file.exists() and short.read_json(result_file).get("complete"):
        print({"seed": seed, "arm": arm, "budget": target, "status": "existing_complete"}, flush=True)
        return
    views, truth = read_data("uci6", device)
    labels = torch.as_tensor(truth, dtype=torch.long, device=device)
    model, prior, epsilon = short.create_models(seed, views, device)
    network = list(model.encoders.parameters()) + list(model.decoders.parameters()) + [model.view_logits]
    optimizer = torch.optim.Adam([{"params": network, "lr": 1e-4},
        {"params": list(prior.parameters()), "lr": .002}], eps=1e-4)
    checkpoint_file = output / "latest_checkpoint.pt"
    epoch_start, history, records = 0, [], []
    if checkpoint_file.exists():
        cp = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
        model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"])
        optimizer.load_state_dict(cp["optimizer"])
        assert torch.equal(cp["eval_epsilon"], epsilon.cpu())
        epoch_start, history, records = cp["epoch"], cp["history"], cp["records"]
        torch.set_rng_state(cp["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(cp["cuda_rng"], device)
        del cp
    start = time.perf_counter()
    for epoch in range(epoch_start+1, target+1):
        if epoch == 501:
            for group in optimizer.param_groups:
                group["lr"] *= .3
        model.train()
        order = torch.randperm(len(truth), device=device)
        order_sha = hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
        noise_digest = hashlib.sha256()
        training = []
        for ids in order.split(short.BATCH):
            optimizer.zero_grad(set_to_none=True)
            total, base, cl, rec, reg, ctx = short.loss_terms(model, prior, [v[ids] for v in views], labels[ids], arm)
            if not torch.isfinite(total):
                raise FloatingPointError(f"nonfinite {seed} {arm} epoch{epoch}")
            noise_digest.update(ctx["noise"].detach().cpu().numpy().tobytes())
            total.backward()
            torch.nn.utils.clip_grad_norm_(network, 100.)
            torch.nn.utils.clip_grad_norm_(prior.parameters(), 100.)
            optimizer.step()
            training.append(torch.stack([total.detach(), rec.detach(), reg.detach(), cl.detach()]))
        if epoch <= 100 and epoch % 10 == 0:
            for group in optimizer.param_groups:
                group["lr"] *= .9
        records.append({"epoch": epoch, "order_sha256": order_sha,
                        "all_training_epsilon_sha256": noise_digest.hexdigest()})
        if epoch == 1 or epoch % 10 == 0:
            current = evaluate(model, prior, views, truth, epsilon)
            objective = fixed_objective(model, prior, views, labels, arm, seed, device)
            parts = torch.stack(training).mean(0).cpu().tolist()
            row = {"epoch": epoch, "fixed_objective": objective,
                "training_total": parts[0], "training_reconstruction": parts[1],
                "training_regularizer": parts[2], "training_contrastive": parts[3],
                "learning_rates": [g["lr"] for g in optimizer.param_groups], **current}
            history.append(row)
            save_json(output / "progress.json", {"seed": seed, "arm": arm, "target": target,
                "epoch": epoch, "history": history, "seconds_this_segment": time.perf_counter()-start})
            if epoch == 1 or epoch % 50 == 0:
                print({"seed": seed, "arm": arm, "epoch": epoch, "target": target,
                    "sampled_ACC": current["posterior_sampled_z"]["acc"],
                    "analytic_ACC": current["posterior_analytic"]["acc"],
                    "fixed_loss": round(objective["total"], 5),
                    "seconds_this_segment": round(time.perf_counter()-start, 1)}, flush=True)
        if epoch == 100:
            reference = short.folder(arm, seed)
            old = torch.load(reference / "final.pt", map_location="cpu", weights_only=False)
            assert current == short.read_json(reference / "result.json")["final"]
            for key, module in [("model", model), ("prior", prior)]:
                assert all(torch.equal(t.cpu(), old[key][k]) for k,t in module.state_dict().items()), (seed,arm,key)
            save_json(output / "first100_replay.json", {"all_final_tensors_bitwise_match": True,
                "metrics_match": True, "reference": str(reference), "final": current})
            del old
        if epoch % 100 == 0 or epoch == target:
            save_checkpoint(checkpoint_file, model, prior, optimizer, epsilon, epoch, history, records, device)
    # A checkpoint exactly at target can be resumed after an interrupted report.
    current = evaluate(model, prior, views, truth, epsilon)
    diagnostics = convergence(history, arm, target)
    result = {"complete": True, "seed": seed, "arm": arm, "epochs": target,
        "true_labels_in_training": arm != "path_original", "final": current,
        "fixed_objective": history[-1]["fixed_objective"], "convergence": diagnostics,
        "history": history, "criterion": "fixed common budget, final epoch only",
        "base_first100_replayed_exactly": short.read_json(output/"first100_replay.json")}
    save_json(result_file, result)
    short.save_predictions(output / f"epoch{target}", model, prior, views, truth, epsilon)
    print({"seed": seed, "arm": arm, "budget": target, "plateau": diagnostics["plateau"],
           "status": "complete"}, flush=True)
    del model, prior, optimizer, network, views
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def report():
    summary = {"budgets": {}, "seeds": SEEDS, "label_assisted_contrast": True}
    lines = ["# μ/z直接对比的训练预算与收敛对照", "", "三种子、纯VaDE/融合μ/实际采样z配对。前100轮与原实验逐位复现；101–500轮保持第100轮末学习率，501–1000轮使用其0.3倍。标签辅助对比组不属于无监督成绩。", ""]
    for budget in BUDGETS:
        panel = {}
        lines += [f"## {budget}轮", "", "| 方法 | 完成种子 | 采样ACC% | 解析ACC% | NMI | ARI | 损失平台种子数 |", "|---|---|---:|---:|---:|---:|---:|"]
        for arm in ARMS:
            entries = [(s, short.read_json(folder(s,arm)/f"epoch{budget}.json")) for s in SEEDS
                       if (folder(s,arm)/f"epoch{budget}.json").exists()]
            if not entries:
                continue
            metric = {r: {m: {"values": [e["final"][r][m] for _,e in entries],
                "mean": float(np.mean([e["final"][r][m] for _,e in entries])),
                "std": float(np.std([e["final"][r][m] for _,e in entries],ddof=1)) if len(entries)>1 else 0.}
                for m in ["acc","nmi","ari"]} for r in ["posterior_sampled_z","posterior_analytic"]}
            plateau = sum(e["convergence"]["plateau"] for _,e in entries)
            panel[arm] = {"completed_seeds": [s for s,_ in entries], "metrics": metric,
                          "plateau_seeds": plateau}
            a,b = metric["posterior_sampled_z"],metric["posterior_analytic"]
            lines.append(f"| {arm} | {[s for s,_ in entries]} | {100*a['acc']['mean']:.2f} ± {100*a['acc']['std']:.2f} | {100*b['acc']['mean']:.2f} | {a['nmi']['mean']:.4f} | {a['ari']['mean']:.4f} | {plateau}/{len(entries)} |")
        summary["budgets"][str(budget)] = panel
        if len(panel)==3 and all(len(v["completed_seeds"])==3 for v in panel.values()):
            effects={}
            for a,b in [("fused_mu","path_original"),("fused_z","path_original"),("fused_z","fused_mu")]:
                d = [100*(x-y) for x,y in zip(panel[a]["metrics"]["posterior_sampled_z"]["acc"]["values"], panel[b]["metrics"]["posterior_sampled_z"]["acc"]["values"])]
                effects[f"{a}_minus_{b}"] = d
                lines += ["", f"- {a} − {b}（采样百分点）：{', '.join(f'{x:+.2f}' for x in d)}；均值{np.mean(d):+.2f}。"]
            panel["paired_effects_pp"] = effects
    decision = OUT / "budget_decision.json"
    if decision.exists():
        summary["decision"] = short.read_json(decision)
        lines += ["", f"共同最终预算：{summary['decision']['final_budget']}轮。"]
    lines += ["", "平台标准：固定批次/噪声下最后100轮，基础目标、重构、正则及适用的对比项，相对线性趋势均≤0.5%、相对波动范围≤2%（尺度下限1）。这是操作性收敛判断，不能证明全局最优。未达标准的组必须明确报告，不能声称已经完全排除训练不充分。"]
    save_json(OUT/"summary.json",summary)
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    files = [Path(__file__),Path(short.__file__),ROOT/"experiments/run_multiview_path_vade_paper.py",
             ROOT/"experiments/run_cross_view_contrastive_path_vade.py"]
    archived = {str(short.folder(a,s)/"final.pt"): fingerprint(short.folder(a,s)/"final.pt") for a in ARMS for s in SEEDS}
    protocol = {"seeds":SEEDS,"arms":ARMS,"minimum_epochs":500,"maximum_epochs":1000,
        "common_budget_rule":"if any of9 runs not plateau at500, extend all9 to1000",
        "schedule":"original through100; hold epoch100 end LR until500; multiply.3 at501 and hold",
        "beta":.5,"temperature":.2,"batch_size":200,"alpha":.1,
        "plateau":"last100 fixed-loss epochs, abs relative linear trend<=.005 and range<=.02 for base/reconstruction/regularizer/contrast; scale=max(mean_abs,1)",
        "objective_rng":"fixed batches seed+70001 CPU generator; forward noise seed+80001 in fork_rng",
        "no_best_epoch_selection":True,"oracle_labels_not_unsupervised":True,
        "first100_all9_runs_must_match_archived_final_tensors":True,
        "sources":{str(p):fingerprint(p) for p in files},"archive_sha256":archived,
        "dataset_sha256":fingerprint(HCL_ROOT/"data/handwritten.mat")}
    p=OUT/"protocol.json"
    if p.exists() and short.read_json(p)!=protocol:
        raise RuntimeError("Protocol changed; use new output directory")
    save_json(p,protocol)
    for i,p in enumerate(files):
        dest=OUT/"sources"/f"{i}_{p.name}"
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(p,dest)


def audit(device):
    from vade_hcl_mvc.evaluation import evaluate_labels
    protocol=short.read_json(OUT/"protocol.json")
    assert all(fingerprint(Path(p))==h for p,h in protocol["sources"].items())
    assert all(fingerprint(Path(p))==h for p,h in protocol["archive_sha256"].items())
    target=short.read_json(OUT/"budget_decision.json")["final_budget"]
    rows=[]
    for seed in SEEDS:
        views,y=read_data("uci6",device)
        reference=None
        for arm in ARMS:
            output=folder(seed,arm)
            result=short.read_json(output/f"epoch{target}.json")
            cp=torch.load(output/"latest_checkpoint.pt",map_location="cpu",weights_only=False)
            assert cp["epoch"]==target
            assert short.read_json(output/"first100_replay.json")["all_final_tensors_bitwise_match"]
            records=cp["records"]
            if reference is None:
                reference=records
            else:
                assert records==reference
            model,prior,epsilon=short.create_models(seed,views,device)
            model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"])
            actual=evaluate(model,prior,views,y,epsilon)
            assert actual==result["final"]
            labels=torch.as_tensor(y,dtype=torch.long,device=device)
            assert fixed_objective(model,prior,views,labels,arm,seed,device)==result["fixed_objective"]
            predictions=np.load(output/f"epoch{target}/predictions.npz")
            for key,readout in [("sampled","posterior_sampled_z"),("analytic","posterior_analytic")]:
                assert evaluate_labels(predictions[key],y)==actual[readout]
            rows.append({"seed":seed,"arm":arm,"epochs":target,"metrics":result["final"],
                "convergence":result["convergence"],"subgroups":short.read_json(output/f"epoch{target}/posthoc.json")["subgroups"]})
            del model,prior,cp
    save_json(OUT/"FINAL_AUDIT.json",{"passed":True,"final_budget":target,"rows":rows,
        "all9_first100_replays_bitwise_match":True,"all_training_orders_and_noise_paired":True,
        "all_final_metrics_and_fixed_objectives_recomputed":True,
        "all9_loss_plateau":all(r["convergence"]["plateau"] for r in rows)})
    print({"audit_passed":True,"final_budget":target,"all9_plateau":all(r["convergence"]["plateau"] for r in rows)},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.audit:
        audit(device);return
    setup()
    final_budget=500
    for target in BUDGETS:
        for seed in SEEDS:
            for arm in ARMS:
                run(seed,arm,target,device)
                report()
        decisions=[short.read_json(folder(s,a)/f"epoch{target}.json")["convergence"]["plateau"] for s in SEEDS for a in ARMS]
        final_budget=target
        if all(decisions):
            break
    save_json(OUT/"budget_decision.json",{"final_budget":final_budget,
        "all9_plateau":all(decisions),"common_budget_for_all_arms":True,
        "reason":"all9 plateau" if all(decisions) else "maximum1000 reached; report remaining convergence uncertainty"})
    report()
    audit(device)
    print({"status":"complete","report":str(OUT/"REPORT.md")},flush=True)


if __name__=="__main__":
    main()

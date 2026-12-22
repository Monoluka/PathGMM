"""Original seeds0-9 matched100-epoch panel; historical top3 convergence.

True labels define fused-mu/z SupCon relations. Baseline is path VaDE.
All old seeds are reported; top3 are fixed from OLD results before training.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_fused_latent_contrastive_path_vade as short
from experiments import run_fused_latent_training_budget as long
from experiments.run_multiview_path_vade_paper import (
    HCL_ROOT,MultiViewVaDE,TrainablePathPrior,data_spec,read_data,seed_all,encode_all,initialize_priors,
)
from experiments.run_local_consistency_path_vade import save_json,fingerprint
from experiments.run_cross_view_contrastive_path_vade import evaluate
from vade_hcl_mvc.pretrained import load_dmvcvae_pretrained

OUT=ROOT/"results/fused_latent_original_seeds"
OLD=ROOT/"results/multiview_path_paper"
SEEDS=list(range(10))
ARMS=["path_original","fused_mu","fused_z"]
LONG_BUDGETS=[500,1000,1500,2000]


def old(seed):
    return short.read_json(OLD/f"uci6_seed{seed}.json")["arms"]["path_2x5"]


def historical_ranking():
    return sorted(SEEDS,key=lambda s:(-old(s)["final"]["posterior_sampled_z"]["acc"],s))


def folder(seed,arm):
    return OUT/arm/f"seed{seed}"


def prepare_initial(seed,device):
    target=OUT/"initials"/f"seed{seed}.pt"
    if target.exists():
        return
    seed_all(seed)
    views,truth=read_data("uci6",device)
    model=MultiViewVaDE([v.shape[1] for v in views],10,[500,500,2000],10,data_spec("uci6")["activation"]).to(device)
    load_dmvcvae_pretrained(HCL_ROOT/"DMVCVAE-main/MVCVAE_pretrain/UCI6.h5",model)
    with torch.no_grad():
        mu,lv=encode_all(model,views)
        gen=torch.Generator(device=device).manual_seed(seed+40001)
        init_z=mu+torch.randn(mu.shape,device=device,generator=gen)*(.5*lv).exp()
        gen=torch.Generator(device=device).manual_seed(seed+60001)
        epsilon=torch.randn(mu.shape,device=device,generator=gen)
    prior=TrainablePathPrior(10,10).to(device)
    diagnostic=initialize_priors(model,prior,init_z.cpu().numpy(),seed)
    initial=evaluate(model,prior,views,truth,epsilon)
    assert initial["posterior_sampled_z"]==old(seed)["initial"]["posterior_sampled_z"],(seed,"initial replay")
    target.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.state_dict(),"prior":prior.state_dict(),"epsilon":epsilon.cpu()},target)
    save_json(target.with_suffix(".json"),{"seed":seed,"initial":initial,"initialization":diagnostic,
        "historical_initial_metrics_match":True,"sha256":fingerprint(target)})


def create_models(seed,views,device):
    state=torch.load(OUT/"initials"/f"seed{seed}.pt",map_location="cpu",weights_only=False)
    seed_all(seed+100000)
    model=MultiViewVaDE([v.shape[1] for v in views],10,[500,500,2000],10,data_spec("uci6")["activation"]).to(device)
    model.load_state_dict(state["model"])
    prior=TrainablePathPrior(10,10).to(device);prior.load_state_dict(state["prior"])
    return model,prior,state["epsilon"].to(device)


def run100(seed,arm,device,selected):
    output=folder(seed,arm);output.mkdir(parents=True,exist_ok=True)
    if (output/"epoch100.json").exists() and short.read_json(output/"epoch100.json").get("complete"):
        return
    if arm!="path_original":
        baseline=short.read_json(folder(seed,"path_original")/"epoch100.json")
        assert baseline["historical_baseline_all_11_metrics_match"]
    views,truth=read_data("uci6",device)
    labels=torch.as_tensor(truth,dtype=torch.long,device=device)
    model,prior,epsilon=create_models(seed,views,device)
    initial=evaluate(model,prior,views,truth,epsilon)
    mixed=torch.as_tensor(np.concatenate([np.flatnonzero(truth==c)[:20] for c in np.unique(truth)]),device=device)
    gradient=None if arm=="path_original" else short.gradient_check(model,prior,[v[mixed] for v in views],labels[mixed],arm,device)
    network=list(model.encoders.parameters())+list(model.decoders.parameters())+[model.view_logits]
    optimizer=torch.optim.Adam([{"params":network,"lr":1e-4},{"params":list(prior.parameters()),"lr":.002}],eps=1e-4)
    history,records,relations=[],[],[]
    start=time.perf_counter()
    for epoch in range(1,101):
        model.train();order=torch.randperm(len(truth),device=device)
        order_hash=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
        noise_hash=hashlib.sha256();parts=[];valid=0;positives=0;same_z=0
        for ids in order.split(200):
            optimizer.zero_grad(set_to_none=True)
            total,base,cl,rec,reg,ctx=short.loss_terms(model,prior,[v[ids] for v in views],labels[ids],arm)
            assert torch.isfinite(total)
            noise_hash.update(ctx["noise"].detach().cpu().numpy().tobytes())
            valid+=ctx["valid_anchors"];positives+=ctx["positive_positions"]
            same_z+=int(ctx["same_z_for_contrast_reconstruction_and_prior"])
            total.backward()
            torch.nn.utils.clip_grad_norm_(network,100.)
            torch.nn.utils.clip_grad_norm_(prior.parameters(),100.)
            optimizer.step()
            parts.append(torch.stack([total.detach(),rec.detach(),reg.detach(),cl.detach()]))
        records.append({"epoch":epoch,"order_sha256":order_hash,"all_training_epsilon_sha256":noise_hash.hexdigest()})
        relations.append({"epoch":epoch,"valid_anchors":valid,"positive_positions":positives,"same_z_object_batches":same_z})
        if epoch%10==0:
            for g in optimizer.param_groups:g["lr"]*=.9
        if epoch==1 or epoch%10==0:
            current=evaluate(model,prior,views,truth,epsilon)
            fixed=long.fixed_objective(model,prior,views,labels,arm,seed,device)
            mean=torch.stack(parts).mean(0).cpu().tolist()
            row={"epoch":epoch,"fixed_objective":fixed,"learning_rates":[g["lr"] for g in optimizer.param_groups],
                "training_total":mean[0],"training_reconstruction":mean[1],"training_regularizer":mean[2],"training_contrastive":mean[3],**current}
            history.append(row)
            if arm=="path_original":
                reference=[h for h in old(seed)["history"] if h["epoch"]==epoch][0]
                assert current["posterior_sampled_z"]==reference["posterior_sampled_z"],(seed,epoch,"legacy baseline mismatch")
            save_json(output/"progress.json",{"seed":seed,"arm":arm,"epoch":epoch,"target":100,"history":history})
            if epoch==1 or epoch%20==0:
                print({"seed":seed,"arm":arm,"epoch":epoch,"sampled_ACC":current["posterior_sampled_z"]["acc"],
                    "analytic_ACC":current["posterior_analytic"]["acc"],"seconds":round(time.perf_counter()-start,1)},flush=True)
    final=evaluate(model,prior,views,truth,epsilon)
    torch.save({"model":model.state_dict(),"prior":prior.state_dict(),"eval_epsilon":epsilon.cpu(),
        "sample_ids":torch.arange(len(truth)),"seed":seed,"arm":arm,"label_assisted":arm!="path_original"},output/"final.pt")
    short.save_predictions(output,model,prior,views,truth,epsilon)
    if seed in selected:
        long.save_checkpoint(output/"latest_checkpoint.pt",model,prior,optimizer,epsilon,100,history,records,device)
    # This equality is to this experiment's saved100-epoch tensors. The old
    # paper panel retained metrics only; never claim old weights were available.
    saved=torch.load(output/"final.pt",map_location="cpu",weights_only=False)
    assert all(torch.equal(v.cpu(),saved["model"][k]) for k,v in model.state_dict().items())
    assert all(torch.equal(v.cpu(),saved["prior"][k]) for k,v in prior.state_dict().items())
    save_json(output/"first100_replay.json",{"reference_kind":"this_run_saved_100epoch_checkpoint",
        "all_final_tensors_bitwise_match":True,"historical_final_weights_available":False,
        "historical_baseline_all_11_metrics_match":True if arm=="path_original" else None})
    result={"complete":True,"seed":seed,"arm":arm,"epochs":100,"initial":initial,"final":final,"history":history,
        "fixed_objective":history[-1]["fixed_objective"],"gradient_initial":gradient,
        "historical_baseline_all_11_metrics_match":True if arm=="path_original" else None,
        "convergence":{"plateau":False,"reason":"historical100epoch protocol; selected top3 have separate convergence panel"},
        "label_assisted_diagnostic":arm!="path_original","seconds":time.perf_counter()-start}
    save_json(output/"result.json",result);save_json(output/"epoch100.json",result)
    save_json(output/"batch_records100.json",records);save_json(output/"relations100.json",relations)
    save_json(output/"config.json",{"seed":seed,"arm":arm,"alpha":.1,"beta":0. if arm=="path_original" else .5,
        "temperature":.2,"projection_head":False,"initial_sha256":fingerprint(OUT/"initials"/f"seed{seed}.pt")})
    del model,prior,optimizer,network,views,saved
    gc.collect();torch.cuda.empty_cache() if device.type=="cuda" else None


def prepare_lr(seed,arm,target):
    if target<=1000:return
    path=folder(seed,arm)/"latest_checkpoint.pt"
    cp=torch.load(path,map_location="cpu",weights_only=False)
    if cp["epoch"]==target-500 and cp.get("extension_lr_stage")!=target:
        before=[g["lr"] for g in cp["optimizer"]["param_groups"]]
        for g in cp["optimizer"]["param_groups"]:g["lr"]*=.3
        cp["extension_lr_stage"]=target
        temp=path.with_suffix(".tmp");torch.save(cp,temp);temp.replace(path)
        save_json(path.parent/f"lr_stage{target}.json",{"before":before,"after":[g["lr"] for g in cp["optimizer"]["param_groups"]]})


def summarize(entries):
    return {r:{m:{"values":[e["final"][r][m] for e in entries],
        "mean":float(np.mean([e["final"][r][m] for e in entries])),
        "std":float(np.std([e["final"][r][m] for e in entries],ddof=1)) if len(entries)>1 else 0.}
        for m in ["acc","nmi","ari"]} for r in ["posterior_sampled_z","posterior_analytic"]}


def report(selected):
    summary={"original_seeds":SEEDS,"selected_historical_top3":selected,"full_original100":{},"budgets":{}}
    lines=["# 原0–9种子：直接融合μ/z配对对比","",
        "主面板沿用旧100轮协议，全部十种子均报告。另在看到任何新结果前，按旧路径ACC选择历史前三种子6/5/7，单独做三组共同预算的收敛检查。μ/z使用真实类别构造关系，属于标签辅助诊断。","",
        "## 完整十种子100轮","","| 方法 | 完成种子数 | 采样ACC% | 解析ACC% | NMI | ARI |","|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        entries=[short.read_json(folder(s,arm)/"epoch100.json") for s in SEEDS if (folder(s,arm)/"epoch100.json").exists()]
        if not entries:continue
        m=summarize(entries);summary["full_original100"][arm]={"seeds":[e["seed"] for e in entries],"metrics":m}
        a,b=m["posterior_sampled_z"],m["posterior_analytic"]
        lines.append(f"| {arm} | {len(entries)} | {100*a['acc']['mean']:.2f} ± {100*a['acc']['std']:.2f} | {100*b['acc']['mean']:.2f} | {a['nmi']['mean']:.4f} | {a['ari']['mean']:.4f} |")
    lines += ["","## 原种子逐项100轮ACC","","| 种子 | 历史路径 | 重跑路径 | μ | z | μ−路径(pp) | z−路径(pp) |","|---:|---:|---:|---:|---:|---:|---:|"]
    for s in SEEDS:
        values={a:short.read_json(folder(s,a)/"epoch100.json")["final"]["posterior_sampled_z"]["acc"] for a in ARMS if (folder(s,a)/"epoch100.json").exists()}
        h=old(s)["final"]["posterior_sampled_z"]["acc"]
        cells=[f"{100*values[a]:.2f}" if a in values else "—" for a in ARMS]
        diffs=[f"{100*(values[a]-values['path_original']):+.2f}" if a in values and 'path_original' in values else "—" for a in ARMS[1:]]
        lines.append(f"| {s} | {100*h:.2f} | {' | '.join(cells)} | {' | '.join(diffs)} |")
    for target in LONG_BUDGETS:
        panel={}
        for arm in ARMS:
            rr=[short.read_json(folder(s,arm)/f"epoch{target}.json") for s in selected if (folder(s,arm)/f"epoch{target}.json").exists()]
            if rr:panel[arm]={"completed_seeds":[r["seed"] for r in rr],"metrics":summarize(rr),"plateau_seeds":sum(r["convergence"]["plateau"] for r in rr)}
        summary["budgets"][str(target)]=panel
        if panel:
            lines += ["",f"## 历史高分子集{selected}，{target}轮（不能当作十种子总体）","","| 方法 | 完成种子数 | 采样ACC% | 解析ACC% | 平台数 |","|---|---:|---:|---:|---:|"]
            for arm,p in panel.items():
                a,b=p["metrics"]["posterior_sampled_z"],p["metrics"]["posterior_analytic"]
                lines.append(f"| {arm} | {len(p['completed_seeds'])} | {100*a['acc']['mean']:.2f} | {100*b['acc']['mean']:.2f} | {p['plateau_seeds']} |")
        if len(panel)==3 and all(len(p["completed_seeds"])==3 for p in panel.values()):
            panel["paired_effects_pp"]={}
            for a,b in [("fused_mu","path_original"),("fused_z","path_original"),("fused_z","fused_mu")]:
                d=[100*(x-y) for x,y in zip(panel[a]["metrics"]["posterior_sampled_z"]["acc"]["values"],panel[b]["metrics"]["posterior_sampled_z"]["acc"]["values"])]
                panel["paired_effects_pp"][f"{a}_minus_{b}"]=d
                lines += ["",f"- {a} − {b}: {', '.join(f'{x:+.2f}' for x in d)}；均值{np.mean(d):+.2f}pp。"]
    save_json(OUT/"summary.json",summary)
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def audit(selected,device,final_budget=None):
    from vade_hcl_mvc.evaluation import evaluate_labels
    protocol=short.read_json(OUT/"protocol.json")
    assert all(fingerprint(Path(p))==h for p,h in protocol["sources"].items())
    assert all(fingerprint(Path(p))==h for p,h in protocol["historical_sha256"].items())
    rows=[];paired=[]
    for seed in SEEDS:
        views,y=read_data("uci6",device)
        common=None
        for arm in ARMS:
            output=folder(seed,arm);r=short.read_json(output/"epoch100.json")
            model,prior,epsilon=create_models(seed,views,device)
            cp=torch.load(output/"final.pt",map_location="cpu",weights_only=False)
            model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"])
            actual=evaluate(model,prior,views,y,epsilon);assert actual==r["final"]
            if arm=="path_original":assert actual["posterior_sampled_z"]==old(seed)["final"]["posterior_sampled_z"]
            records=short.read_json(output/"batch_records100.json")
            if common is None:common=records
            else:assert records==common
            p=np.load(output/"predictions.npz")
            assert np.array_equal(p["labels"],y) and np.isfinite(p["r0"]).all()
            assert np.max(np.abs(p["r0"].sum(1)-1))<1e-9
            for key,readout in [("sampled","posterior_sampled_z"),("analytic","posterior_analytic")]:
                assert evaluate_labels(p[key],y)==actual[readout]
            rows.append({"seed":seed,"arm":arm,"epoch":100,"metrics":actual,"subgroups":short.read_json(output/"posthoc.json")["subgroups"]})
            del model,prior,cp
        paired.append({"seed":seed,"all100_orders_and_epsilon_match":True})
    if final_budget:
        for seed in selected:
            views,y=read_data("uci6",device);common=None
            labels=torch.as_tensor(y,dtype=torch.long,device=device)
            for arm in ARMS:
                output=folder(seed,arm);r=short.read_json(output/f"epoch{final_budget}.json")
                cp=torch.load(output/"latest_checkpoint.pt",map_location="cpu",weights_only=False)
                assert cp["epoch"]==final_budget
                if common is None:common=cp["records"]
                else:assert cp["records"]==common
                model,prior,epsilon=create_models(seed,views,device)
                model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"])
                actual=evaluate(model,prior,views,y,epsilon);assert actual==r["final"]
                assert long.fixed_objective(model,prior,views,labels,arm,seed,device)==r["fixed_objective"]
                rows.append({"seed":seed,"arm":arm,"epoch":final_budget,"metrics":actual,
                    "convergence":r["convergence"],"subgroups":short.read_json(output/f"epoch{final_budget}/posthoc.json")["subgroups"]})
                del model,prior,cp
    save_json(OUT/("FINAL_AUDIT.json" if final_budget else "AUDIT100.json"),{"passed":True,"rows":rows,
        "full_original100_models":30,"historical_ten_baseline_metrics_match":True,"paired100":paired,
        "final_budget":final_budget,"long_selected_seeds":selected,
        "long_all9_plateau":all(r["convergence"]["plateau"] for r in rows if r["epoch"]!=100) if final_budget else None})
    print({"audit_passed":True,"saved_models":len(rows),"final_budget":final_budget},flush=True)


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    ranking=historical_ranking();selected=ranking[:3]
    files=[Path(__file__),Path(short.__file__),Path(long.__file__),ROOT/"experiments/run_multiview_path_vade_paper.py",
        ROOT/"experiments/run_cross_view_contrastive_path_vade.py",ROOT/"experiments/run_local_consistency_path_vade.py",
        HCL_ROOT/"vade_hcl_mvc/models/multiview_vade.py",HCL_ROOT/"vade_hcl_mvc/models/deep_gmm_prior.py"]
    protocol={"original_seeds":SEEDS,"execution_order":ranking,"historical_top3":selected,
        "historical_top3_selection":"OLD baseline100 ACC descending, seed ascending ties; fixed before any new training",
        "arms":ARMS,"full_panel_epochs":100,"long_subset_budgets":LONG_BUDGETS,
        "long_common_stopping":"all9 predefined fixed-loss plateau; if any fails extend whole historical-top3 panel",
        "plateau":"last100, relative trend<=.5%,range<=2%,scale>=1; base/reconstruction/regularizer/contrast",
        "schedule":"original through100; hold to500; multiply.3 at501/1001/1501 and hold each stage",
        "beta":.5,"temperature":.2,"batch_size":200,"alpha":.1,
        "relations":"true-class different-ID SupCon; no projection; actual same z as reconstruction/prior in z arm",
        "labels_used_in_contrast_training":True,"unsupervised_claim":False,"new_weight_search":False,
        "seed_selection_bias_disclosed":True,"historical100_baseline_all_checkpoints_must_match":True,
        "historical_final_weights_available":False,"sources":{str(p):fingerprint(p) for p in files},
        "historical_sha256":{str(OLD/f"uci6_seed{s}.json"):fingerprint(OLD/f"uci6_seed{s}.json") for s in SEEDS},
        "data_sha256":fingerprint(HCL_ROOT/"data/handwritten.mat"),
        "pretrained_sha256":fingerprint(HCL_ROOT/"DMVCVAE-main/MVCVAE_pretrain/UCI6.h5")}
    p=OUT/"protocol.json"
    if p.exists() and short.read_json(p)!=protocol:raise RuntimeError("Protocol changed; preserve old files")
    save_json(p,protocol)
    for i,p in enumerate(files):
        q=OUT/"sources"/f"{i}_{p.name}";q.parent.mkdir(exist_ok=True);shutil.copy2(p,q)
    return ranking,selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=["all","100","long","audit"],default="all")
    args=parser.parse_args();torch.set_num_threads(4)
    ranking,selected=setup();device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    short.create_models=create_models;long.OUT=OUT
    if args.phase in ["all","100"]:
        for seed in ranking:
            prepare_initial(seed,device)
            for arm in ARMS:
                run100(seed,arm,device,selected);report(selected)
        audit(selected,device)
    if args.phase in ["all","long"]:
        assert short.read_json(OUT/"AUDIT100.json")["passed"]
        for target in LONG_BUDGETS:
            for seed in selected:
                for arm in ARMS:
                    prepare_lr(seed,arm,target)
                    long.run(seed,arm,target,device);report(selected)
            decisions=[short.read_json(folder(s,a)/f"epoch{target}.json")["convergence"]["plateau"] for s in selected for a in ARMS]
            if all(decisions):break
        save_json(OUT/"budget_decision.json",{"final_budget":target,"all9_plateau":all(decisions),
            "common_budget_for_all_arms":True,"extension":True,"selected_historical_seeds":selected,
            "selection_scope":"historical top3 only; full10 original100 panel reported separately"})
        report(selected);audit(selected,device,target)
    if args.phase=="audit":audit(selected,device,short.read_json(OUT/"budget_decision.json")["final_budget"])
    print({"status":"complete","phase":args.phase,"report":str(OUT/"REPORT.md")},flush=True)


if __name__=="__main__":main()

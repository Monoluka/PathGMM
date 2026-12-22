"""Unsupervised E/M with detached model posteriors and soft contrast targets.

E: analytic shared path posterior R, no gradients or true class labels.
M: fixed R in VaDE regularizer; fixed R_i dot R_j as SupCon weights.
True labels are restricted to evaluation and the user-requested budget check.
"""
from pathlib import Path
import gc
import hashlib
import json
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_fused_latent_original_seeds as reference
from experiments.run_cross_view_contrastive_path_vade import evaluate
from experiments.run_local_consistency_path_vade import gaussian_kl_matrix, save_json, fingerprint
from vade_hcl_mvc.evaluation import evaluate_labels

OUT = ROOT/"results/em_soft_contrastive_path_vade"
SEEDS = [6,5,7]
ARMS = ["em_only","em_soft_mu","em_soft_z"]
BATCH,ALPHA,BETA,TEMP = 200,.1,.5,.2


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def folder(seed,arm):
    return OUT/arm/f"seed{seed}"


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()


@torch.no_grad()
def e_step(model,prior,views):
    model.eval()
    mu,lv = reference.encode_all(model,views)
    distance = gaussian_kl_matrix(prior,mu,lv)
    r = (prior.log_path_probabilities[None]-distance).softmax(1).detach()
    assert not r.requires_grad and r.grad_fn is None
    assert torch.isfinite(r).all() and (r>=0).all()
    assert torch.allclose(r.sum(1),torch.ones(len(r),device=r.device,dtype=r.dtype),atol=1e-9)
    return r


def soft_contrast(representation,responsibilities):
    """No labels: normalized off-diagonal posterior-overlap targets."""
    assert not responsibilities.requires_grad
    h = F.normalize(representation,dim=1)
    logits = h@h.T/TEMP
    diagonal = torch.eye(len(h),device=h.device,dtype=torch.bool)
    weights = (responsibilities@responsibilities.T).to(logits.dtype).masked_fill(diagonal,0.).detach()
    mass = weights.sum(1)
    valid = mass>1e-12
    if not valid.any():
        return representation.sum()*0.,{"valid_anchors":0,"mean_target_mass":0.}
    targets = weights/mass.clamp_min(1e-12)[:,None]
    log_denominator = torch.logsumexp(logits.masked_fill(diagonal,-torch.inf),dim=1)
    # Self target is zero; use finite logits here to avoid 0 * -inf.
    loss = (log_denominator-(targets*logits).sum(1))[valid].mean()
    assert not targets.requires_grad
    return loss,{"valid_anchors":int(valid.sum()),"mean_target_mass":float(mass.mean()),
                 "mean_largest_target":float(targets.max(1).values.mean())}


def loss_terms(model,prior,batch,fixed_r,arm):
    assert not fixed_r.requires_grad and fixed_r.grad_fn is None
    _,_,_,mu,lv = model.encode(batch)
    noise = torch.randn_like(mu)
    z = mu+noise*(.5*lv).exp()
    rec = sum(F.mse_loss(d(z),x,reduction="none").sum(1).mean() for d,x in zip(model.decoders,batch))
    reg = prior.vae_regularizer(mu,lv,fixed_r)
    base = rec+ALPHA*reg
    source = None
    if arm=="em_only":
        contrast = base.new_zeros(());stats={"valid_anchors":0,"mean_target_mass":0.}
    else:
        source = mu if arm=="em_soft_mu" else z
        contrast,stats = soft_contrast(source,fixed_r)
    return base+BETA*contrast,base,contrast,rec,reg,{"noise":noise,"mu":mu,"lv":lv,
        "same_z_for_contrast_reconstruction_and_prior":source is z,**stats}


def gradient_check(model,prior,views,fixed_r,arm,seed,device):
    devices=[device.index or 0] if device.type=="cuda" else []
    with torch.random.fork_rng(devices=devices):
        gen=torch.Generator(device="cpu").manual_seed(seed+91001)
        ids=torch.randperm(len(fixed_r),generator=gen)[:BATCH].to(device)
        _,base,cl,_,_,ctx=loss_terms(model,prior,[v[ids] for v in views],fixed_r[ids],arm)
        p=list(model.encoders.parameters())+[model.view_logits]
        gb=torch.autograd.grad(base,p,retain_graph=True)
        if arm=="em_only":
            return {"contrast_active":False,"e_r_detached":True}
        gc=torch.autograd.grad(BETA*cl,p,retain_graph=True)
        gm,gl=torch.autograd.grad(cl,[ctx["mu"],ctx["lv"]],allow_unused=True)
        def norm(values):
            terms=[v.detach().double().square().sum() for v in values if v is not None]
            return float(torch.stack(terms).sum().sqrt()) if terms else 0.
        by_view=[];offset=0
        for encoder in model.encoders:
            n=len(list(encoder.parameters()));by_view.append(norm(gc[offset:offset+n]));offset+=n
        assert all(x>0 for x in by_view) and norm([gc[-1]])>0
        assert (gl is None)==(arm=="em_soft_mu")
        return {"contrast_active":True,"base_encoder_fusion_gradient_norm":norm(gb),
            "contrast_encoder_fusion_gradient_norm":norm(gc),"per_view_encoder_contrast_norm":by_view,
            "fusion_contrast_gradient_norm":norm([gc[-1]]),"contrast_to_mu_norm":norm([gm]),
            "contrast_to_logvar_norm":norm([gl]),"logvar_gradient_is_none":gl is None,
            "e_r_detached":True,"same_z_object":ctx["same_z_for_contrast_reconstruction_and_prior"]}


@torch.no_grad()
def fixed_objective(model,prior,views,arm,seed,device):
    """Fixed order/noise, with freshly inferred detached analytic R for evaluation."""
    r=e_step(model,prior,views)
    devices=[device.index or 0] if device.type=="cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+80001)
        gen=torch.Generator(device="cpu").manual_seed(seed+70001)
        order=torch.randperm(len(r),generator=gen).to(device)
        parts=[]
        for ids in order.split(BATCH):
            total,base,cl,rec,reg,_=loss_terms(model,prior,[v[ids] for v in views],r[ids],arm)
            parts.append(torch.stack([total,base,rec,reg,cl]))
        values=torch.stack(parts).mean(0).cpu().tolist()
    return dict(zip(["total","base","reconstruction","regularizer","contrastive"],values))


def save_checkpoint(path,model,prior,optimizer,epsilon,epoch,history,records,e_records,last_r,device):
    tmp=path.with_suffix(".tmp")
    torch.save({"model":model.state_dict(),"prior":prior.state_dict(),"optimizer":optimizer.state_dict(),
        "eval_epsilon":epsilon.cpu(),"epoch":epoch,"history":history,"records":records,"e_records":e_records,
        "last_train_r":last_r.cpu(),"cpu_rng":torch.get_rng_state(),
        "cuda_rng":torch.cuda.get_rng_state(device) if device.type=="cuda" else None},tmp)
    tmp.replace(path)


def run(seed,arm,target,device):
    output=folder(seed,arm);output.mkdir(parents=True,exist_ok=True)
    if (output/f"epoch{target}.json").exists() and read(output/f"epoch{target}.json")["complete"]:
        return
    # Truth is restricted to evaluate/save_predictions calls below.
    views,truth=reference.read_data("uci6",device)
    model,prior,epsilon=reference.create_models(seed,views,device)
    network=list(model.encoders.parameters())+list(model.decoders.parameters())+[model.view_logits]
    optimizer=torch.optim.Adam([{"params":network,"lr":1e-4},{"params":list(prior.parameters()),"lr":.002}],eps=1e-4)
    history,records,e_records=[],[],[]
    epoch_start=0;previous_r=None
    cp_path=output/"latest_checkpoint.pt"
    if cp_path.exists():
        cp=torch.load(cp_path,map_location="cpu",weights_only=False)
        model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"]);optimizer.load_state_dict(cp["optimizer"])
        epoch_start,history,records,e_records=cp["epoch"],cp["history"],cp["records"],cp["e_records"]
        previous_r=cp["last_train_r"].to(device)
        torch.set_rng_state(cp["cpu_rng"])
        if device.type=="cuda":torch.cuda.set_rng_state(cp["cuda_rng"],device)
        del cp
    else:
        initial_r=e_step(model,prior,views)
        save_json(output/"gradient_initial.json",gradient_check(model,prior,views,initial_r,arm,seed,device))
        initial=evaluate(model,prior,views,truth,epsilon)
        assert initial==read(reference.folder(seed,"path_original")/"epoch100.json")["initial"]
        save_json(output/"initial.json",initial)
    baseline=torch.load(reference.folder(seed,"path_original")/"latest_checkpoint.pt",map_location="cpu",weights_only=False)
    baseline_records=baseline["records"];del baseline
    start=time.perf_counter()
    for epoch in range(epoch_start+1,target+1):
        # E: all-data inference on frozen current theta/phi; no truth argument.
        r=e_step(model,prior,views)
        before_sha=tensor_sha(r)
        changed=None if previous_r is None else int((r.argmax(1)!=previous_r.argmax(1)).sum())
        e_records.append({"epoch":epoch,"r_sha256":before_sha,"r_requires_grad":r.requires_grad,
            "mean_entropy":float(-(r*r.clamp_min(1e-300).log()).sum(1).mean()),
            "mean_confidence":float(r.max(1).values.mean()),"argmax_changed_from_previous_E":changed,
            "cluster_mass":r.sum(0).cpu().tolist()})
        # M: train parameters for one epoch with the E targets held fixed.
        model.train();order=torch.randperm(len(r),device=device)
        order_sha=tensor_sha(order);noise_sha=hashlib.sha256();parts=[];valid=0;same_z=0
        for ids in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            total,base,cl,rec,reg,ctx=loss_terms(model,prior,[v[ids] for v in views],r[ids],arm)
            assert torch.isfinite(total)
            noise_sha.update(ctx["noise"].detach().cpu().numpy().tobytes())
            valid+=ctx["valid_anchors"];same_z+=int(ctx["same_z_for_contrast_reconstruction_and_prior"])
            total.backward()
            torch.nn.utils.clip_grad_norm_(network,100.)
            torch.nn.utils.clip_grad_norm_(prior.parameters(),100.)
            optimizer.step()
            parts.append(torch.stack([total.detach(),rec.detach(),reg.detach(),cl.detach()]))
        assert not r.requires_grad and r.grad is None and tensor_sha(r)==before_sha
        e_records[-1].update({"r_unchanged_through_M":True,"valid_contrast_anchors":valid,"same_z_object_batches":same_z})
        record={"epoch":epoch,"order_sha256":order_sha,"all_training_epsilon_sha256":noise_sha.hexdigest()}
        assert record==baseline_records[epoch-1],(seed,arm,epoch,"paired_train_rng")
        records.append(record)
        if epoch<=100 and epoch%10==0:
            for group in optimizer.param_groups:group["lr"]*=.9
        if epoch==1 or epoch%10==0:
            current=evaluate(model,prior,views,truth,epsilon)
            objective=fixed_objective(model,prior,views,arm,seed,device)
            values=torch.stack(parts).mean(0).cpu().tolist()
            history.append({"epoch":epoch,"training_total":values[0],"training_reconstruction":values[1],
                "training_regularizer":values[2],"training_contrastive":values[3],
                "fixed_objective":objective,"learning_rates":[g["lr"] for g in optimizer.param_groups],**current})
            save_json(output/"progress.json",{"seed":seed,"arm":arm,"epoch":epoch,"target":target,"history":history})
            if epoch==1 or epoch%50==0:
                print({"seed":seed,"arm":arm,"epoch":epoch,"target":target,
                    "sampled_ACC":current["posterior_sampled_z"]["acc"],"analytic_ACC":current["posterior_analytic"]["acc"],
                    "seconds":round(time.perf_counter()-start,1)},flush=True)
        if epoch%100==0:
            save_checkpoint(cp_path,model,prior,optimizer,epsilon,epoch,history,records,e_records,r,device)
            torch.save({"model":model.state_dict(),"prior":prior.state_dict(),"eval_epsilon":epsilon.cpu(),
                "last_train_r":r.cpu()},output/f"final{epoch}.pt")
            reference.short.save_predictions(output/f"epoch{epoch}",model,prior,views,truth,epsilon)
            final_r=e_step(model,prior,views)
            save_json(output/f"epoch{epoch}.json",{"complete":True,"seed":seed,"arm":arm,"epochs":epoch,
                "true_labels_in_E_or_M":False,"final":current,"fixed_objective":objective,"history":list(history),
                "convergence":reference.long.convergence(history,arm if arm!="em_only" else "path_original",epoch),
                "gradient_final":gradient_check(model,prior,views,final_r,arm,seed,device)})
            report()
        previous_r=r
    save_json(output/"batch_records.json",records);save_json(output/"e_records.json",e_records)
    del model,prior,optimizer,network,views,previous_r,r
    gc.collect();torch.cuda.empty_cache() if device.type=="cuda" else None


def report():
    names={"joint_original":"原联合VaDE基线","em_only":"纯E/M，无对比","em_soft_mu":"E/M+软关系μ对比","em_soft_z":"E/M+软关系z对比"}
    summary={"seeds":SEEDS,"true_labels_in_training":False,"budgets":{}}
    lines=["# 无监督E/M：固定模型后验指导μ/z软对比", "",
        "E步固定模型，计算全数据解析GMM后验R=softmax(logπ−KL(q(z|x)||path_c))。M步固定R，正例软权重为R_i·R_j（排除自身），行归一化后计算加权SupCon。低重叠样本在分母中起候选负例作用；没有读取真实类别构造关系，也没有将argmax结果宣称为实际同类。", "",
        "每个样本一个融合表示，无投影头。μ组用融合均值；z组与重构和先验共用同一次采样z。M目标=重构+0.1×固定R的VaDE正则+0.5×软对比，温度0.2，batch200。纯E/M对照使用相同固定R流程，去掉对比项。", "",
        "种子6/5/7是之前根据历史标签ACC选出的高分子集；本次训练函数不接收真实类别，但评价和用户指定的预算停止判断使用真实标签。训练无监督不等于全流程标签不可见，也不是独立测试集结果。固定100/200轮，若两个对比组的均值200均不超过100则停止200，否则各组共同到300后结束。", ""]
    for target in [100,200,300]:
        panel={}
        for arm in ARMS:
            rows=[read(folder(s,arm)/f"epoch{target}.json") for s in SEEDS if (folder(s,arm)/f"epoch{target}.json").exists()]
            if rows:panel[arm]={"seeds":[r["seed"] for r in rows],"metrics":reference.summarize(rows)}
        if not panel:continue
        summary["budgets"][str(target)]=panel
        lines += [f"## {target}轮", "", "| 方法 | 完成种子数 | 采样ACC% | 解析ACC% | NMI | ARI |", "|---|---:|---:|---:|---:|---:|"]
        orig=[{"final":next(h for h in read(reference.folder(s,"path_original")/"epoch500.json")["history"] if h["epoch"]==target)} for s in SEEDS]
        original=reference.summarize(orig);panel["joint_original"]={"seeds":SEEDS,"metrics":original}
        for arm in ["joint_original"]+ARMS:
            if arm not in panel:continue
            p=panel[arm];a,b=p["metrics"]["posterior_sampled_z"],p["metrics"]["posterior_analytic"]
            lines.append(f"| {names[arm]} | {len(p['seeds'])} | {100*a['acc']['mean']:.3f} ± {100*a['acc']['std']:.3f} | {100*b['acc']['mean']:.3f} | {a['nmi']['mean']:.4f} | {a['ari']['mean']:.4f} |")
        if all(a in panel and len(panel[a]["seeds"])==3 for a in ARMS):
            effects={a:[100*(x-y) for x,y in zip(panel[a]["metrics"]["posterior_sampled_z"]["acc"]["values"],panel["em_only"]["metrics"]["posterior_sampled_z"]["acc"]["values"])] for a in ARMS[1:]}
            panel["paired_effects_pp"]=effects
            lines += ["", "| 种子 | 纯E/M% | μ对比% | z对比% | μ−纯E/M(pp) | z−纯E/M(pp) |", "|---:|---:|---:|---:|---:|---:|"]
            for i,s in enumerate(SEEDS):
                v=[100*panel[a]["metrics"]["posterior_sampled_z"]["acc"]["values"][i] for a in ARMS]
                lines.append(f"| {s} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {v[1]-v[0]:+.2f} | {v[2]-v[0]:+.2f} |")
        lines += [""]
    if (OUT/"budget_decision.json").exists():
        decision=read(OUT/"budget_decision.json");summary["decision"]=decision
        target=decision["final_epoch"]
        lines += ["## 停止与最高成绩", "", f"共同终点{target}轮。停止依据用户的评估ACC要求，未按每个种子的最好轮次分别截断。", ""]
        for arm in ARMS:
            rows=[read(folder(s,arm)/f"epoch{target}.json") for s in SEEDS]
            best=max((r["final"]["posterior_sampled_z"]["acc"],r["seed"]) for r in rows)
            peak=max((h["posterior_sampled_z"]["acc"],r["seed"],h["epoch"]) for r in rows for h in r["history"])
            summary.setdefault("best",{})[arm]={"final_acc":best[0],"final_seed":best[1],"peak_acc":peak[0],"peak_seed":peak[1],"one_peak_epoch":peak[2]}
            lines.append(f"- {names[arm]}：终点单次最高{100*best[0]:.2f}%（种子{best[1]}），过程最高{100*peak[0]:.2f}%（种子{peak[1]}，其中一轮{peak[2]}）。")
    lines += ["", "## 实现边界", "",
        "这是带软对比项的E/M交替优化；E只计算模型后验，M在固定R下做一个完整数据遍历。附加对比项未纳入E的精确后验求解，不能据此声称标准EM单调性保证。没有邻居oracle过滤、真实类别正例、人工类别映射参与训练。", "",
        "E概率每轮刷新，M内保持不变并停止梯度。实际训练排列和epsilon逐轮与历史同种子基线配对；梯度检查验证对比项进入各编码器和融合权重。所有真实标签操作限于评价、事后诊断及已披露的实验选择。"]
    save_json(OUT/"summary.json",summary)
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def audit(device,target):
    protocol=read(OUT/"protocol.json")
    for p,h in protocol["sources"].items():assert fingerprint(Path(p))==h
    for p,h in protocol["initial_sha256"].items():assert fingerprint(Path(p))==h
    assert fingerprint(reference.HCL_ROOT/"data/handwritten.mat")==protocol["data_sha256"]
    rows=[]
    for seed in SEEDS:
        views,truth=reference.read_data("uci6",device)
        common=None
        for arm in ARMS:
            output=folder(seed,arm)
            records=read(output/"batch_records.json")
            if common is None:common=records
            else:assert common==records
            e_records=read(output/"e_records.json")
            assert len(e_records)==target and all(r["r_unchanged_through_M"] and not r["r_requires_grad"] for r in e_records)
            for epoch in [100,200,300]:
                if epoch>target:break
                model,prior,epsilon=reference.create_models(seed,views,device)
                cp=torch.load(output/f"final{epoch}.pt",map_location="cpu",weights_only=False)
                model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"])
                assert tensor_sha(cp["last_train_r"])==e_records[epoch-1]["r_sha256"]
                actual=evaluate(model,prior,views,truth,epsilon)
                result=read(output/f"epoch{epoch}.json")
                assert actual==result["final"]
                assert fixed_objective(model,prior,views,arm,seed,device)==result["fixed_objective"]
                data=np.load(output/f"epoch{epoch}/predictions.npz")
                assert np.array_equal(data["labels"],truth) and np.array_equal(data["sample_ids"],np.arange(len(truth)))
                for key,mode in [("sampled","posterior_sampled_z"),("analytic","posterior_analytic")]:assert evaluate_labels(data[key],truth)==actual[mode]
                rows.append({"seed":seed,"arm":arm,"epoch":epoch,"metrics":actual,"convergence":result["convergence"],
                    "subgroups":read(output/f"epoch{epoch}/posthoc.json")["subgroups"]})
                del model,prior,cp
    save_json(OUT/"FINAL_AUDIT.json",{"passed":True,"models_recomputed":len(rows),"final_epoch":target,
        "all_training_orders_and_epsilon_paired":True,"all_E_targets_detached_and_unchanged_during_M":True,
        "no_true_labels_in_E_M_signatures":True,"rows":rows})
    print({"audit_passed":True,"saved_models":len(rows),"final_epoch":target},flush=True)


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(reference.__file__),Path(reference.short.__file__),Path(reference.long.__file__),
        ROOT/"experiments/run_local_consistency_path_vade.py",ROOT/"experiments/run_cross_view_contrastive_path_vade.py",
        reference.HCL_ROOT/"vade_hcl_mvc/models/multiview_vade.py",reference.HCL_ROOT/"vade_hcl_mvc/models/deep_gmm_prior.py"]
    protocol={"seeds":SEEDS,"arms":ARMS,"reported_epochs":[100,200,300],"batch":BATCH,"alpha":ALPHA,"beta":BETA,"temperature":TEMP,
        "E":"fresh detached analytic model posterior every epoch, no teacher/graph/oracle labels",
        "M":"hold E R fixed for full epoch, original VaDE regularizer with external R plus softSupCon",
        "pair_weights":"offdiagonal R_i dot R_j, normalized by anchor target mass; no true labels, no hard threshold",
        "representations":"one fused mu or actual same reconstruction/prior z per sample; no projection head",
        "true_labels_in_E_or_M":False,"labels_for_evaluation_and_budget_stop":True,
        "seed_selection":"previously chosen historical high-score6/5/7; label-based seed selection disclosed",
        "schedule":"original Adam,*.9 each10 through100; hold100 end rates to300",
        "stopping":"minimum200; if neither contrast mean200 exceeds mean100, stop200; otherwise all9 to300 and stop",
        "sources":{str(p):fingerprint(p) for p in files},
        "initial_sha256":{str(reference.OUT/"initials"/f"seed{s}.pt"):fingerprint(reference.OUT/"initials"/f"seed{s}.pt") for s in SEEDS},
        "data_sha256":fingerprint(reference.HCL_ROOT/"data/handwritten.mat")}
    p=OUT/"protocol.json"
    if p.exists():assert read(p)==protocol,"Frozen protocol changed"
    else:save_json(p,protocol)
    for i,p in enumerate(files):
        q=OUT/"sources"/f"{i}_{p.name}";q.parent.mkdir(exist_ok=True);shutil.copy2(p,q)


def main():
    torch.set_num_threads(4);setup()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for target in [200,300]:
        for seed in SEEDS:
            for arm in ARMS:run(seed,arm,target,device)
        improved=[]
        for arm in ARMS[1:]:
            means={b:float(np.mean([read(folder(s,arm)/f"epoch{b}.json")["final"]["posterior_sampled_z"]["acc"] for s in SEEDS])) for b in [100,target]}
            improved.append(means[target]>means[100]+1e-12)
        if target==200 and not any(improved):break
    save_json(OUT/"budget_decision.json",{"final_epoch":target,"any_contrast_improved_vs100":any(improved),
        "all9_same_budget":True,"labels_used_for_budget_check_only":True,"maximum300":True})
    audit(device,target);report()
    print({"status":"complete","final_epoch":target,"report":str(OUT/"REPORT.md")},flush=True)


if __name__=="__main__":main()

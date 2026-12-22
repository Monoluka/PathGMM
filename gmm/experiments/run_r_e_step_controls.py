"""Fixed-model E-only controls. Fit process loads X and frozen P, never Y.

Compare positive strength, global anchor reduction, and fixed donor guidance.
No model parameters are updated; labels enter only a separate report phase.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys
import time

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_r_constrained_em_v2 as old
from experiments.measure_r_corrective_connections import alignment
e=old.exp
OUT=ROOT/"results/r_e_step_controls"
SEEDS=[6,5,7]
STAGES=[0,100,200]
PROFILES=list(e.PROFILES)
VARIANTS={"original":{"kind":"symmetric","positive":1.,"negative":1.,"anchor":1.}}
for strength in [2.,5.,10.]:
    VARIANTS[f"positive{strength:g}"]={"kind":"symmetric","positive":strength,"negative":1.,"anchor":1.}
for anchor in [.5,.2,.1]:
    VARIANTS[f"anchor{anchor:g}"]={"kind":"symmetric","positive":1.,"negative":1.,"anchor":anchor}
for confidence in [.9,.95,.99]:
    for kind in ["directed_l2","directed_kl"]:
        VARIANTS[f"{kind}_{confidence:g}"]={"kind":kind,"positive":1.,"negative":1.,"anchor":1.,"confidence":confidence}
VARIANTS["matched_symmetric_0.95"]={"kind":"matched_symmetric","positive":1.,"negative":1.,"anchor":1.,"confidence":.95}


def read(path):return json.loads(path.read_text(encoding="utf-8"))
def save(path,value):e.save(path,value)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def folder(seed,stage,profile):return OUT/f"seed{seed}"/f"stage{stage}"/profile


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    previous=read(ROOT/"results/r_constrained_em_v2/protocol.json")
    files=[Path(__file__),Path(old.__file__),Path(old.solver.__file__),
           ROOT/"experiments/measure_r_corrective_connections.py"]
    model_paths=[e.ref.OUT/"initials"/f"seed{s}.pt" for s in SEEDS]
    model_paths += [e.base.OUT/"em_only"/f"seed{s}"/f"final{stage}.pt" for s in SEEDS for stage in [100,200]]
    protocol={"seeds":SEEDS,"fixed_model_stages":STAGES,"profiles":e.PROFILES,"variants":VARIANTS,
        "models":"same archived pure EM model for every variant at each seed/stage; no intervention-trained model selection",
        "no_model_parameter_updates":True,"true_labels_in_prepare_or_fit":False,
        "negative_pairs":"same frozen model-based negative pairs for all variants within a context",
        "global_anchor_equivalence":"anchor a with positive=negative=1 is identical to anchor1 with positive=negative=1/a; not an independent mechanism",
        "donor":"confidence>=threshold and >=5/6 leave-one-view-out agreement; no true-label filter; recipient need not have low confidence or same argmax",
        "directed_l2":"sum normalized directed weight*||R_recipient-P_donor||^2; donor P frozen",
        "directed_kl":"sum normalized directed weight*KL(P_donor||R_recipient); donor P frozen",
        "matched_symmetric":"same eligible directed edges and weights as directed_l2_0.95, replace frozen P_donor by variable R_donor",
        "normalization":"all positive or directed edge weights sum1; negative edges sum1 separately; anchor is mean KL",
        "solver":"quadratic: sparse KL mirror, residual<=1e-5 max10000; donor KL: scipy L-BFGS analytic logit gradients, max2000, gradient checks plus extended check if needed",
        "selection":"all settings prespecified before new label reporting; exploratory same-dataset comparisons; seed subset historically label-selected",
        "sources":{**previous["sources"],**{str(p):digest(p) for p in files}},
        "model_sha256":{str(p):digest(p) for p in model_paths},"data_sha256":previous["data_sha256"]}
    p=OUT/"protocol.json"
    if p.exists():assert read(p)==protocol,"Frozen protocol changed"
    else:
        save(p,protocol)
        for i,path in enumerate(files):
            dest=OUT/"sources"/f"{i}_{path.name}";dest.parent.mkdir(exist_ok=True);shutil.copy2(path,dest)


def pair_arrays(trace,name):return tuple(np.asarray(trace[f"{name}_{k}"]) for k in ["src","dst","weight"])


def adjacency(pair,n):
    a,b,w=pair;w=w/w.sum() if len(w) else w
    return sparse.csr_matrix((np.r_[w,w],(np.r_[a,b],np.r_[b,a])),shape=(n,n))


def directed_edges(logp,agreement,pair,confidence):
    p=np.exp(logp);a,b,w=pair
    reliable=(p.max(1)>=confidence)&(agreement>=5)
    receiver=np.r_[a[reliable[b]],b[reliable[a]]]
    donor=np.r_[b[reliable[b]],a[reliable[a]]]
    weight=np.r_[w[reliable[b]],w[reliable[a]]]
    return receiver,donor,weight


def components(logp,pos,neg,agreement,config):
    n,k=logp.shape;kind=config["kind"];p=np.exp(logp)
    selected=pos
    if kind in ["directed_l2","directed_kl","matched_symmetric"]:
        selected=directed_edges(logp,agreement,pos,config["confidence"])
    a,b,w=selected;w=w/w.sum() if len(w) else w
    neg_matrix=adjacency(neg,n)*config["negative"]
    linear=np.zeros_like(logp);constant=0.;target=None
    if kind in ["symmetric","matched_symmetric"]:
        adj=adjacency(selected,n)
        lap=sparse.diags(np.asarray(adj.sum(1)).ravel())-adj
        matrix=2*config["positive"]*lap+neg_matrix
    else:
        directed=sparse.csr_matrix((w,(a,b)),shape=(n,n))
        mass=np.asarray(directed.sum(1)).ravel()
        target=directed@p
        if kind=="directed_l2":
            matrix=2*config["positive"]*sparse.diags(mass)+neg_matrix
            linear=-2*config["positive"]*target
            constant=float(config["positive"]*np.sum(w*np.sum(p[b]**2,axis=1)))
        else:
            matrix=neg_matrix
            constant=float(config["positive"]*np.sum(w*np.sum(p[b]*logp[b],axis=1)))
    meta={"edge_count":len(a),"directed":kind in ["directed_l2","directed_kl"],
          "recipients":int(len(np.unique(a))) if kind.startswith("directed") else int(len(np.unique(np.r_[a,b]))),
          "donor_count":int(len(np.unique(b))) if kind.startswith("directed") else None}
    return matrix.tocsr(),linear,constant,target,selected,meta


def quadratic_solve(logp,matrix,linear,constant,anchor,max_steps=10000,tolerance=1e-5):
    n=len(logp);logr=logp.copy();r=np.exp(logr);original=r.copy()
    def terms(ll,rr,br):
        kl=float(np.sum(rr*(ll-logp))/n)
        relation=float(.5*np.sum(rr*br)+np.sum(linear*rr)+constant)
        return anchor*kl+relation,kl,relation
    br=matrix@r;before=terms(logr,r,br)[0];value=before;eta=1.;evaluations=1;it=0
    for iteration in range(max_steps):
        proposal=logp-n*(br+linear)/anchor
        fixed=np.exp(proposal-logsumexp(proposal,axis=1,keepdims=True))
        residual=float(np.max(np.abs(fixed-r)))
        if residual<tolerance:break
        for _ in range(40):
            trial=(logr+eta*anchor*proposal)/(1+eta*anchor)
            trial-=logsumexp(trial,axis=1,keepdims=True)
            rr=np.exp(trial);bb=matrix@rr
            vv=terms(trial,rr,bb)[0];evaluations+=1
            if vv<=value+1e-14:break
            eta*=.5
        else:break
        logr,r,br,value=trial,rr,bb,vv;it=iteration+1;eta=min(eta*1.1,1.)
    target=logp-n*(br+linear)/anchor
    residual=float(np.max(np.abs(np.exp(target-logsumexp(target,axis=1,keepdims=True))-r)))
    after,kl,relation=terms(logr,r,br)
    assert np.isfinite(r).all() and after<=before+1e-9 and np.max(abs(r.sum(1)-1))<1e-10
    return r,{"objective_before":before,"objective_after":after,"anchor_kl":kl,"relation":relation,
        "iterations":it,"evaluations":evaluations,"residual":residual,"converged":residual<tolerance,
        "argmax_changes":int((r.argmax(1)!=original.argmax(1)).sum()),
        "mean_l1_change":float(np.mean(abs(r-original).sum(1)))}


def teacher_objective(flat,logp,matrix,constant,target,anchor,positive):
    n,k=logp.shape;mass=target.sum(1,keepdims=True)
    logits=flat.reshape(n,k)
    logr=logits-logsumexp(logits,axis=1,keepdims=True);r=np.exp(logr)
    br=matrix@r
    kl=np.sum(r*(logr-logp))/n
    relation=.5*np.sum(r*br)+constant-positive*np.sum(target*logr)
    value=anchor*kl+relation
    g=anchor/n*r*((logr-logp)-np.sum(r*(logr-logp),axis=1,keepdims=True))
    g+=r*(br-np.sum(r*br,axis=1,keepdims=True))
    g+=positive*(mass*r-target)
    return float(n*value),(n*g).ravel()


def teacher_kl_solve(logp,matrix,constant,target,anchor,positive,max_steps=2000,initial=None):
    n,k=logp.shape
    def fun(flat):return teacher_objective(flat,logp,matrix,constant,target,anchor,positive)
    start=logp.copy() if initial is None else np.log(np.maximum(initial,1e-300))
    before=fun(logp.ravel())[0]/n
    solved=minimize(fun,start.ravel(),method="L-BFGS-B",jac=True,
        options={"maxiter":max_steps,"maxls":40,"ftol":1e-14,"gtol":1e-7,"maxcor":15})
    logr=solved.x.reshape(n,k);logr-=logsumexp(logr,axis=1,keepdims=True);r=np.exp(logr)
    after,gradient=fun(logr.ravel());after/=n
    assert np.isfinite(r).all() and after<=before+1e-9
    return r,{"objective_before":before,"objective_after":after,"iterations":int(solved.nit),
        "evaluations":int(solved.nfev),"max_scaled_logit_gradient":float(abs(gradient).max()),
        "converged":bool(solved.success),"message":str(solved.message),
        "argmax_changes":int((r.argmax(1)!=logp.argmax(1)).sum()),
        "mean_l1_change":float(np.mean(abs(r-np.exp(logp)).sum(1)))}


def solve(trace,config,extended=False):
    logp=trace["logp"];pos=pair_arrays(trace,"pos");neg=pair_arrays(trace,"neg")
    matrix,linear,constant,target,selected,meta=components(logp,pos,neg,trace["agreement"],config)
    started=time.perf_counter()
    if config["kind"]=="directed_kl":
        r,stats=teacher_kl_solve(logp,matrix,constant,target,config["anchor"],config["positive"],max_steps=8000 if extended else 2000)
    else:
        r,stats=quadratic_solve(logp,matrix,linear,constant,config["anchor"],max_steps=40000 if extended else 10000,tolerance=1e-6 if extended else 1e-5)
    stats.update({"seconds":time.perf_counter()-started,"pairs":meta})
    return r,stats,selected


def prepare(device):
    old.configure();views=e.features_only(device)
    for seed in SEEDS:
        model,prior,_=e.ref.create_models(seed,views,device)
        g=e.load_geometry(seed,model,views)
        near=torch.as_tensor(g["near"],device=device)
        priority=e.negative_priority(len(views[0]),seed,device)
        for stage in STAGES:
            if stage:
                state=torch.load(e.base.folder(seed,"em_only")/f"final{stage}.pt",map_location="cpu",weights_only=False)
                model.load_state_dict(state["model"]);prior.load_state_dict(state["prior"]);del state
            state_sha=e.model_sha(model,prior)
            logp,agreement,_,_,_=e.posterior(model,prior,views)
            assert e.model_sha(model,prior)==state_sha
            for profile,config in e.PROFILES.items():
                out=folder(seed,stage,profile);out.mkdir(parents=True,exist_ok=True)
                if (out/"input.npz").exists():continue
                pos=e.positive_pairs(g,config,device)
                neg=e.negative_pairs(logp,agreement,near,priority,config["negative_confidence"])
                np.savez_compressed(out/"input.npz",logp=logp.cpu().numpy(),agreement=agreement.cpu().numpy(),
                    **{f"{name}_{key}":x.cpu().numpy() for name,pair in [("pos",pos),("neg",neg)] for key,x in zip(["src","dst","weight"],pair)})
                save(out/"input.json",{"seed":seed,"stage":stage,"profile":profile,"model_unchanged":True,
                    "model_sha256":state_sha,"input_sha256":digest(out/"input.npz")})
            print({"prepared_seed":seed,"stage":stage},flush=True)


def preflight():
    rng=np.random.default_rng(503)
    logp=rng.normal(size=(7,3));logp-=logsumexp(logp,axis=1,keepdims=True)
    pos=(np.array([0,1,2,3]),np.array([1,2,3,4]),np.array([.5,.8,.7,.9]))
    neg=(np.array([0,1,2]),np.array([5,6,6]),np.ones(3))
    trace={"logp":logp,"agreement":np.full(7,6)}
    for name,pair in [("pos",pos),("neg",neg)]:
        trace.update({f"{name}_{key}":x for key,x in zip(["src","dst","weight"],pair)})
    # Exact objective equivalence when anchor is globally rescaled.
    one={"kind":"symmetric","positive":1.,"negative":1.,"anchor":.5}
    two={"kind":"symmetric","positive":2.,"negative":2.,"anchor":1.}
    r1,_,_=solve(trace,one);r2,_,_=solve(trace,two)
    assert np.max(abs(r1-r2))<3e-5
    checks=[]
    for config in [VARIANTS["original"],VARIANTS["directed_l2_0.9"],VARIANTS["directed_kl_0.9"]]:
        # Loosen only the synthetic donor threshold so the fixture has donors.
        config=dict(config);config["confidence"]=.3
        matrix,linear,constant,target,selected,_=components(logp,pos,neg,trace["agreement"],config)
        r=np.exp(logp);a,b,w=selected;w=w/w.sum()
        aa,bb,ww=neg;ww=ww/ww.sum()
        negative=float(np.sum(ww*np.sum(r[aa]*r[bb],axis=1)))
        if config["kind"]=="directed_kl":
            actual=float(.5*np.sum(r*(matrix@r))+constant-np.sum(target*logp))
            expected=negative+float(np.sum(w*np.sum(r[b]*(logp[b]-logp[a]),axis=1)))
            probe=(logp+rng.normal(size=logp.shape)*.2).ravel()
            _,grad=teacher_objective(probe,logp,matrix,constant,target,1.,1.)
            errors=[]
            for coordinate in [0,2,5,10,17]:
                plus=probe.copy();minus=probe.copy();plus[coordinate]+=1e-6;minus[coordinate]-=1e-6
                numerical=(teacher_objective(plus,logp,matrix,constant,target,1.,1.)[0]-teacher_objective(minus,logp,matrix,constant,target,1.,1.)[0])/2e-6
                errors.append(abs(numerical-grad[coordinate]))
            assert max(errors)<1e-6
        else:
            actual=float(.5*np.sum(r*(matrix@r))+np.sum(linear*r)+constant)
            expected=negative+float(np.sum(w*np.sum((r[a]-r[b])**2,axis=1)))
        assert abs(actual-expected)<1e-12
        checks.append({"kind":config["kind"],"objective_identity_error":abs(actual-expected)})
    save(OUT/"PREFLIGHT.json",{"passed":True,"global_anchor_equivalence_max_difference":float(np.max(abs(r1-r2))),"objective_checks":checks})


def fit():
    preflight()
    for seed in SEEDS:
        for stage in STAGES:
            for profile in PROFILES:
                out=folder(seed,stage,profile)
                info=read(out/"input.json");assert digest(out/"input.npz")==info["input_sha256"]
                with np.load(out/"input.npz") as source:trace={key:source[key] for key in source.files}
                for name,config in VARIANTS.items():
                    if (out/f"{name}.json").exists():continue
                    r,stats,selected=solve(trace,config)
                    np.savez_compressed(out/f"{name}.npz",r=r,
                        **{f"selected_{key}":x for key,x in zip(["recipient","donor","weight"],selected)})
                    save(out/f"{name}.json",{"complete":True,"seed":seed,"stage":stage,"profile":profile,"variant":name,
                        "stats":stats,"input_sha256":info["input_sha256"],"output_sha256":digest(out/f"{name}.npz")})
                print({"fitted_seed":seed,"stage":stage,"profile":profile,"variants":len(VARIANTS)},flush=True)
    print({"fit_complete":True,"labels_not_loaded":True},flush=True)


def diagnose(logp,r,selected,truth,directed):
    pred=logp.argmax(1);after_pred=r.argmax(1);k=logp.shape[1]
    mapping=alignment(pred,truth,k)
    correct=mapping[pred]==truth;after=mapping[after_pred]==truth
    fixed=~correct&after;new=correct&~after
    a,b,w=selected;same=truth[a]==truth[b]
    if directed:
        bridge=same&~correct[a]&correct[b];recipients=np.unique(a[bridge])
    else:
        bridge=same&(correct[a]!=correct[b]);recipients=np.unique(np.where(correct[a[bridge]],b[bridge],a[bridge]))
    inv=np.full(int(truth.max())+1,-1,dtype=int)
    for c,label in enumerate(mapping):
        if label>=0:inv[label]=c
    delta=r[np.arange(len(r)),inv[truth]]-np.exp(logp[np.arange(len(r)),inv[truth]])
    return {"raw_errors":int((~correct).sum()),"corrected":int(fixed.sum()),"new_errors":int(new.sum()),
        "net_corrected":int(fixed.sum()-new.sum()),"acc":float(after.mean()),
        "selected_edges":len(a),"edge_precision":float(same.mean()) if len(a) else None,
        "bridge_edges":int(bridge.sum()),"bridge_error_coverage":len(recipients)/int((~correct).sum()),
        "bridge_covered_errors":len(recipients),"bridge_covered_corrected":int(fixed[recipients].sum()),
        "bridge_true_probability_mean_change":float(delta[recipients].mean()) if len(recipients) else None}


def report():
    protocol=read(OUT/"protocol.json")
    for path,sha in {**protocol["sources"],**protocol["model_sha256"]}.items():assert digest(Path(path))==sha
    _,truth=e.ref.read_data("uci6",torch.device("cpu"))
    rows=[]
    for seed in SEEDS:
        for stage in STAGES:
            for profile in PROFILES:
                out=folder(seed,stage,profile)
                with np.load(out/"input.npz") as trace:logp=trace["logp"]
                for name,config in VARIANTS.items():
                    meta=read(out/f"{name}.json");assert digest(out/f"{name}.npz")==meta["output_sha256"]
                    with np.load(out/f"{name}.npz") as result:
                        selected=tuple(result[f"selected_{key}"] for key in ["recipient","donor","weight"])
                        d=diagnose(logp,result["r"],selected,truth,config["kind"].startswith("directed"))
                    rows.append({"seed":seed,"stage":stage,"profile":profile,"variant":name,"stats":meta["stats"],**d})
    panels={}
    for stage in STAGES:
        panel={};panels[str(stage)]=panel
        for profile in PROFILES:
            panel[profile]={}
            for name in VARIANTS:
                group=[x for x in rows if x["stage"]==stage and x["profile"]==profile and x["variant"]==name]
                item={key:sum(x[key] for x in group) for key in ["raw_errors","corrected","new_errors","net_corrected","bridge_covered_errors","bridge_covered_corrected"]}
                item.update({"mean_acc":float(np.mean([x["acc"] for x in group])),
                    "per_seed_net":[x["net_corrected"] for x in group],"per_seed_new_errors":[x["new_errors"] for x in group],
                    "bridge_error_coverage":item["bridge_covered_errors"]/item["raw_errors"],
                    "mean_edge_precision":float(np.mean([x["edge_precision"] for x in group if x["edge_precision"] is not None])),
                    "unconverged":sum(not x["stats"]["converged"] for x in group)})
                panel[profile][name]=item
    summary={"posthoc_only":True,"rows":rows,"panels":panels,"full_M_training_performed":False}
    save(OUT/"summary.json",summary)
    names={"loose":"宽松","medium":"中等","strict":"严格"}
    lines=["# 固定模型：E步约束强度与单向指导对照", "",
        "每个种子与阶段的全部变体使用同一个归档纯E/M模型、原始P、正例图和负例集合。模型参数不更新；训练标签未进入准备或求解过程，类别仅在本报告中用于事后评价。数值是修正R的表现，不是完成M后的最终模型表现。", "",
        "统一降低KL系数等价于同时放大正负项的相对权重。positive2/5/10只增加正例；anchor0.5/0.2/0.1同时增强正负相对约束。directed_l2和directed_kl固定邻居P；供体置信度与留一视图一致性筛选，不用真实标签。matched_symmetric_0.95与directed_l2_0.95保持完全相同的候选方向和权重，用于比较固定供体与双向更新。", ""]
    for stage in STAGES:
        for profile in PROFILES:
            lines += [f"## 模型阶段{stage}：{names[profile]}关系", "", "| 设置 | R平均ACC% | 纠正 | 新增错误 | 净纠正 | 各种子净纠正 | 有正确同类供体的错分覆盖率 | 未达求解判据种子数 |", "|---|---:|---:|---:|---:|---|---:|---:|"]
            for name,item in panels[str(stage)][profile].items():
                lines.append(f"| {name} | {100*item['mean_acc']:.3f} | {item['corrected']} | {item['new_errors']} | {item['net_corrected']} | {item['per_seed_net']} | {100*item['bridge_error_coverage']:.2f}% | {item['unconverged']} |")
    lines += ["", "同一原始样本可在三个种子中重复计数，种子并非独立测试集。所有变体在评价前固定；依据这些标签选配置仍是同数据探索，不能作独立泛化结论。提高强度会同时放大错误关系的影响；E步净纠正更高也不保证后续M步保留收益。"]
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    save(OUT/"AUDIT.json",{"passed":len(rows)==len(SEEDS)*len(STAGES)*len(PROFILES)*len(VARIANTS),
        "results":len(rows),"no_model_updates":True,"input_and_output_hashes_checked":True,
        "solver_unconverged_results":sum(not x["stats"]["converged"] for x in rows)})
    print(json.dumps({"stage200_loose":panels["200"]["loose"],"results":len(rows)},ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=["prepare","fit","report"])
    args=parser.parse_args();torch.set_num_threads(2);setup()
    if args.phase=="prepare":prepare(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    elif args.phase=="fit":fit()
    else:report()


if __name__=="__main__":main()

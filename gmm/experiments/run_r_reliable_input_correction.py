"""Selective correction from input-neighbor consensus; no truth in fitting.

Keep existing raw4 gates and learned graph. Reliable donors Pmax>=.9,
at least3 donors, neighbor probability agreement .8/.9/.95. Compare adding
only new positive edges with replacing only selected non-raw4 anchor rows.
"""
from pathlib import Path
import argparse
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import run_r_input_neighbor_probe as raw
study,e,r=raw.study,raw.e,raw.r
OUT=ROOT/"results/r_reliable_input_correction"
THRESHOLDS=[.8,.9,.95]
MODES=["edges","anchor","exclude"]


def variant(mode,threshold):return f"{mode}_{threshold:g}"


def setup():
    raw.setup();OUT.mkdir(exist_ok=True)
    previous=e.read(raw.OUT/"protocol.json")
    inputs=[study.OUT/name for name in ["CONCLUSION_DETAILS.json","COMBINED_AUDIT.json"]]
    inputs += [raw.OUT/name for name in ["graph_support2.npz","graph_metadata.json","summary.json"]]
    protocol={"seeds":study.d.SEEDS,"contexts":study.CONTEXTS,"thresholds":THRESHOLDS,"modes":MODES,
        "source":"existing X-only fixed input support2 graph; no graph threshold changes or new representation",
        "selector":"Pmax donor>=.9; at least3 adjacent donors; kernel-weighted mean donor P givesQ; Qmax>=threshold and Qargmax!=receiver Pargmax; receiver excluded if original raw4 gate active; self is never a donor",
        "edges":"retain every old positive edge and weight; add only raw edges from selected receiver to reliable donor whose Pargmax=Qargmax; exclude pairs already in old graph, no old weight changes; original SKL.3 normalized over entire resulting graph",
        "anchor":"positive and negative pairs exactly unchanged; replace only selected nonraw4 rows of existing anchor by (Q+1e-6)/(1+K*1e-6); rest exactly unchanged",
        "exclude":"matched edge-arm negative-conflict removal only; retain original anchor and original positives; remove only negative pairs overlapping selected new edges, no refill",
        "fit":"all selector/targets/standardtol1e-5/strict1e-7 computations use X/P only before truth loaded; no M updates in screen",
        "label_use":"report-only same-data development; earlier coverage diagnostics used truth to motivate investigation; no per-sample gold filtering or heldout claim",
        "promotion":"edges or anchor must improveR >=6/6000 (+.1pp) overfull at BOTH consensus200 and300, everyseed nonnegative atboth, allstd/strictconverged0strictargmaxchanges; edges also >=3/6000 (+.05pp) vs matchedexclude atboth. Select highest200ACC, tie higherthreshold then edges. Ifnone stop this family. Ifpasses validate same original200->300 fullE/M eta.5 with paired optimizer/LR/RNG, common250/300 and MC32",
        "sources":{**previous["sources"],str(Path(__file__)):e.base.fingerprint(Path(__file__))},
        "inputs":{**previous["inputs"],**{str(p):e.base.fingerprint(p) for p in inputs}},"data_sha256":previous["data_sha256"]}
    path=OUT/"protocol.json"
    if path.exists():assert e.read(path)==protocol,"Selective correction source frozen"
    else:
        e.save(path,protocol);(OUT/"sources").mkdir(exist_ok=True);shutil.copy2(Path(__file__),OUT/"sources"/Path(__file__).name)
    for path,expected in {**protocol["sources"],**protocol["inputs"]}.items():assert e.base.fingerprint(Path(path))==expected,path
    assert e.base.fingerprint(e.ref.HCL_ROOT/"data/handwritten.mat")==protocol["data_sha256"]
    return protocol


def select(data,graph,threshold):
    p=np.exp(data["logp"]);n,k=p.shape;confident=p.max(1)>=.9
    a,b,w=[graph[key] for key in ["src","dst","weight"]]
    assert (a!=b).all()
    adj=study.d.full.probe.controls.adjacency((a,b,w),n)
    donor_mass=adj@confident.astype(float)
    q=(adj@(p*confident[:,None]))/np.maximum(donor_mass[:,None],1e-300)
    count_adj=adj.copy();count_adj.data[:]=1.
    donor_count=np.asarray(count_adj@confident.astype(float)).ravel()
    rawq,_=r.align_raw(data["logp"])
    base_anchor,old_gate=r.screen.adjusted_anchor(data["logp"],rawq,r.CONFIG)
    selected=(donor_count>=3)&(q.max(1)>=threshold)&(q.argmax(1)!=p.argmax(1))&~old_gate
    receiver=np.r_[a,b];donor=np.r_[b,a];weights=np.r_[w,w]
    keep=selected[receiver]&confident[donor]&(p.argmax(1)[donor]==q.argmax(1)[receiver])
    keys=np.minimum(receiver[keep],donor[keep])*n+np.maximum(receiver[keep],donor[keep])
    oldkeys=np.minimum(data["pos_src"],data["pos_dst"])*n+np.maximum(data["pos_src"],data["pos_dst"])
    keep_new=~np.isin(keys,oldkeys);keys=keys[keep_new];weights=weights[keep][keep_new]
    unique,first=np.unique(keys,return_index=True)
    additions={"src":unique//n,"dst":unique%n,"weight":weights[first]}
    # An edge can be selected from either direction, but occurs once in the E loss.
    return selected,q,donor_count,base_anchor,old_gate,additions


def proposal(data,graph,mode,threshold):
    selected,q,count,anchor,old_gate,add=select(data,graph,threshold)
    trace={"logp":anchor.copy(),"agreement":data["agreement"]}
    if mode=="anchor":
        trace["logp"][selected]=np.log((q[selected]+1e-6)/(1.+q.shape[1]*1e-6))
        assert np.array_equal(trace["logp"][~selected],anchor[~selected])
        assert np.array_equal(trace["logp"][old_gate],anchor[old_gate])
    for key in ["src","dst","weight"]:
        trace[f"pos_{key}"]=np.r_[data[f"pos_{key}"],add[key]] if mode=="edges" else data[f"pos_{key}"].copy()
        trace[f"neg_{key}"]=data[f"neg_{key}"].copy()
    removed=0
    if mode in ["edges","exclude"]:
        n=len(q);newkeys=add["src"]*n+add["dst"]
        a,b=data["neg_src"],data["neg_dst"]
        keep=~np.isin(np.minimum(a,b)*n+np.maximum(a,b),newkeys);removed=int((~keep).sum())
        for key in ["src","dst","weight"]:trace[f"neg_{key}"]=data[f"neg_{key}"][keep]
    # Preserve the exact old edge prefix, not an averaged/reweighted union.
    for key in ["src","dst","weight"]:
        assert np.array_equal(trace[f"pos_{key}"][:len(data[f"pos_{key}"])],data[f"pos_{key}"])
    meta={"selected_rows":int(selected.sum()),"new_positive_pairs":len(add["src"]),"removed_negative_conflicts":removed,
        "old_raw4_gate_rows":int(old_gate.sum())}
    return trace,meta,{"selected":selected,"q":q,"donor_count":count,**{f"new_{key}":value for key,value in add.items()}}


def fit():
    graph=dict(np.load(raw.OUT/"graph_support2.npz"))
    for context in study.CONTEXTS:
        for seed in study.d.SEEDS:
            data=study.load(context,seed)
            for threshold in THRESHOLDS:
                for mode in MODES:
                    name=variant(mode,threshold);dest=OUT/context/f"seed{seed}"/name;dest.parent.mkdir(parents=True,exist_ok=True)
                    if dest.with_suffix(".json").exists():continue
                    trace,meta,selector=proposal(data,graph,mode,threshold)
                    inferred,stats=r.ORIGINAL_SOLVE(trace)
                    after,strict=r.ORIGINAL_SOLVE(trace,tolerance=1e-7,max_steps=500,initial=inferred)
                    residual=study.d.full.probe.row_residual(np.log(np.maximum(inferred,1e-300)),trace["logp"],study.d.full.probe.operators(trace),study.d.full.solver.CONFIG)
                    assert abs(residual-stats["residual"])<1e-9
                    if meta["selected_rows"]==0:assert np.array_equal(inferred,data["r"])
                    np.savez_compressed(dest.with_suffix(".npz"),r=inferred,**trace,**selector)
                    e.save(dest.with_suffix(".json"),{"context":context,"seed":seed,"mode":mode,"threshold":threshold,"variant":name,
                        **meta,"stats":stats,"strict_stats":strict,"independent_residual":residual,
                        "strict_argmax_changes":int((after.argmax(1)!=inferred.argmax(1)).sum()),"labels_loaded":False,
                        "output_sha256":e.base.fingerprint(dest.with_suffix(".npz"))})
        print({"context_done":context,"labels_loaded":False},flush=True)
    print({"screen_E_solves":135,"strict_E_checks":135,"labels_loaded":False},flush=True)


def report():
    assert len(list(OUT.glob("*/seed*/*.json")))==135
    # All 135 candidate predictions and strict checks already generated.
    _,truth=e.ref.read_data("uci6",torch.device("cpu"));rows=[];panels={}
    baseline=e.read(study.OUT/"summary.json")["panels"]
    for context in study.CONTEXTS:
        for seed in study.d.SEEDS:
            data=study.load(context,seed);mapping=study.d.full.probe.controls.alignment(data["logp"].argmax(1),truth,10)
            original_good=mapping[data["r"].argmax(1)]==truth
            for threshold in THRESHOLDS:
                for mode in MODES:
                    path=OUT/context/f"seed{seed}"/variant(mode,threshold)
                    meta=e.read(path.with_suffix(".json"));assert e.base.fingerprint(path.with_suffix(".npz"))==meta["output_sha256"]
                    with np.load(path.with_suffix(".npz")) as file:result=dict(file)
                    good=mapping[result["r"].argmax(1)]==truth
                    suggestion_good=mapping[result["q"].argmax(1)]==truth;chosen=result["selected"]
                    metric=e.base.evaluate_labels(result["r"].argmax(1),truth);assert abs(metric["acc"]-good.mean())<1e-12
                    a,b=result["new_src"],result["new_dst"]
                    rows.append({**meta,"metric":metric,"full_errors_fixed":int((~original_good&good).sum()),"full_correct_lost":int((original_good&~good).sum()),
                        "suggestions_correct":int((chosen&suggestion_good).sum()),"suggestions_wrong":int((chosen&~suggestion_good).sum()),
                        "new_pair_true_same":int((truth[a]==truth[b]).sum())})
    lines=["# 原始邻域一致性筛选：固定模型E对照","",
        "至少3个Pmax>=0.9的原始图邻居，核加权平均P为Q，Q最大概率>=阈值且类别与样本P不一致；保护已有raw4 gate行。edges仅补充指向该Q类别的高置信邻居边，anchor仅改选中行参考概率，exclude为相同负边排除对照。所有选择、求解及加严核对均先于标签评价。以下均为R读出，非新训练模型ACC。","",
        "| 上下文 | 用法 | 一致性阈值 | 原R% | 新R% | 修复/误伤 | 建议正确/错误 | 新边同类/总数 |","|---|---|---:|---:|---:|---|---|---|"]
    for context in study.CONTEXTS:
        panels[context]={}
        for mode in MODES:
            for threshold in THRESHOLDS:
                group=[x for x in rows if x["context"]==context and x["mode"]==mode and x["threshold"]==threshold]
                x={"ACC":float(np.mean([z["metric"]["acc"] for z in group])),"per_seed":[z["metric"]["acc"] for z in group],
                    "all_converged":all(z["stats"]["converged"] and z["strict_stats"]["converged"] and z["strict_argmax_changes"]==0 for z in group),
                    **{k:sum(z[k] for z in group) for k in ["full_errors_fixed","full_correct_lost","suggestions_correct","suggestions_wrong","new_pair_true_same","new_positive_pairs","selected_rows"]}}
                panels[context][variant(mode,threshold)]=x
                lines.append(f"| {context} | {mode} | {threshold:g} | {100*baseline[context]['V1G1N1']['ACC']:.3f} | {100*x['ACC']:.3f} | {x['full_errors_fixed']}/{x['full_correct_lost']} | {x['suggestions_correct']}/{x['suggestions_wrong']} | {x['new_pair_true_same']}/{x['new_positive_pairs']} |")
    eligible=[]
    for mode in ["edges","anchor"]:
        for threshold in THRESHOLDS:
            name=variant(mode,threshold);passed=True
            for context in ["consensus200","consensus300"]:
                x,b=panels[context][name],baseline[context]["V1G1N1"]
                passed &= x["all_converged"] and x["ACC"]>=b["ACC"]+.001-1e-12 and all(a>=c-1e-12 for a,c in zip(x["per_seed"],b["per_seed"]))
                if mode=="edges":passed &= x["ACC"]>=panels[context][variant("exclude",threshold)]["ACC"]+.0005-1e-12
            if passed:eligible.append({"mode":mode,"threshold":threshold,"variant":name})
    eligible.sort(key=lambda x:(-round(panels["consensus200"][x["variant"]]["ACC"],12),-x["threshold"],x["mode"]!="edges"))
    selected=eligible[0] if eligible else None
    lines += ["",f"预设完整E/M验证门槛通过者：{eligible}；选择：{selected}。配置与种子属于同数据开发，无独立端到端测试。"]
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    e.save(OUT/"summary.json",{"rows":rows,"panels":panels,"eligible":eligible,"selected_for_EM":selected,"labels_in_training":False})
    e.save(OUT/"FINAL_AUDIT.json",{"passed":True,"screen_E_solves":len(rows),"strict_E_checks":len(rows),
        "unconverged":sum(not z["stats"]["converged"] for z in rows),"strict_unconverged":sum(not z["strict_stats"]["converged"] for z in rows),
        "strict_argmax_changes":sum(z["strict_argmax_changes"] for z in rows),"all_output_SHA_verified":True,"M_updates":0})
    print({"selected_for_EM":selected,"panels":panels},flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=["fit","report"])
    args=parser.parse_args();torch.set_num_threads(2);setup()
    if args.phase=="fit":fit()
    else:report()


if __name__=="__main__":main()

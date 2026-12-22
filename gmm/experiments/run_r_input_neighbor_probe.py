"""Raw input multiview mutual-k10 graph as a different relation source.

Two prespecified support thresholds2/3, no weight grid or learned selector.
Matched negative-exclusion controls separate pair contradiction removal.
"""
from pathlib import Path
import argparse
import shutil
import sys
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import run_r_evidence_attribution as study
e,r=study.e,study.r
OUT=study.OUT/"input_neighbors"
VARIANTS=["exclude2","replace2","exclude3","replace3"]


def setup():
    study.setup();OUT.mkdir(exist_ok=True)
    previous=e.read(study.OUT/"protocol.json")
    inputs=[study.OUT/name for name in ["summary.json","EVIDENCE_COVERAGE.json","unique3/summary.json"]]
    protocol={"reason":"current latent graph99% same-class yet116/123 inherited200 errors have no P-correct same-class one-hop donor; unique3 anchor trial worsenedR",
        "graph":"for each original feature view StandardScaler/full PCAmin32/unwhitened/L2normalize; mutual k10 (exclude self), shared deterministic fixed X-only graph; edge retained with mutual support>=2 or>=3 of6 and mean supporting-view Gaussian kernel>=.5",
        "weights":"each supporting-view kernel uses median positive10th-neighbor distance bandwidth; edge weight mean kernel across supporting views; E normalizes each graph to sum1 as before",
        "variants":VARIANTS,"replace":"replace entire learned positive graph by fixed raw graph; same originalP raw4 anchor and negative candidates; remove only negatives overlapping selected raw positives, no refill",
        "exclude_controls":"retain original learned positives, remove exact same conflicting negatives as corresponding replacement; isolates exclusion effect",
        "labels_in_prepare_fit":False,"contexts":study.CONTEXTS,"seeds":study.d.SEEDS,
        "gate":"replace support2/3 must gain>=6/6000 (+.1pp) overfull at BOTH consensus200 and300, no seed worse at either; also gain>=3/6000 (+.05pp) overmatched exclusion control at both; standard/strict solves converge and0strict argmaxchanges. Choose best200mean tiehigher support. Only then paired original200->300 full E/M eta.5 continuation",
        "scope":"same-data development motivated by posthoc labels; no truth edge filtering; fixed-model R screen not trained model gain; no heldout claim",
        "sources":{**previous["sources"],str(Path(__file__)):e.base.fingerprint(Path(__file__))},
        "inputs":{**previous["inputs"],**{str(p):e.base.fingerprint(p) for p in inputs}},"data_sha256":previous["data_sha256"]}
    path=OUT/"protocol.json"
    if path.exists():assert e.read(path)==protocol
    else:
        e.save(path,protocol);shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    for path,expected in {**protocol["sources"],**protocol["inputs"]}.items():assert e.base.fingerprint(Path(path))==expected,path


def prepare():
    if (OUT/"graph_metadata.json").exists():return
    views=e.features_only(torch.device("cpu"));n=len(views[0]);support=np.zeros((n,n),np.uint8);kernel_sum=np.zeros((n,n))
    info=[]
    for v,view in enumerate(views):
        with threadpool_limits(limits=2):
            scaled=StandardScaler().fit_transform(view.numpy().astype(np.float64))
            x=normalize(PCA(n_components=min(32,scaled.shape[1]),svd_solver="full").fit_transform(scaled))
            distances,ids=NearestNeighbors(n_neighbors=11).fit(x).kneighbors(x)
        chosen=np.stack([row[row!=i][:10] for i,row in enumerate(ids)])
        ds=np.stack([row[ids[i]!=i][:10] for i,row in enumerate(distances)])
        directed=np.zeros((n,n),bool);directed[np.arange(n)[:,None],chosen]=True
        a,b=np.where(np.triu(directed&directed.T,1))
        sigma=float(np.median(ds[:,-1][ds[:,-1]>1e-12]))
        weight=np.exp(-np.square(x[a]-x[b]).sum(1)/(2*sigma**2))
        support[a,b]+=1;kernel_sum[a,b]+=weight
        info.append({"view":v,"mutual_edges":len(a),"bandwidth":sigma,"PCA_dimensions":x.shape[1]})
    graphs={}
    for minimum in [2,3]:
        a,b=np.where(support>=minimum);w=kernel_sum[a,b]/support[a,b];keep=w>=.5
        path=OUT/f"graph_support{minimum}.npz"
        np.savez_compressed(path,src=a[keep],dst=b[keep],weight=w[keep],support=support[a[keep],b[keep]])
        graphs[str(minimum)]={"edges":int(keep.sum()),"sha256":e.base.fingerprint(path)}
    e.save(OUT/"graph_metadata.json",{"views":info,"graphs":graphs,"labels_loaded":False})


def adjusted_trace(data,graph,replace):
    n=len(data["logp"]);keys=graph["src"]*n+graph["dst"]
    a,b=data["neg_src"],data["neg_dst"]
    keep=~np.isin(np.minimum(a,b)*n+np.maximum(a,b),keys)
    raw,_=r.align_raw(data["logp"]);anchor,_=r.screen.adjusted_anchor(data["logp"],raw,r.CONFIG)
    trace={"logp":anchor,"agreement":data["agreement"]}
    for key in ["src","dst","weight"]:
        trace[f"pos_{key}"]=graph[key] if replace else data[f"pos_{key}"]
        trace[f"neg_{key}"]=data[f"neg_{key}"][keep]
    return trace,int((~keep).sum())


def fit():
    prepare();metadata=e.read(OUT/"graph_metadata.json")
    for context in study.CONTEXTS:
        for seed in study.d.SEEDS:
            data=study.load(context,seed)
            for variant in VARIANTS:
                path=OUT/context/f"seed{seed}"/variant;path.parent.mkdir(parents=True,exist_ok=True)
                if path.with_suffix(".json").exists():continue
                minimum=int(variant[-1]);gp=OUT/f"graph_support{minimum}.npz"
                assert e.base.fingerprint(gp)==metadata["graphs"][str(minimum)]["sha256"]
                graph=dict(np.load(gp));trace,removed=adjusted_trace(data,graph,variant.startswith("replace"))
                inferred,stats=r.ORIGINAL_SOLVE(trace)
                tighter,ts=r.ORIGINAL_SOLVE(trace,tolerance=1e-7,max_steps=500,initial=inferred)
                residual=study.d.full.probe.row_residual(np.log(np.maximum(inferred,1e-300)),trace["logp"],study.d.full.probe.operators(trace),study.d.full.solver.CONFIG)
                np.savez_compressed(path.with_suffix(".npz"),r=inferred,**trace)
                e.save(path.with_suffix(".json"),{"context":context,"seed":seed,"variant":variant,"stats":stats,"strict_stats":ts,
                    "strict_argmax_changes":int((tighter.argmax(1)!=inferred.argmax(1)).sum()),"independent_residual":residual,
                    "removed_conflicting_negatives":removed,"labels_loaded":False,"output_sha256":e.base.fingerprint(path.with_suffix(".npz"))})
        print({"context_done":context,"labels_loaded":False},flush=True)


def report():
    assert len(list(OUT.glob("*/seed*/*.json")))==60
    _,truth=e.ref.read_data("uci6",torch.device("cpu"));rows=[];panels={};graph_quality={}
    for minimum in [2,3]:
        graph=dict(np.load(OUT/f"graph_support{minimum}.npz"));same=truth[graph["src"]]==truth[graph["dst"]]
        graph_quality[str(minimum)]={"edges":len(same),"true_same_edges":int(same.sum()),"precision":float(same.mean()),
            "weighted_precision":float(graph["weight"][same].sum()/graph["weight"].sum())}
    for context in study.CONTEXTS:
        for seed in study.d.SEEDS:
            data=study.load(context,seed);mapping=study.d.full.probe.controls.alignment(data["logp"].argmax(1),truth,10)
            old_good=mapping[data["r"].argmax(1)]==truth;pc=mapping[data["logp"].argmax(1)]==truth;inherited=~pc&~old_good
            for variant in VARIANTS:
                path=OUT/context/f"seed{seed}"/variant;meta=e.read(path.with_suffix(".json"))
                assert e.base.fingerprint(path.with_suffix(".npz"))==meta["output_sha256"]
                with np.load(path.with_suffix(".npz")) as f:inferred=f["r"]
                good=mapping[inferred.argmax(1)]==truth;metric=e.base.evaluate_labels(inferred.argmax(1),truth)
                assert abs(metric["acc"]-good.mean())<1e-12
                graph=dict(np.load(OUT/f"graph_support{variant[-1]}.npz"));a,b=graph["src"],graph["dst"]
                receiver,donor=np.r_[a,b],np.r_[b,a];same=truth[receiver]==truth[donor]
                available=np.bincount(receiver[same&pc[donor]],minlength=len(truth))>0
                rows.append({**meta,"metric":metric,"full_errors_fixed":int((~old_good&good).sum()),"full_correct_lost":int((old_good&~good).sum()),
                    "inherited_errors_with_raw_true_P_correct_donor":int((inherited&available).sum())})
    baseline=e.read(study.OUT/"summary.json")["panels"]
    lines=["# 原始输入邻居图：固定模型E对照","",
        "每视图标准化/PCA32/L2后建mutual-k10图，保留至少2/3视图支持、平均高斯核>=0.5的边。全部图拟合、E及加严求解在加载标签前完成。替换完整正图，移除与新正边冲突的原负边；exclude对照只做同样负边排除。真实标签只用于下列开发评价。所有ACC均为固定模型R。","",
        "| 原始图支持 | 边数 | 真实同类精度% |","|---|---:|---:|"]
    for minimum,x in graph_quality.items():lines.append(f"| {minimum}/6 | {x['edges']} | {100*x['precision']:.3f} |")
    lines += ["","| 上下文 | 设置 | 原完整R% | 新R% | 修复原R错误/损失正确 | 继承错分有原始图正确供体 |","|---|---|---:|---:|---|---:|"]
    for context in study.CONTEXTS:
        panels[context]={}
        for variant in VARIANTS:
            group=[x for x in rows if x["context"]==context and x["variant"]==variant]
            x={"ACC":float(np.mean([z["metric"]["acc"] for z in group])),"per_seed":[z["metric"]["acc"] for z in group],
                "all_converged":all(z["stats"]["converged"] and z["strict_stats"]["converged"] and z["strict_argmax_changes"]==0 for z in group),
                **{k:sum(z[k] for z in group) for k in ["full_errors_fixed","full_correct_lost","inherited_errors_with_raw_true_P_correct_donor"]}}
            panels[context][variant]=x;b=baseline[context]["V1G1N1"]
            lines.append(f"| {context} | {variant} | {100*b['ACC']:.3f} | {100*x['ACC']:.3f} | {x['full_errors_fixed']}/{x['full_correct_lost']} | {x['inherited_errors_with_raw_true_P_correct_donor']} |")
    eligible=[]
    for minimum in [2,3]:
        name=f"replace{minimum}";passed=True
        for context in ["consensus200","consensus300"]:
            x,b,control=panels[context][name],baseline[context]["V1G1N1"],panels[context][f"exclude{minimum}"]
            passed &= x["all_converged"] and x["ACC"]>=b["ACC"]+.001-1e-12 and x["ACC"]>=control["ACC"]+.0005-1e-12 and all(a>=c-1e-12 for a,c in zip(x["per_seed"],b["per_seed"]))
        if passed:eligible.append(minimum)
    eligible.sort(key=lambda k:(-round(panels["consensus200"][f"replace{k}"]["ACC"],12),-k))
    selected=eligible[0] if eligible else None
    lines += ["",f"通过预设完整E/M门槛的支持数：{eligible}；选择：{selected}。固定模型筛选不能代替完整E/M结果。"]
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    e.save(OUT/"summary.json",{"panels":panels,"rows":rows,"graph_quality":graph_quality,"selected_for_EM":selected,"labels_in_training":False})
    e.save(OUT/"FINAL_AUDIT.json",{"passed":True,"candidate_E_solves":60,"strict_E_solves":60,
        "unconverged":sum(not x["stats"]["converged"] for x in rows),"strict_unconverged":sum(not x["strict_stats"]["converged"] for x in rows),
        "strict_argmax_changes":sum(x["strict_argmax_changes"] for x in rows),"model_updates":False,"graph_labels_in_fit":False})
    print({"selected_for_EM":selected,"graph_quality":graph_quality,"panels":panels},flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=["fit","report"])
    args=parser.parse_args();torch.set_num_threads(2);setup()
    if args.phase=="fit":fit()
    else:report()


if __name__=="__main__":main()

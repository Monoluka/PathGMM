"""Paired full E/M validation of promoted input-neighbor correction.

Reuse frozen training loop, original200 optimizer/RNG/LR; inactive new
policy must reproduce archived seed6 at250/300 bitwise before candidates.
"""
from pathlib import Path
import argparse
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import run_r_reliable_input_correction as screen
from experiments import run_r_stronger_matching_em as full

e,r,d=screen.e,screen.r,screen.study.d
SCREEN=screen.OUT/"filename_amendment"
OUT=SCREEN/"full_em"
ORIGINAL_E=r.solve_epoch
ORIGINAL_SOURCE=full.screen.source
ACTIVE=False
CHOICE=None
GRAPH=None


def folder(seed,arm):return OUT/arm/f"seed{seed}"


def setup():
    global CHOICE,GRAPH
    screen.raw.setup();OUT.mkdir(exist_ok=True)
    result=e.read(SCREEN/"summary.json");CHOICE=result["selected_for_EM"]
    assert CHOICE is not None and CHOICE["mode"] in ["edges","anchor"]
    assert e.read(SCREEN/"FINAL_AUDIT.json")["passed"]
    previous=e.read(SCREEN/"protocol.json")
    sources=[Path(__file__),Path(full.__file__),ROOT/"experiments/run_r_reliable_input_filename_amendment.py"]
    inputs=[SCREEN/name for name in ["summary.json","FINAL_AUDIT.json","filename_amendment.json"]]
    inputs += [SCREEN/"consensus200"/f"seed{s}"/f"{CHOICE['variant']}.npz" for s in d.SEEDS]
    inputs += [ORIGINAL_SOURCE(s,name) for s in d.SEEDS for name in ["latest_checkpoint.pt","fresh_E200.npz"]]
    inputs += [full.CONTROL/f"seed{s}"/name for s in d.SEEDS for name in ["final250.pt","final300.pt","epoch250.json","epoch300.json"]]
    protocol={"selected":CHOICE,"seeds":d.SEEDS,"start":200,"end":300,"readouts":[250,300],
        "start_state":"same original consensus200 model/prior/optimizer/end100LR/CPU+CUDA RNG, not initialized from a teacher student",
        "E":"current P/current learned graph/original negative rule/raw4 alignment everyM, then selected fixed-input-neighbor consensus rule; protect raw4 gates; R solved to1e-5 and held detached duringM",
        "M":"exact frozen loop reconstruction+.1VaDE(R)+.5KL(R||current analyticP), unchanged optimizer, clipping, batching and actual order/epsilon records201:300",
        "control":"new seed6 inactive-policy100M replay must reproduce archived250/300 model/prior bitwise; candidate first E201 must exactly reproduce selected frozen200 screenR",
        "budget":"400newM including100control, common300stop; report250300, no bestepoch stitching, no M global convergence proof",
        "labels":"none in train/E/selectionofrows; final metrics and configchoice same-data development, no independent test",
        "sources":{**previous["sources"],**{str(p):e.base.fingerprint(p) for p in sources}},
        "inputs":{**previous["inputs"],**{str(p):e.base.fingerprint(p) for p in inputs}},"data_sha256":previous["data_sha256"]}
    path=OUT/"protocol.json"
    if path.exists():assert e.read(path)==protocol,"Full selective E/M source frozen"
    else:
        e.save(path,protocol);(OUT/"sources").mkdir(exist_ok=True)
        for p in sources:shutil.copy2(p,OUT/"sources"/p.name)
    for path,expected in {**protocol["sources"],**protocol["inputs"]}.items():assert e.base.fingerprint(Path(path))==expected,path
    assert e.base.fingerprint(e.ref.HCL_ROOT/"data/handwritten.mat")==protocol["data_sha256"]
    GRAPH=dict(np.load(screen.raw.OUT/"graph_support2.npz"))


def solve_epoch(trace,epoch):
    if not ACTIVE:return ORIGINAL_E(trace,epoch)
    effective,meta,selector=screen.proposal(trace,GRAPH,CHOICE["mode"],CHOICE["threshold"])
    inferred,stats=r.ORIGINAL_SOLVE(effective)
    return inferred,{**stats,**meta,"selective_mode":CHOICE["mode"],"selective_threshold":CHOICE["threshold"],
        "effective_added_positive_pairs":len(effective["pos_src"])-len(trace["pos_src"]),
        "view_anchor_active":True,"gated_rows":meta["old_raw4_gate_rows"]}


def training_source(seed,name):
    if ACTIVE and name=="fresh_E200.npz":return SCREEN/"consensus200"/f"seed{seed}"/f"{CHOICE['variant']}.npz"
    return ORIGINAL_SOURCE(seed,name)


def patch():
    full.OUT=OUT;full.folder=folder;full.r.solve_epoch=solve_epoch;full.screen.source=training_source


def train(device):
    global ACTIVE
    d.full.match.configure();ACTIVE=False
    full.train_one(6,.5,"control_replay",device)
    ACTIVE=True
    for seed in d.SEEDS:full.train_one(seed,.5,"candidate",device)
    print({"training_complete":True,"new_M_passes":400,"labels_loaded":False},flush=True)


@torch.no_grad()
def fresh_readout(model,prior,views,seed,epoch,dest):
    graph=e.geometry(model,views)
    logp,agreement,_,_,_=d.full.ORIGINAL_POSTERIOR(model,prior,views)
    pos=e.positive_pairs(graph,d.GEOMETRY,views[0].device)
    neg=e.negative_pairs(logp,agreement,torch.as_tensor(graph["near"],device=logp.device),e.negative_priority(len(logp),seed,logp.device),.9)
    trace=d.trace_input(logp,agreement,pos,neg)
    effective,meta,selector=screen.proposal(trace,GRAPH,CHOICE["mode"],CHOICE["threshold"])
    inferred,stats=solve_epoch(trace,epoch+1);assert stats["converged"]
    np.savez_compressed(dest/f"fresh_E{epoch}.npz",r=inferred,**trace)
    np.savez_compressed(dest/f"fresh_effective_E{epoch}.npz",r=inferred,original_logp=trace["logp"],**effective,**selector)
    return trace,inferred,stats


def report(device):
    global ACTIVE
    views=e.features_only(device);history=[];witnesses=[];generated=[]
    for epoch in [250,300]:assert e.read(folder(6,"control_replay")/f"REPLAY{epoch}.json")["passed"]
    for arm,seeds in [("control_replay",[6]),("candidate",d.SEEDS)]:
        ACTIVE=arm=="candidate"
        for seed in seeds:
            dest=folder(seed,arm);trained=e.read(dest/"trained300.json")
            ref=torch.load(e.ref.folder(seed,"path_original")/"latest_checkpoint.pt",map_location="cpu",weights_only=False)["records"]
            assert trained["records"]==ref[:300]
            assert len(trained["history"])==100
            assert all(x["e"]["converged"] and x["R_detached_fixed_in_M"] for x in trained["history"])
            history.extend(trained["history"])
            for epoch in [201,250,300]:
                with np.load(dest/f"e_trace{epoch}.npz") as file:trace=dict(file)
                inferred,stats=solve_epoch(trace,epoch);assert np.array_equal(inferred,trace["r"])
                actual=dict(np.load(dest/f"graph{epoch}.npz"));rebuilt=d.witness_geometry(dest/f"representations{epoch}.npz")
                for key in ["src","dst","near","support"]:assert np.array_equal(actual[key],rebuilt[key])
                assert np.allclose(actual["weight"],rebuilt["weight"],atol=1e-10,rtol=1e-10)
                witnesses.append({"arm":arm,"seed":seed,"epoch":epoch,"E_replay_exact":True,"current_graph_rebuilt":True})
            if arm=="control_replay":continue
            for epoch in [250,300]:
                model,prior,epsilon=e.ref.create_models(seed,views,device)
                cp=torch.load(dest/f"final{epoch}.pt",map_location="cpu",weights_only=False)
                model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"])
                assert torch.equal(cp["eval_epsilon"].cpu(),epsilon.cpu())
                state=e.model_sha(model,prior)
                trace,inferred,stats=fresh_readout(model,prior,views,seed,epoch,dest)
                mu,lv=e.ref.encode_all(model,views)
                sampled=prior.log_joint(mu+epsilon*(.5*lv).exp()).argmax(1).detach().cpu().numpy()
                np.savez_compressed(dest/f"predictions{epoch}.npz",sampled=sampled,analytic=trace["logp"].argmax(1),fresh=inferred.argmax(1))
                assert e.model_sha(model,prior)==state
                generated.append({"seed":seed,"epoch":epoch,"fresh_E_stats":stats,"model_sha256":state})
                del model,prior,cp,mu,lv
    # All six freshR and primary predictions exist before labels enter.
    _,truth=e.ref.read_data("uci6",torch.device("cpu"));rows=[];means={}
    for item in generated:
        seed,epoch=item["seed"],item["epoch"];dest=folder(seed,"candidate")
        with np.load(dest/f"predictions{epoch}.npz") as file:pred=dict(file)
        model,prior,epsilon=e.ref.create_models(seed,views,device)
        cp=torch.load(dest/f"final{epoch}.pt",map_location="cpu",weights_only=False)
        model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"])
        metric=e.base.evaluate(model,prior,views,truth,epsilon)
        assert metric["posterior_sampled_z"]==e.base.evaluate_labels(pred["sampled"],truth)
        assert metric["posterior_analytic"]==e.base.evaluate_labels(pred["analytic"],truth)
        assert e.model_sha(model,prior)==item["model_sha256"]
        base=e.read(full.CONTROL/f"seed{seed}"/f"epoch{epoch}.json")
        row={**item,"final":metric,"fresh_R":e.base.evaluate_labels(pred["fresh"],truth),"baseline":base["final"],"baseline_R":base["fresh_R"]}
        rows.append(row);e.save(dest/f"epoch{epoch}.json",row)
        del model,prior,cp
    lines=["# 邻域参考概率纠错：完整E/M续跑","",
        f"从相同原始共识200轮状态继续100次M，原始输入图固定、每次E重算模型P和邻域建议。选中模式{CHOICE['mode']}，阈值{CHOICE['threshold']}；原raw4 gate受保护。M损失及权重0.5不变。inactive新流程种子6在250/300逐位复现基准。","",
        "| 总轮数 | 原模型ACC% | 新模型ACC% | 原最终R% | 新最终R% | 新解析P% |","|---|---:|---:|---:|---:|---:|"]
    for epoch in [250,300]:
        group=[x for x in rows if x["epoch"]==epoch]
        x={"sampled":float(np.mean([z["final"]["posterior_sampled_z"]["acc"] for z in group])),
            "analytic":float(np.mean([z["final"]["posterior_analytic"]["acc"] for z in group])),
            "R":float(np.mean([z["fresh_R"]["acc"] for z in group])),
            "baseline_sampled":float(np.mean([z["baseline"]["posterior_sampled_z"]["acc"] for z in group])),
            "baseline_R":float(np.mean([z["baseline_R"]["acc"] for z in group])),
            "per_seed_sampled":[z["final"]["posterior_sampled_z"]["acc"] for z in group],"per_seed_R":[z["fresh_R"]["acc"] for z in group]}
        means[str(epoch)]=x
        lines.append(f"| {epoch} | {100*x['baseline_sampled']:.3f} | {100*x['sampled']:.3f} | {100*x['baseline_R']:.3f} | {100*x['R']:.3f} | {100*x['analytic']:.3f} |")
    lines += ["","训练/E/逐样本选择不使用真实类别；配置选择和本报告是同数据开发，无独立测试。模型固定epsilon主指标与最终新算R分开；共同300轮停止，不拼接各种子最佳轮次，不证明M全局收敛。"]
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    e.save(OUT/"summary.json",{"rows":rows,"means":means,"selected":CHOICE,"labels_in_training":False})
    assert len(history)==400
    e.save(OUT/"FINAL_AUDIT.json",{"passed":True,"new_M_passes":400,"unconverged_training_E":0,"control_seed6_bitwise250_300":True,
        "actual_order_and_all_epsilon_paired":True,"R_detached_fixed_each_M":True,"graph_E_witnesses":witnesses,
        "six_model_metrics_independently_recomputed":True,"freshR_generated_before_truth":True})
    print({"means":means,"passed":True},flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=["train","report"])
    args=parser.parse_args();torch.set_num_threads(2);setup();patch()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase=="train":train(device)
    else:report(device)


if __name__=="__main__":main()

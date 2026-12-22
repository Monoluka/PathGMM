"""Full200: same strong E targets, add explicit posterior fitting in M.

E remains anchor0.1 geometry-based R inference. M adds eta KL(R||P_theta)
to reconstruction+.1 VaDE regularizer, upweighting an existing ELBO term.
This is an asymmetric target-fitting ablation, not an exact-EM guarantee.
"""
from pathlib import Path
import argparse
import gc
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import run_r_strength_em as parent
from experiments.run_r_m_absorption_probe import posterior_kl
e=parent.exp
OUT=ROOT/"results/r_m_alignment_em"
SEEDS=[6,5,7];ARM="align0.5";ETA=0.
BASE_LOSS=e.base.loss_terms


def loss_terms(model,prior,batch,target,arm):
    total,generative,cl,rec,reg,ctx=BASE_LOSS(model,prior,batch,target,arm)
    if ETA:
        fit,scores=posterior_kl(prior,ctx["mu"],ctx["lv"],target)
        identity=-torch.logsumexp(scores,dim=1).mean()+fit
        assert abs(float((identity-reg).detach()))<1e-7
        total=total+ETA*fit
        ctx["M_posterior_fit"]=fit.detach()
    return total,generative,cl,rec,reg,ctx


def configure():
    e.OUT=OUT;e.PROFILES={"medium":parent.GEOMETRY,ARM:parent.GEOMETRY,"baseline_replay":parent.GEOMETRY}
    parent.ACTIVE="anchor0.1";e.solve_r=parent.live_solver;e.base.loss_terms=loss_terms


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=e.read(parent.OUT/"protocol.json")
    files=[Path(__file__),ROOT/"experiments/run_r_m_absorption_probe.py"]
    protocol.update({"arms":{ARM:{"E_anchor":.1,"E_positive":1.,"E_negative":1.,"M_alignment":.5}},
        "M":"reconstruction+.1VaDE_regularizer(fixed_R)+.5 KL(fixed_R||analytic_current_model_P)",
        "E":"same anchor0.1 target solver as parent, no added posterior fitting in E; asymmetric alternating target-fitting ablation",
        "no_standard_EM_monotonicity_claim":True,
        "candidate_selection":"eta0.5 chosen by same-data fixed-R M diagnostic: improved all3seeds with fewer disruptions than eta1; hyperparameter development used evaluation labels",
        "training_labels":False,"budget":200,"reported_epochs":[100,200],
        "sources":{**protocol["sources"],**{str(p):e.base.fingerprint(p) for p in files}},
        "probe_protocol_sha256":e.base.fingerprint(ROOT/"results/r_m_absorption_probe/protocol.json")})
    path=OUT/"protocol.json"
    if path.exists():assert e.read(path)==protocol
    else:
        e.save(path,protocol)
        for src in files:
            dest=OUT/"sources"/src.name;dest.parent.mkdir(exist_ok=True);shutil.copy2(src,dest)


def train(device):
    global ETA
    ETA=0.;e.run(6,"baseline_replay",device,target=100)
    current=torch.load(e.folder(6,"baseline_replay")/"final100.pt",map_location="cpu",weights_only=False)
    old=torch.load(parent.OUT/"anchor0.1/seed6/final100.pt",map_location="cpu",weights_only=False)
    for key in ["model","prior"]:assert all(torch.equal(v,old[key][name]) for name,v in current[key].items())
    e.save(OUT/"REPLAY.json",{"passed":True,"E_and_M0_harness_bitwise_parent100":True})
    del current,old
    ETA=.5
    for seed in SEEDS:e.run(seed,ARM,device,target=200)
    print({"complete_training":True,"labels_loaded":False},flush=True)


def report(device):
    global ETA
    ETA=.5
    protocol=e.read(OUT/"protocol.json")
    for path,sha in {**protocol["sources"],**protocol["initials"]}.items():assert e.base.fingerprint(Path(path))==sha
    assert e.base.fingerprint(e.ref.HCL_ROOT/"data/handwritten.mat")==protocol["data_sha256"]
    views=e.features_only(device);rows=[];all_diagnostics=[]
    # Solve final fresh E for every model before reading evaluation classes.
    fresh={}
    for seed in SEEDS:
        out=e.folder(seed,ARM)
        model,prior,epsilon=e.ref.create_models(seed,views,device)
        g=e.load_geometry(seed,model,views)
        cp=torch.load(out/"final200.pt",map_location="cpu",weights_only=False)
        model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"])
        logp,agreement,_,_,_=e.posterior(model,prior,views)
        pos=e.positive_pairs(g,parent.GEOMETRY,device)
        neg=e.negative_pairs(logp,agreement,torch.as_tensor(g["near"],device=device),e.negative_priority(len(logp),seed,device),.9)
        r,stats=parent.live_solver(logp,pos,neg)
        e.save_trace(out/"fresh_E200.npz",logp,r,agreement,pos,neg)
        fresh[seed]={"raw":logp.argmax(1).cpu().numpy(),"refined":r.argmax(1).cpu().numpy(),"stats":stats}
        del model,prior,cp
    _,truth=e.ref.read_data("uci6",torch.device("cpu"))
    for seed in SEEDS:
        out=e.folder(seed,ARM);trained=e.read(out/"trained200.json")
        assert trained["records"]==e.read(e.base.folder(seed,"em_only")/"batch_records.json")
        assert all(x["R_detached_unchanged_in_M"] and x["e"]["accepted"] for x in trained["history"])
        for epoch in [100,200]:
            model,prior,epsilon=e.ref.create_models(seed,views,device)
            cp=torch.load(out/f"final{epoch}.pt",map_location="cpu",weights_only=False)
            model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"])
            metrics=e.base.evaluate(model,prior,views,truth,epsilon)
            objective=e.base.fixed_objective(model,prior,views,"em_only",seed,device)
            assert objective==trained["history"][epoch-1]["fixed_objective"]
            with np.load(out/f"e_trace{epoch}.npz") as trace:
                assert np.array_equal(trace["r"],cp["last_train_r"].numpy())
                assert e.base.tensor_sha(cp["last_train_r"])==trained["history"][epoch-1]["r_sha256"]
                actual,stats,_=parent.controls.solve(trace,parent.controls.VARIANTS["anchor0.1"])
                assert np.array_equal(actual,trace["r"])
            result={"seed":seed,"arm":ARM,"epoch":epoch,"final":metrics,"fixed_objective":objective}
            if epoch==200:result["fresh_E"]={"raw":e.base.evaluate_labels(fresh[seed]["raw"],truth),"refined":e.base.evaluate_labels(fresh[seed]["refined"],truth),"stats":fresh[seed]["stats"]}
            e.save(out/f"epoch{epoch}.json",result);rows.append(result)
            e.ref.short.save_predictions(out/f"epoch{epoch}",model,prior,views,truth,epsilon)
            data=np.load(out/f"epoch{epoch}/predictions.npz")
            for key,mode in [("sampled","posterior_sampled_z"),("analytic","posterior_analytic")]:assert e.base.evaluate_labels(data[key],truth)==metrics[mode]
            del model,prior,cp
        all_diagnostics.extend(x["e"] for x in trained["history"])
        print({"audited_seed":seed},flush=True)
    means={};lines=["# M步加强后验匹配：完整E/M复核", "",
        "E保持anchor0.1关系约束规则；M增加0.5×KL(固定R||当前模型解析后验)，原重构和0.1×VaDE正则保留。该KL本已包含于VaDE正则，本实验显式加大其权重。这是非对称的目标拟合消融，不声称原ELBO的精确EM单调保证。", "",
        "候选由固定R的短程诊断选出，使用同数据标签作开发评价；完整训练只加载X，配对与损失不读取真实类别。三种子同初始化、同实际M排列/epsilon，共200轮。", "",
        "| 方法 | 100轮平均采样ACC% | 200轮平均采样ACC% | 200轮平均解析ACC% |", "|---|---:|---:|---:|"]
    for name in ["pure_EM","old_anchor0.1",ARM]:
        means[name]={}
        for epoch in [100,200]:
            if name=="pure_EM":group=[e.read(e.base.folder(s,"em_only")/f"epoch{epoch}.json") for s in SEEDS]
            elif name=="old_anchor0.1":group=[e.read(parent.OUT/"anchor0.1"/f"seed{s}"/f"epoch{epoch}.json") for s in SEEDS]
            else:group=[x for x in rows if x["epoch"]==epoch]
            means[name][str(epoch)]=e.ref.summarize(group)
        m=means[name]
        lines.append(f"| {name} | {100*m['100']['posterior_sampled_z']['acc']['mean']:.3f} | {100*m['200']['posterior_sampled_z']['acc']['mean']:.3f} | {100*m['200']['posterior_analytic']['acc']['mean']:.3f} |")
    lines += ["", "| 种子 | 旧设置200轮模型ACC% | 加强M匹配后的模型ACC% | 最终再E后的R ACC% |", "|---:|---:|---:|---:|"]
    for seed in SEEDS:
        old=e.read(parent.OUT/"anchor0.1"/f"seed{seed}/epoch200.json")["final"]["posterior_sampled_z"]["acc"]
        current=next(x for x in rows if x["seed"]==seed and x["epoch"]==200)
        lines.append(f"| {seed} | {100*old:.2f} | {100*current['final']['posterior_sampled_z']['acc']:.2f} | {100*current['fresh_E']['refined']['acc']:.2f} |")
    refined_mean=float(np.mean([x["fresh_E"]["refined"]["acc"] for x in rows if x["epoch"]==200]))
    lines += ["", f"最终M200后再进行一次关系E推断的R平均ACC={100*refined_mean:.3f}%；该输出与采样模型主指标分开报告。", "",
        "6个保存模型均复算指标、固定目标、预测与R缓存；600次E/M记录检查目标停止梯度且固定，M排列/epsilon与对照配对。无附加匹配项的100轮完整流程要求与旧anchor0.1参数逐位一致。固定200轮不证明所有M损失完全收敛。"]
    e.save(OUT/"summary.json",{"rows":rows,"means":means,"fresh_R_mean":refined_mean})
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    e.save(OUT/"FINAL_AUDIT.json",{"passed":len(rows)==6,"models_recomputed":len(rows),"E_epochs":len(all_diagnostics),
        "unconverged_E":sum(not x["converged"] for x in all_diagnostics),"maximum_E_residual":max(x["residual"] for x in all_diagnostics),
        "target_KL_algebra_verified_in_every_M_batch":True,"paired_RNG":True})
    print({"means":means,"fresh_R_mean":refined_mean},flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=["train","report"])
    args=parser.parse_args();torch.set_num_threads(4);configure();setup()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase=="train":train(device)
    else:report(device)


if __name__=="__main__":main()

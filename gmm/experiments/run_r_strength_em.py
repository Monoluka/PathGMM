"""Full E/M follow-through of two candidates selected in fixed-model E study.

E: positive weight5 or anchor0.1, same loose geometry and negative rule.
M: unchanged reconstruction +0.1 fixed-refined-R VaDE regularizer.
Hyperparameter selection used posthoc labels; training loads X only.
"""
from pathlib import Path
import argparse
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_r_e_step_controls as controls
from experiments import run_r_constrained_em_v2 as original

exp=original.exp
OUT=ROOT/"results/r_strength_em"
SEEDS=[6,5,7]
ARMS=["positive5","anchor0.1"]
GEOMETRY=exp.PROFILES["loose"].copy()
ACTIVE=None


def live_solver(logp,positive,negative,steps=None,strength=1.):
    assert ACTIVE in ARMS
    trace={"logp":logp.cpu().numpy(),"agreement":np.zeros(len(logp),dtype=np.int64)}
    for name,pair in [("pos",positive),("neg",negative)]:
        trace.update({f"{name}_{key}":v.cpu().numpy() for key,v in zip(["src","dst","weight"],pair)})
    r,stats,_=controls.solve(trace,controls.VARIANTS[ACTIVE],extended=steps==800)
    assert stats["objective_after"]<=stats["objective_before"]+1e-9
    stats["accepted"]=True
    return torch.as_tensor(r,device=logp.device,dtype=logp.dtype).detach(),stats


def configure():
    exp.OUT=OUT;exp.solve_r=live_solver
    # The frozen runner evaluates its medium fallback even for known arms.
    exp.PROFILES={"medium":GEOMETRY,**{arm:GEOMETRY for arm in ARMS}}


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=exp.read(ROOT/"results/r_constrained_em_v2/protocol.json")
    protocol.update({"arms":{arm:controls.VARIANTS[arm] for arm in ARMS},"profiles":{arm:GEOMETRY for arm in ARMS},
        "E":"unchanged posterior/geometry/negative rule; sparse probability E solver max10000 residual1e-5; positive5 keeps negative1, anchor0.1 equals positive=negative10 relative to anchor1",
        "solver":"controls.quadratic_solve; no KL teacher in full M experiment",
        "inner_max_steps":10000,"full_training_epochs":200,"budgets":[100,200],
        "selection":"these two settings were chosen using label-based fixed-model E diagnostics on same dataset; full M loss and pair construction use no labels; no heldout generalization claim",
        "selection_evidence":"positive5: fewer new errors; anchor0.1: best net correction on loose200; both positive for all3seeds at100/200",
        "schedule":"same original Adam and actual random order/epsilon, decay through100 then hold; fixed200 final common budget",
        "stopping":"fixed200; do not claim full convergence; compare100/200 endpoints",
        "sources":{**protocol["sources"],str(Path(__file__)):exp.base.fingerprint(Path(__file__)),
                   str(Path(controls.__file__)):exp.base.fingerprint(Path(controls.__file__))},
        "E_study_protocol_sha256":exp.base.fingerprint(controls.OUT/"protocol.json")})
    path=OUT/"protocol.json"
    if path.exists():assert exp.read(path)==protocol,"Frozen full training protocol changed"
    else:
        exp.save(path,protocol)
        for file in [Path(__file__),Path(controls.__file__)]:
            dest=OUT/"sources"/file.name;dest.parent.mkdir(exist_ok=True);shutil.copy2(file,dest)


def train(device):
    global ACTIVE
    # Zero-intervention replay checks the full training harness first.
    exp.run(6,"replay",device,target=100)
    for seed in SEEDS:
        for arm in ARMS:
            ACTIVE=arm
            exp.run(seed,arm,device,target=200)
    print({"training_complete":True,"labels_not_loaded":True},flush=True)


def report(device):
    global ACTIVE
    protocol=exp.read(OUT/"protocol.json")
    for path,sha in {**protocol["sources"],**protocol["initials"]}.items():assert exp.base.fingerprint(Path(path))==sha
    assert exp.base.fingerprint(exp.ref.HCL_ROOT/"data/handwritten.mat")==protocol["data_sha256"]
    views,truth=exp.ref.read_data("uci6",device)
    assert all(torch.equal(x,y) for x,y in zip(views,exp.features_only(device)))
    rows=[];solver_rows=[]
    for seed in SEEDS:
        for arm in ARMS:
            ACTIVE=arm;out=exp.folder(seed,arm)
            trained=exp.read(out/"trained200.json")
            assert trained["records"]==exp.read(exp.base.folder(seed,"em_only")/"batch_records.json")
            assert all(x["R_detached_unchanged_in_M"] and x["e"]["accepted"] for x in trained["history"])
            for epoch in [100,200]:
                model,prior,epsilon=exp.ref.create_models(seed,views,device)
                cp=torch.load(out/f"final{epoch}.pt",map_location="cpu",weights_only=False)
                model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"])
                metric=exp.base.evaluate(model,prior,views,truth,epsilon)
                fixed=exp.base.fixed_objective(model,prior,views,"em_only",seed,device)
                assert fixed==trained["history"][epoch-1]["fixed_objective"]
                with np.load(out/f"e_trace{epoch}.npz") as trace:
                    assert np.array_equal(trace["r"],cp["last_train_r"].numpy())
                    assert exp.base.tensor_sha(cp["last_train_r"])==trained["history"][epoch-1]["r_sha256"]
                    actual,stats,_=controls.solve(trace,controls.VARIANTS[arm])
                    assert np.array_equal(actual,trace["r"])
                    extended,extstats,_=controls.solve(trace,controls.VARIANTS[arm],extended=True)
                    diag=original.ORIGINAL_TRACE_DIAGNOSIS(trace,truth,device,check_solver=False)
                result={"seed":seed,"arm":arm,"epoch":epoch,"final":metric,"fixed_objective":fixed,
                    "E":diag,"solver_standard":stats,"solver_extended":extstats,
                    "extended_max_probability_difference":float(np.max(abs(actual-extended))),
                    "extended_argmax_difference":int((actual.argmax(1)!=extended.argmax(1)).sum())}
                exp.save(out/f"epoch{epoch}.json",result)
                exp.ref.short.save_predictions(out/f"epoch{epoch}",model,prior,views,truth,epsilon)
                predictions=np.load(out/f"epoch{epoch}/predictions.npz")
                for key,mode in [("sampled","posterior_sampled_z"),("analytic","posterior_analytic")]:
                    assert exp.base.evaluate_labels(predictions[key],truth)==metric[mode]
                rows.append(result)
                del model,prior,cp
            solver_rows.extend({"seed":seed,"arm":arm,"epoch":x["epoch"],"residual":x["e"]["residual"],"converged":x["e"]["converged"]} for x in trained["history"])
            print({"audited_seed":seed,"arm":arm},flush=True)
    summary={"rows":rows,"means":{},"hyperparameters_selected_with_labels":True,"labels_in_M_loss":False}
    all_arms=["em_only","original_loose"]+ARMS
    lines=["# 完整E/M：加强正例与减弱原始概率锚定", "",
        "E-only诊断后选择两个候选：正例权重5（负例1、KL1），KL权重0.1（正负权重各1，等价于KL1下正负权重各10）。均使用宽松几何关系；每轮重新推断P和负例并优化R，M固定R训练。M目标仍为重构+0.1×VaDE正则，无表示对比项。", "",
        "选候选用过同数据的真实标签诊断，属于开发选择；完整训练只加载X，真实类别不参与配对、E或M。种子6/5/7历史上按标签成绩选取，未设独立测试集。", "",
        "| 方法 | 100轮平均采样ACC% | 200轮平均采样ACC% | 200轮平均解析ACC% |", "|---|---:|---:|---:|"]
    for arm in all_arms:
        groups={}
        for epoch in [100,200]:
            if arm=="em_only":group=[exp.read(exp.base.folder(s,"em_only")/f"epoch{epoch}.json") for s in SEEDS]
            elif arm=="original_loose":group=[exp.read(ROOT/"results/r_constrained_em_v2/loose"/f"seed{s}"/f"epoch{epoch}.json") for s in SEEDS]
            else:group=[x for x in rows if x["arm"]==arm and x["epoch"]==epoch]
            groups[epoch]=exp.ref.summarize(group)
        summary["means"][arm]=groups
        lines.append(f"| {arm} | {100*groups[100]['posterior_sampled_z']['acc']['mean']:.3f} | {100*groups[200]['posterior_sampled_z']['acc']['mean']:.3f} | {100*groups[200]['posterior_analytic']['acc']['mean']:.3f} |")
    lines += ["", "| 种子 | 对照200% | 原约束200% | 正例5倍200% | KL0.1的200% |", "|---:|---:|---:|---:|---:|"]
    for i,seed in enumerate(SEEDS):
        lines.append(f"| {seed} | "+" | ".join(f"{100*summary['means'][arm][200]['posterior_sampled_z']['acc']['values'][i]:.2f}" for arm in all_arms)+" |")
    lines += ["", "所有组统一100/200轮、同初始模型与每轮实际排列/采样epsilon。无约束seed6的100轮参数逐位复现旧纯E/M，修正R在每轮M内停止梯度并保持不变。另以更高E求解预算检查保存的12个模型。固定200轮终点不等于已达到全部训练损失的平台。E-only的R读出不能与完成M后的模型读出混作同一个指标。"]
    exp.save(OUT/"summary.json",summary)
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    audit={"passed":len(rows)==12,"models_recomputed":len(rows),"all_training_orders_epsilon_paired":True,
        "E_epochs":len(solver_rows),"E_not_converged":sum(not x["converged"] for x in solver_rows),
        "E_max_residual":max(x["residual"] for x in solver_rows),
        "extended_argmax_difference":sum(x["extended_argmax_difference"] for x in rows),
        "extended_max_probability_difference":max(x["extended_max_probability_difference"] for x in rows),
        "solver_rows":solver_rows}
    exp.save(OUT/"FINAL_AUDIT.json",audit)
    print({"full_EM_audit":{k:v for k,v in audit.items() if k!="solver_rows"}},flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=["train","report"])
    args=parser.parse_args();torch.set_num_threads(4);configure();setup()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase=="train":train(device)
    else:report(device)


if __name__=="__main__":main()

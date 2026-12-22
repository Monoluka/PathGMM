"""Same E/M objective and threshold grid; direct sparse probability solver.

V1 LBFGS pilot is preserved. All V2 conditions restart from original initial
snapshots; no V1 intervention trajectory is resumed or combined with V2.
"""
from pathlib import Path
import argparse
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_r_constrained_em as exp
from experiments import r_probability_solver as solver

OUT=ROOT/"results/r_constrained_em_v2"
ORIGINAL_TRACE_DIAGNOSIS=exp.trace_diagnosis


def dispatch(logp, positive, negative, steps=None, strength=1.):
    extended=steps==800
    actual_steps=8000 if extended else (2000 if steps is None else steps)
    return solver.solve_r(logp,positive,negative,steps=actual_steps,strength=strength,
                          tolerance=1e-7 if extended else 1e-5)


def trace_diagnosis(trace, truth, device, check_solver=False):
    result=ORIGINAL_TRACE_DIAGNOSIS(trace,truth,device,check_solver=False)
    if check_solver:
        logp=torch.as_tensor(trace["logp"],device=device)
        pairs=[tuple(torch.as_tensor(trace[f"{name}_{key}"],device=device) for key in ["src","dst","weight"]) for name in ["pos","neg"]]
        actual,standard=dispatch(logp,*pairs)
        assert np.array_equal(actual.cpu().numpy(),trace["r"]),"Direct E replay must be exact"
        longer,extended=dispatch(logp,*pairs,steps=800)
        npos,nneg=[exp.normalized_pairs(p) for p in pairs]
        # Independent original PyTorch formula verifies sparse quadratic units.
        original_terms=exp.e_terms(actual.clamp_min(1e-300).log(),logp,npos,nneg)
        assert abs(float(original_terms[0])-standard["objective_after"])<1e-9
        result["solver"]={"replay_exact":True,"standard":standard,"extended":extended,
            "original_objective_formula_matches":True,
            "max_probability_difference":float((actual-longer).abs().max()),
            "mean_l1_difference":float((actual-longer).abs().sum(1).mean()),
            "argmax_difference":int((actual.argmax(1)!=longer.argmax(1)).sum())}
    return result


def configure():
    exp.OUT=OUT
    exp.solve_r=dispatch
    exp.trace_diagnosis=trace_diagnosis


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    previous=exp.read(ROOT/"results/r_constrained_em/protocol.json")
    previous.update({"solver":"CPU sparse double precision KL mirror updates with objective backtracking; stationarity residual<=1e-5, cap2000; posthoc tolerance1e-7 cap8000",
        "inner_max_steps":2000,"solver_tolerance":1e-5,"extended_steps":8000,"extended_tolerance":1e-7,
        "execution_amendment":"V1 LBFGS pilot stopped after saved100; all V2 arms restart original initialization; objective and threshold profiles unchanged",
        "V1_pilot_excluded_from_final_panel":True})
    for file in [Path(__file__),Path(solver.__file__)]:previous["sources"][str(file)]=exp.base.fingerprint(file)
    p=OUT/"protocol.json"
    if p.exists():assert exp.read(p)==previous,"Frozen V2 protocol changed"
    else:
        exp.save(p,previous)
        for i,source in enumerate(previous["sources"]):
            src=Path(source);dest=OUT/"sources"/f"{i}_{src.name}"
            dest.parent.mkdir(exist_ok=True);shutil.copy2(src,dest)
        shutil.copy2(ROOT/"results/r_constrained_em/THRESHOLD_SCAN.json",OUT/"THRESHOLD_SCAN.json")
        shutil.copy2(ROOT/"results/r_constrained_em/THRESHOLD_SCAN.md",OUT/"THRESHOLD_SCAN.md")


def preflight(device):
    exp.preflight(device)
    p=OUT/"PREFLIGHT.json";data=exp.read(p)
    if "E200" in data:
        data["standard"]=data.pop("E200");data["extended"]=data.pop("E800")
        data["standard_vs_extended_mean_l1"]=data.pop("E200_vs_E800_mean_l1")
        exp.save(p,data)
    assert data["standard"]["max_fixed_point_residual"]<1e-5


def report(device):
    exp.report_and_audit(device)
    p=OUT/"REPORT.md"
    text=p.read_text(encoding="utf-8")
    text=text.replace("200步E求解另用800步离线检查；求解不足会如实报告。",
        "E使用CPU稀疏概率镜像更新，驻点残差阈值1e-5、上限2000次；另用1e-7/8000次离线检查。原LBFGS试跑保留但不混入本表。")
    p.write_text(text,encoding="utf-8")
    audit=exp.read(OUT/"FINAL_AUDIT.json")
    assert audit["passed"]
    histories=[exp.read(exp.folder(s,a)/"trained200.json")["history"] for s in exp.SEEDS for a in exp.PROFILES]
    residuals=[x["e"]["max_fixed_point_residual"] for h in histories for x in h]
    audit["E_solver_convergence"]={"epochs":len(residuals),"max_residual":max(residuals),
        "epochs_above_tolerance":sum(x>=1e-5 for x in residuals),
        "max_extended_probability_difference":max(x["E_solver"]["max_probability_difference"] for x in audit["rows"]),
        "extended_argmax_differences":sum(x["E_solver"]["argmax_difference"] for x in audit["rows"])}
    exp.save(OUT/"FINAL_AUDIT.json",audit)
    print({"E_solver_convergence":audit["E_solver_convergence"]},flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=["train","report"])
    args=parser.parse_args();torch.set_num_threads(4)
    configure();setup();device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase=="report":report(device);return
    preflight(device)
    exp.run(6,"replay",device,target=100)
    for seed in exp.SEEDS:
        for arm in exp.PROFILES:exp.run(seed,arm,device)
    print({"training_complete":True,"separate_posthoc_report_required":True},flush=True)


if __name__=="__main__":main()

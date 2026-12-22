"""Posthoc precision, error coverage, and E-loss influence; never trains."""
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_r_constrained_em_v2 as controller
exp=controller.exp


def alignment(pred,truth,k):
    table=np.zeros((k,int(truth.max())+1),dtype=np.int64)
    np.add.at(table,(pred,truth),1)
    row,col=linear_sum_assignment(-table)
    mapping=np.full(k,-1,dtype=np.int64);mapping[row]=col
    return mapping


def diagnose(t,truth):
    p=np.exp(t["logp"]);r=t["r"]
    raw=p.argmax(1);new=r.argmax(1)
    mapping=alignment(raw,truth,p.shape[1])
    correct=mapping[raw]==truth;after=mapping[new]==truth
    out={"raw_correct":int(correct.sum()),"refined_correct_fixed_mapping":int(after.sum()),
         "corrected":int((~correct&after).sum()),"new_errors":int((correct&~after).sum()),
         "changed_argmax":int((raw!=new).sum())}
    for name in ["pos","neg"]:
        a,b,w=[t[f"{name}_{k}"] for k in ["src","dst","weight"]]
        same=truth[a]==truth[b]
        wrong=~same if name=="pos" else same
        degree=np.bincount(np.concatenate([a,b]),minlength=len(p))
        info={"count":len(a),"wrong_count":int(wrong.sum()),
            "precision":float((~wrong).mean()) if len(a) else None,
            "covered_errors":int(((degree>0)&~correct).sum()),
            "true_pairs_one_wrong_endpoint":int((~wrong & (correct[a]!=correct[b])).sum()),
            "true_pairs_two_wrong_endpoints":int((~wrong & ~correct[a] & ~correct[b]).sum()),
            "cross_pseudo_edges":int((raw[a]!=raw[b]).sum())}
        for label,probs in [("raw",p),("refined",r)]:
            value=((probs[a]-probs[b])**2).sum(1) if name=="pos" else (probs[a]*probs[b]).sum(1)
            mass=w*value
            info[f"{label}_loss"]=float(mass.sum()/w.sum()) if len(w) else 0.
            info[f"{label}_wrong_edge_loss_share"]=float(mass[wrong].sum()/mass.sum()) if mass.sum()>1e-30 else None
        out[name]=info
    return out


def main():
    controller.configure();torch.set_num_threads(2)
    _,truth=exp.ref.read_data("uci6",torch.device("cpu"))
    rows=[]
    for seed in exp.SEEDS:
        for arm in exp.PROFILES:
            root=exp.folder(seed,arm)
            for epoch in [1,50,100,150,200]:
                path=root/f"e_trace{epoch}.npz"
                if not path.exists():continue
                with np.load(path) as trace:
                    result=diagnose(trace,truth)
                rows.append({"seed":seed,"arm":arm,"epoch":epoch,**result})
    exp.save(exp.OUT/"PAIR_INFLUENCE.json",{"posthoc_only":True,"rows":rows})
    lines=["# 配对错误对E步的实际影响", "",
        "真实标签只用于本文件事后诊断。纠正/新增错误采用原始P的同一Hungarian类别映射；正例损失份额=错误边的加权概率平方距离占全部正例损失的比例，不是边数比例，也不是梯度贡献比例。", "",
        "| 种子 | 档位 | E轮次 | 正例错误边/总边 | 错误边占原始正例损失% | E纠正 | E新增错误 | 正例覆盖错分数 |", "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        p=row["pos"];share=p["raw_wrong_edge_loss_share"]
        share_text="—" if share is None else f"{100*share:.2f}"
        lines.append(f"| {row['seed']} | {row['arm']} | {row['epoch']} | {p['wrong_count']}/{p['count']} | {share_text} | {row['corrected']} | {row['new_errors']} | {p['covered_errors']} |")
    (exp.OUT/"PAIR_INFLUENCE.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print({"traces_analyzed":len(rows),"latest":rows[-1] if rows else None},flush=True)


if __name__=="__main__":main()

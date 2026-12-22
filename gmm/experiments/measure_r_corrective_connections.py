"""Posthoc coverage of wrong samples by correctly assigned same-class donors.

No training, label-based edge selection, or threshold selection is performed.
Corrections are observational under the complete existing E objective.
"""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_r_constrained_em_v2 as controller
from experiments.analyze_r_pair_influence import alignment

exp=controller.exp


def subset(ids,corrected,delta):
    return {"samples":len(ids),"corrected":int(corrected[ids].sum()),
        "correction_rate":float(corrected[ids].mean()) if len(ids) else None,
        "mean_true_class_probability_change":float(delta[ids].mean()) if len(ids) else None,
        "true_class_probability_increased":int((delta[ids]>1e-10).sum())}


def measure(t,truth):
    p=np.exp(t["logp"]);r=t["r"];n,k=p.shape
    pred=p.argmax(1);new=r.argmax(1)
    mapping=alignment(pred,truth,k)
    correct=mapping[pred]==truth;after=mapping[new]==truth
    corrected=~correct&after;new_errors=correct&~after
    inverse=np.full(int(truth.max())+1,-1,dtype=int)
    for cluster,label in enumerate(mapping):
        if label>=0:inverse[label]=cluster
    assert (inverse[truth]>=0).all()
    true_prob_before=p[np.arange(n),inverse[truth]]
    true_prob_after=r[np.arange(n),inverse[truth]]
    delta=true_prob_after-true_prob_before
    a,b,w=[t[f"pos_{key}"] for key in ["src","dst","weight"]]
    same=truth[a]==truth[b]
    bridge=same&(correct[a]!=correct[b])
    recipient=np.where(correct[a[bridge]],b[bridge],a[bridge])
    donor=np.where(correct[a[bridge]],a[bridge],b[bridge])
    recipients=np.unique(recipient)
    all_errors=np.flatnonzero(~correct)
    others=np.setdiff1d(all_errors,recipients)
    bridge_degree=np.bincount(recipient,minlength=n)
    donor_degree=np.bincount(donor,minlength=n)
    # Wrong-class positive neighbors can compete with helpful same-class donors.
    harmful_count=np.bincount(np.concatenate([a[~same],b[~same]]),minlength=n)
    harmful_mass=np.bincount(np.concatenate([a[~same],b[~same]]),
        weights=np.concatenate([w[~same],w[~same]]),minlength=n)
    bridge_mass=np.bincount(recipient,weights=w[bridge],minlength=n)
    # A correct donor lies in the recipient's true-class cluster, thus every
    # bridge necessarily crosses original predicted clusters.
    assert np.all(pred[recipient]!=pred[donor])
    assert len(recipient)==int((same&(correct[a]!=correct[b])).sum())
    item={"total_samples":n,"raw_errors":len(all_errors),"positive_pairs":len(a),
        "bridge_edges":int(bridge.sum()),"bridge_fraction_of_positive_pairs":float(bridge.mean()),
        "bridge_covered_errors":len(recipients),
        "bridge_error_coverage":float(len(recipients)/len(all_errors)) if len(all_errors) else None,
        "correct_donors":int((donor_degree>0).sum()),
        "bridge_covered":subset(recipients,corrected,delta),
        "not_bridge_covered":subset(others,corrected,delta),
        "bridge_errors_also_wrong_class_neighbor":int((harmful_count[recipients]>0).sum()),
        "bridge_errors_wrong_neighbor_mass_ge_donor_mass":int((harmful_mass[recipients]>=bridge_mass[recipients]).sum()),
        "two_wrong_same_class_edges":int((same&~correct[a]&~correct[b]).sum()),
        "total_corrected":int(corrected.sum()),"new_errors":int(new_errors.sum()),
        "net_corrected":int(corrected.sum()-new_errors.sum())}
    per_sample=[]
    for i in all_errors:
        per_sample.append({"sample_id_zero_based":int(i),"true_class":int(truth[i]),
            "raw_cluster":int(pred[i]),"refined_cluster":int(new[i]),
            "correct_same_class_donors":int(bridge_degree[i]),
            "donor_weight":float(bridge_mass[i]),"wrong_class_positive_neighbors":int(harmful_count[i]),
            "wrong_class_neighbor_weight":float(harmful_mass[i]),
            "true_class_probability_before":float(true_prob_before[i]),
            "true_class_probability_after":float(true_prob_after[i]),"corrected":bool(corrected[i])})
    return item,per_sample


def pooled(rows):
    result={}
    keys=["raw_errors","positive_pairs","bridge_edges","bridge_covered_errors",
          "bridge_errors_also_wrong_class_neighbor","two_wrong_same_class_edges",
          "total_corrected","new_errors","net_corrected"]
    for key in keys:result[key]=sum(x[key] for x in rows)
    result["bridge_error_coverage"]=result["bridge_covered_errors"]/result["raw_errors"]
    for name in ["bridge_covered","not_bridge_covered"]:
        count=sum(x[name]["samples"] for x in rows)
        fixes=sum(x[name]["corrected"] for x in rows)
        result[name]={"samples":count,"corrected":fixes,
            "correction_rate":fixes/count if count else None,
            "mean_true_class_probability_change":sum((x[name]["mean_true_class_probability_change"] or 0)*x[name]["samples"] for x in rows)/count if count else None,
            "true_class_probability_increased":sum(x[name]["true_class_probability_increased"] for x in rows)}
    return result


def main():
    controller.configure();torch.set_num_threads(2)
    _,truth=exp.ref.read_data("uci6",torch.device("cpu"))
    assert exp.read(exp.OUT/"FINAL_AUDIT.json")["passed"]
    prior=exp.read(exp.OUT/"PAIR_INFLUENCE.json")["rows"]
    rows=[];details=[];hashes={}
    for seed in exp.SEEDS:
        for arm in exp.PROFILES:
            for epoch in [1,50,100,150,200]:
                path=exp.folder(seed,arm)/f"e_trace{epoch}.npz"
                hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
                with np.load(path) as trace:item,per_sample=measure(trace,truth)
                reference=next(x for x in prior if x["seed"]==seed and x["arm"]==arm and x["epoch"]==epoch)
                assert item["bridge_edges"]==reference["pos"]["true_pairs_one_wrong_endpoint"]
                assert item["total_corrected"]==reference["corrected"]
                assert item["new_errors"]==reference["new_errors"]
                tags={"seed":seed,"arm":arm,"epoch":epoch}
                rows.append({**tags,**item});details.append({**tags,"wrong_samples":per_sample})
    panels={str(epoch):{arm:pooled([x for x in rows if x["arm"]==arm and x["epoch"]==epoch])
            for arm in exp.PROFILES} for epoch in [1,50,100,150,200]}
    result={"posthoc_only":True,"scope":"45 saved E steps; no assertion about unsaved epochs; seed-sample appearances pooled, not independent unique samples",
        "definition":"bridge = true same-class positive edge with exactly one originally wrong endpoint; original Hungarian mapping fixed throughout E",
        "causal_limit":"Observed corrections under full E objective; not causal attribution to individual edges",
        "source_sha256":hashes,"rows":rows,"pooled_by_epoch":panels,
        "verification":{"passed":True,"saved_traces":len(rows),"matches_existing_pair_and_correction_counts":True}}
    exp.save(exp.OUT/"CORRECTIVE_CONNECTIONS.json",result)
    exp.save(exp.OUT/"CORRECTIVE_CONNECTION_DETAILS.json",details)
    names={"loose":"宽松","medium":"中等","strict":"严格"}
    lines=["# 正确同类连接对错分样本的覆盖与纠正", "",
        "只对已完成实验的45个保存E步骤作事后诊断，真实标签未进入训练。每次E按原始P的Hungarian映射判断分对/分错，修正后的R沿用同一映射。", "",
        "所衡量的连接必须同时满足：两个样本实际同类，且E开始时一端分错、另一端分对。边数与获得连接的错分样本数分别计数，避免一个样本有多个邻居时重复计算覆盖。", "",
        "## 第200次E：三种子合计", "",
        "| 档位 | 全部正例边 | 错→对的同类连接 | 获得连接的错分样本/全部错分 | 覆盖率 | 获得连接后纠正 | 其余错分纠正 | E新增错误 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,d in panels["200"].items():
        lines.append(f"| {names[arm]} | {d['positive_pairs']} | {d['bridge_edges']} | {d['bridge_covered_errors']}/{d['raw_errors']} | {100*d['bridge_error_coverage']:.2f}% | {d['bridge_covered']['corrected']}/{d['bridge_covered']['samples']} | {d['not_bridge_covered']['corrected']}/{d['not_bridge_covered']['samples']} | {d['new_errors']} |")
    lines += ["", "三种子合计中的同一个原始样本可出现三次；上述为样本在各运行中的出现次数，不是独立样本数。第200次E位于第199次M之后，与最终200轮模型ACC不是同一个读出时刻。", "",
        "## 各种子第200次E", "", "| 种子 | 档位 | 错分数 | 有效连接边数 | 获得连接的错分数 | 其中纠正 | 同时有错误类别正例邻居 | 全部纠正/新增错误 |", "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        if row["epoch"]!=200:continue
        lines.append(f"| {row['seed']} | {names[row['arm']]} | {row['raw_errors']} | {row['bridge_edges']} | {row['bridge_covered_errors']} | {row['bridge_covered']['corrected']} | {row['bridge_errors_also_wrong_class_neighbor']} | {row['total_corrected']}/{row['new_errors']} |")
    lines += ["", "## 训练阶段变化：三种子合计", "", "| E轮次 | 档位 | 错分样本覆盖率 | 获得连接者中纠正/总数 | 其余错分纠正/总数 | 全部净纠正 |", "|---:|---|---:|---:|---:|---:|"]
    for epoch,panel in panels.items():
        for arm,d in panel.items():
            lines.append(f"| {epoch} | {names[arm]} | {100*d['bridge_error_coverage']:.2f}% | {d['bridge_covered']['corrected']}/{d['bridge_covered']['samples']} | {d['not_bridge_covered']['corrected']}/{d['not_bridge_covered']['samples']} | {d['net_corrected']} |")
    lines += ["", "## 获得连接后，真实类别概率是否上升", "", "| E轮次 | 档位 | 获得连接的错分数 | 真实类别概率上升数 | 平均概率变化 |", "|---:|---|---:|---:|---:|"]
    for epoch,panel in panels.items():
        for arm,d in panel.items():
            group=d["bridge_covered"];delta=group["mean_true_class_probability_change"]
            lines.append(f"| {epoch} | {names[arm]} | {group['samples']} | {group['true_class_probability_increased']} | {'—' if delta is None else f'{delta:+.6f}'} |")
    lines += ["", "这里的纠正是完整E目标共同作用下观察到的结果，不能据此把因果贡献全部归给某条连接；还同时存在其他正例、负例及KL锚定。若需验证连接的因果贡献，需另做固定条件下的删除消融。", "",
        "逐个错分样本的邻居数、正确/错误邻居权重及真实类别概率变化保存在CORRECTIVE_CONNECTION_DETAILS.json；所有45步计数与原PAIR_INFLUENCE结果交叉核对通过。"]
    (exp.OUT/"CORRECTIVE_CONNECTIONS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"epoch200":panels["200"],"epoch1":panels["1"],"verified_traces":len(rows)},ensure_ascii=False),flush=True)


if __name__=="__main__":main()

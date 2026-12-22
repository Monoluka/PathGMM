"""From identical M200 checkpoints, fit fixed E targets for ten M epochs.

No E refresh. Control target=model P, target=refined R with normal M, and
target=R with extra posterior alignment. Labels only enter report phase.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import run_r_strength_em as parent
e=parent.exp
OUT=ROOT/"results/r_m_absorption_probe"
SEEDS=[6,5,7]
ARMS={"plain_target":{"target":"P","alignment":0.},"hold_R":{"target":"R","alignment":0.},
      "align0.1":{"target":"R","alignment":.1},"align0.5":{"target":"R","alignment":.5},
      "align1":{"target":"R","alignment":1.}}
STEPS=[0,1,3,5,10]


def folder(seed,arm):return OUT/arm/f"seed{seed}"


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),Path(parent.__file__),Path(parent.controls.__file__)]
    inputs=[parent.OUT/"anchor0.1"/f"seed{s}"/name for s in SEEDS
            for name in ["latest_checkpoint.pt","fresh_E200.npz"]]
    protocol={"seeds":SEEDS,"arms":ARMS,"M_passes":STEPS,
        "source":"same anchor0.1 M200 model+optimizer+RNG per seed; fixed fresh E R from that model",
        "target_fixed_for_all_ten_passes":True,"training_labels":False,
        "M":"reconstruction +0.1 VaDE_regularizer(mu,lv,fixed_target) + eta*KL(fixed_target||analytic_model_P)",
        "identity":"VaDE_regularizer=-logsumexp(logpi-KL_z)+KL(target||model_P); extra eta upweights an existing term",
        "learning_rate":"hold original end100 learning rates; no optimizer reset; actual order/epsilon paired with original baseline201:210",
        "stopping":"ten passes only; no accuracy early stopping",
        "sources":{str(p):e.base.fingerprint(p) for p in sources},
        "inputs":{str(p):e.base.fingerprint(p) for p in inputs}}
    p=OUT/"protocol.json"
    if p.exists():assert e.read(p)==protocol,"Frozen probe protocol changed"
    else:
        e.save(p,protocol)
        for source in sources:
            dest=OUT/"sources"/source.name;dest.parent.mkdir(exist_ok=True);shutil.copy2(source,dest)


def posterior_kl(prior,mu,lv,target):
    distance=e.base.gaussian_kl_matrix(prior,mu,lv)
    scores=prior.log_path_probabilities[None]-distance
    logp=scores.log_softmax(1)
    kl=(target*(target.clamp_min(1e-300).log()-logp)).sum(1).mean()
    return kl,scores


@torch.no_grad()
def readout(model,prior,views,epsilon,target,path):
    model.eval();mu,lv=e.ref.encode_all(model,views)
    kl,scores=posterior_kl(prior,mu,lv,target)
    logp=scores.log_softmax(1)
    z=mu+epsilon*(.5*lv).exp()
    sampled=prior.log_joint(z).argmax(1)
    np.savez_compressed(path,analytic=logp.argmax(1).cpu().numpy(),sampled=sampled.cpu().numpy(),
        logp=logp.cpu().numpy(),target=target.cpu().numpy())
    return {"target_KL":float(kl),"target_argmax_agreement":float((logp.argmax(1)==target.argmax(1)).double().mean()),
            "model_sha256":e.model_sha(model,prior),"prediction_sha256":e.base.fingerprint(path)}


def fit(device):
    views=e.features_only(device)
    for seed in SEEDS:
        start_path=parent.OUT/"anchor0.1"/f"seed{seed}"
        cache=np.load(start_path/"fresh_E200.npz")
        reference=torch.load(e.ref.folder(seed,"path_original")/"latest_checkpoint.pt",map_location="cpu",weights_only=False)["records"]
        for arm,cfg in ARMS.items():
            out=folder(seed,arm);out.mkdir(parents=True,exist_ok=True)
            if (out/"complete.json").exists():continue
            model,prior,epsilon=e.ref.create_models(seed,views,device)
            network=list(model.encoders.parameters())+list(model.decoders.parameters())+[model.view_logits]
            opt=torch.optim.Adam([{"params":network,"lr":1e-4},{"params":list(prior.parameters()),"lr":.002}],eps=1e-4)
            cp=torch.load(start_path/"latest_checkpoint.pt",map_location="cpu",weights_only=False)
            model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"]);opt.load_state_dict(cp["optimizer"])
            target=torch.as_tensor(cache["r"] if cfg["target"]=="R" else np.exp(cache["logp"]),device=device)
            assert not target.requires_grad
            sha=e.base.tensor_sha(target)
            torch.set_rng_state(cp["cpu_rng"])
            if device.type=="cuda":torch.cuda.set_rng_state(cp["cuda_rng"],device)
            del cp
            history=[{"M_pass":0,**readout(model,prior,views,epsilon,target,out/"pass0.npz")}]
            records=[]
            for step in range(1,11):
                model.train();order=torch.randperm(len(target),device=device);noise=hashlib.sha256();parts=[]
                for ids in order.split(200):
                    opt.zero_grad(set_to_none=True)
                    base,_,_,rec,reg,ctx=e.base.loss_terms(model,prior,[v[ids] for v in views],target[ids],"em_only")
                    align=base.new_zeros(())
                    if cfg["alignment"]:
                        align,scores=posterior_kl(prior,ctx["mu"],ctx["lv"],target[ids])
                        # Independent algebra confirms exactly which existing term is strengthened.
                        identity=-torch.logsumexp(scores,dim=1).mean()+align
                        assert abs(float((identity-reg).detach()))<1e-7
                    total=base+cfg["alignment"]*align
                    assert torch.isfinite(total)
                    noise.update(ctx["noise"].detach().cpu().numpy().tobytes())
                    total.backward();torch.nn.utils.clip_grad_norm_(network,100.)
                    torch.nn.utils.clip_grad_norm_(prior.parameters(),100.);opt.step()
                    parts.append([float(rec.detach()),float(reg.detach()),float(align.detach())])
                record={"epoch":200+step,"order_sha256":e.base.tensor_sha(order),"all_training_epsilon_sha256":noise.hexdigest()}
                assert record==reference[200+step-1],(seed,arm,step,"M RNG mismatch")
                records.append(record)
                assert e.base.tensor_sha(target)==sha and target.grad is None
                if step in STEPS:
                    row={"M_pass":step,**readout(model,prior,views,epsilon,target,out/f"pass{step}.npz"),
                         "training_reconstruction":float(np.mean(parts,axis=0)[0])}
                    history.append(row)
            torch.save({"model":model.state_dict(),"prior":prior.state_dict(),"epsilon":epsilon.cpu()},out/"final10.pt")
            e.save(out/"complete.json",{"seed":seed,"arm":arm,"history":history,"records":records,
                "target_sha256":sha,"target_detached_unchanged":True,"labels_loaded":False})
            print({"seed":seed,"arm":arm,"initial_KL":history[0]["target_KL"],"final_KL":history[-1]["target_KL"]},flush=True)
            del model,prior,opt,network,target
            gc.collect();torch.cuda.empty_cache() if device.type=="cuda" else None


def report(device):
    protocol=e.read(OUT/"protocol.json")
    for path,sha in {**protocol["sources"],**protocol["inputs"]}.items():assert e.base.fingerprint(Path(path))==sha
    views,truth=e.ref.read_data("uci6",device)
    rows=[]
    for seed in SEEDS:
        common=None
        for arm in ARMS:
            out=folder(seed,arm);run=e.read(out/"complete.json")
            if common is None:common=run["records"]
            else:assert run["records"]==common
            for value in run["history"]:
                path=out/f"pass{value['M_pass']}.npz";assert e.base.fingerprint(path)==value["prediction_sha256"]
                prediction=np.load(path)
                sampled=e.base.evaluate_labels(prediction["sampled"],truth)
                analytic=e.base.evaluate_labels(prediction["analytic"],truth)
                target_metric=e.base.evaluate_labels(prediction["target"].argmax(1),truth)
                rows.append({"seed":seed,"arm":arm,**value,"sampled":sampled,"analytic":analytic,"target":target_metric})
            model,prior,epsilon=e.ref.create_models(seed,views,device)
            state=torch.load(out/"final10.pt",map_location="cpu",weights_only=False)
            model.load_state_dict(state["model"]);prior.load_state_dict(state["prior"])
            metrics=e.base.evaluate(model,prior,views,truth,epsilon)
            final=rows[-1]
            assert metrics["posterior_sampled_z"]==final["sampled"] and metrics["posterior_analytic"]==final["analytic"]
            assert e.model_sha(model,prior)==final["model_sha256"]
            del model,prior,state
    means={}
    lines=["# M步吸收固定E目标的短程对照", "",
        "每个种子从同一anchor0.1第200轮模型、优化器状态和随机状态开始。固定同一份E修正R连续做最多10次M；plain_target用原模型P作目标，作为仅延长训练对照。真实标签只在本报告中用于评价。", "",
        "额外alignment是KL(固定目标||当前模型解析后验P)，它本已包含于VaDE正则；额外项改变该部分权重，不是新增标签或对比关系。", "",
        "| 设置 | M遍历数 | 平均采样ACC% | 平均解析ACC% | 固定目标KL | 与目标最大概率类别一致率% |", "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        means[arm]={}
        for step in STEPS:
            group=[x for x in rows if x["arm"]==arm and x["M_pass"]==step]
            item={"sampled_ACC":float(np.mean([x["sampled"]["acc"] for x in group])),
                "analytic_ACC":float(np.mean([x["analytic"]["acc"] for x in group])),
                "target_KL":float(np.mean([x["target_KL"] for x in group])),
                "agreement":float(np.mean([x["target_argmax_agreement"] for x in group]))}
            means[arm][str(step)]=item
            lines.append(f"| {arm} | {step} | {100*item['sampled_ACC']:.3f} | {100*item['analytic_ACC']:.3f} | {item['target_KL']:.6f} | {100*item['agreement']:.3f} |")
    lines += ["", "这是固定目标的短程机制诊断，不能当成从头训练的最终结果；按标签选出的M权重和遍历数属于同数据开发选择。主比较应以相同步数的plain_target/hold_R/align各组为准。"]
    e.save(OUT/"summary.json",{"rows":rows,"means":means,"labels_in_training":False})
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    e.save(OUT/"AUDIT.json",{"passed":True,"final_models_recomputed":15,"saved_readouts":len(rows),"paired_M_rng":True})
    print(means,flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=["fit","report"])
    args=parser.parse_args();torch.set_num_threads(4);setup()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase=="fit":fit(device)
    else:report(device)


if __name__=="__main__":main()

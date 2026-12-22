"""UNSUPERVISED path-GMM pseudo-label relations, v2 paired graph order. Features-only training.

No ground-truth label is loaded until all fixed-budget training is finished.
Seeds are the previously user-requested historical high-score subset.
"""
from pathlib import Path
from itertools import combinations
import gc
import hashlib
import json
import shutil
import sys
import time

import numpy as np
from scipy.io import loadmat
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_fused_latent_original_seeds as ref
from experiments.run_cross_view_contrastive_path_vade import ProjectionHeads, evaluate
from experiments.run_local_consistency_path_vade import save_json, fingerprint
from vade_hcl_mvc.data import _minmax
from vade_hcl_mvc.evaluation import evaluate_labels

OUT = ROOT/"results/path_pseudo_contrastive_v2"
SEEDS = [6,5,7]
ARMS = ["pseudo_mu","pseudo_z","pseudo_projected"]
BATCH,EPOCHS,BETA,TEMPERATURE = 200,200,.5,.2


def read(path):return json.loads(path.read_text(encoding="utf-8"))


def folder(seed,arm):return OUT/arm/f"seed{seed}"


def features_only(device):
    # variable_names prevents MATLAB Y from entering the training process.
    data = loadmat(ref.HCL_ROOT/"data/handwritten.mat",variable_names=["X"])
    assert "Y" not in data
    cells = np.asarray(data["X"],dtype=object).reshape(-1)
    return [torch.as_tensor(_minmax(np.asarray(x,dtype=np.float32)),device=device) for x in cells]


def create(seed,arm,views,device):
    model,prior,epsilon = ref.create_models(seed,views,device)
    heads = None
    if arm=="pseudo_projected":
        devices = [device.index or 0] if device.type=="cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed+300001)
            heads = ProjectionHeads(len(views)).to(device)
    return model,prior,heads,epsilon


def projected_loss(embedding,pseudo):
    v,b,_ = embedding.shape
    pairs = list(combinations(range(v),2))
    a = torch.tensor([p[0] for p in pairs],device=embedding.device)
    c = torch.tensor([p[1] for p in pairs],device=embedding.device)
    values = torch.cat([embedding[a],embedding[c]],dim=1)
    logits = torch.bmm(values,values.transpose(1,2))/TEMPERATURE
    y = pseudo.repeat(2)
    not_self = ~torch.eye(2*b,device=embedding.device,dtype=torch.bool)
    positive = (y[:,None]==y[None,:]) & not_self
    numerator = logits.masked_fill(~positive[None],0.).sum(2)/positive.sum(1)[None]
    denominator = logits.exp().masked_fill(~not_self[None],0.).sum(2)
    return (denominator.log()-numerator).mean()


def loss_terms(model,prior,heads,batch,arm):
    """The relation source is gamma.argmax, never a dataset label argument."""
    means,_,_,mu,lv = model.encode(batch)
    noise = torch.randn_like(mu)
    z = mu+noise*(.5*lv).exp()
    reconstruction = sum(F.mse_loss(d(z),x,reduction="none").sum(1).mean() for d,x in zip(model.decoders,batch))
    gamma = prior.responsibilities(z)
    regularizer = prior.vae_regularizer(mu,lv,gamma)
    base = reconstruction+.1*regularizer
    pseudo = gamma.detach().argmax(1)
    if arm=="baseline_replay":
        cl = base.new_zeros(())
    elif arm=="pseudo_projected":
        cl = projected_loss(heads(means),pseudo)
    else:
        source = mu if arm=="pseudo_mu" else z
        cl,_ = ref.short.direct_supcon(source,pseudo,TEMPERATURE)
    return base+BETA*cl,base,cl,reconstruction,regularizer,{
        "noise":noise,"pseudo":pseudo,"gamma":gamma.detach(),"mu":mu,"z":z}


@torch.no_grad()
def fixed_objective(model,prior,heads,views,arm,seed,device):
    devices = [device.index or 0] if device.type=="cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed+80001)
        gen = torch.Generator(device="cpu").manual_seed(seed+70001)
        order = torch.randperm(len(views[0]),generator=gen).to(device)
        values = []
        model.eval()
        if heads is not None:heads.eval()
        for ids in order.split(BATCH):
            total,base,cl,rec,reg,_ = loss_terms(model,prior,heads,[v[ids] for v in views],arm)
            values.append(torch.stack([total,base,rec,reg,cl]))
        mean = torch.stack(values).mean(0).cpu().tolist()
    return dict(zip(["total","base","reconstruction","regularizer","contrastive"],mean))


def checkpoint(path,model,prior,heads,optimizer,epsilon,epoch,history,records,device):
    tmp = path.with_suffix(".tmp")
    torch.save({"model":model.state_dict(),"prior":prior.state_dict(),
        "projection":heads.state_dict() if heads is not None else None,"optimizer":optimizer.state_dict(),
        "eval_epsilon":epsilon.cpu(),"epoch":epoch,"history":history,"records":records,
        "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(device) if device.type=="cuda" else None},tmp)
    tmp.replace(path)


def train(seed,arm,device):
    output = folder(seed,arm);output.mkdir(parents=True,exist_ok=True)
    target = 100 if arm=="baseline_replay" else EPOCHS
    if (output/"TRAINING_COMPLETE.json").exists():return
    views = features_only(device)
    model,prior,heads,epsilon = create(seed,arm,views,device)
    network = list(model.encoders.parameters())+list(model.decoders.parameters())+[model.view_logits]
    groups = [{"params":network,"lr":1e-4},{"params":list(prior.parameters()),"lr":.002}]
    if heads is not None:groups.append({"params":list(heads.parameters()),"lr":1e-4})
    optimizer = torch.optim.Adam(groups,eps=1e-4)
    cp_path = output/"latest_checkpoint.pt"
    history,records,epoch_start = [],[],0
    if cp_path.exists():
        cp = torch.load(cp_path,map_location="cpu",weights_only=False)
        model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"])
        if heads is not None:heads.load_state_dict(cp["projection"])
        optimizer.load_state_dict(cp["optimizer"])
        epoch_start,history,records = cp["epoch"],cp["history"],cp["records"]
        torch.set_rng_state(cp["cpu_rng"])
        if device.type=="cuda":torch.cuda.set_rng_state(cp["cuda_rng"],device)
        del cp
    baseline = torch.load(ref.folder(seed,"path_original")/"latest_checkpoint.pt",map_location="cpu",weights_only=False)
    baseline_records = baseline["records"];del baseline
    start = time.perf_counter()
    for epoch in range(epoch_start+1,target+1):
        model.train()
        if heads is not None:heads.train()
        order = torch.randperm(len(views[0]),device=device)
        noise_digest = hashlib.sha256();parts = [];counts = torch.zeros(10,dtype=torch.long,device=device)
        valid,positive_positions = 0,0
        for batch_index,ids in enumerate(order.split(BATCH)):
            optimizer.zero_grad(set_to_none=True)
            total,base,cl,rec,reg,ctx = loss_terms(model,prior,heads,[v[ids] for v in views],arm)
            assert torch.isfinite(total)
            noise_digest.update(ctx["noise"].detach().cpu().numpy().tobytes())
            pseudo = ctx["pseudo"]
            eq = pseudo[:,None]==pseudo[None,:]
            num_pos = eq.sum(1)-1
            valid += int((num_pos>0).sum());positive_positions += int(num_pos.sum())
            counts += torch.bincount(pseudo,minlength=10)
            if batch_index==0 and epoch in [1,100,200]:
                np.savez_compressed(output/f"relation_trace{epoch}.npz",sample_ids=ids.cpu().numpy(),
                    pseudo=pseudo.cpu().numpy(),gamma=ctx["gamma"].cpu().numpy())
            total.backward()
            torch.nn.utils.clip_grad_norm_(network,100.)
            torch.nn.utils.clip_grad_norm_(prior.parameters(),100.)
            if heads is not None:torch.nn.utils.clip_grad_norm_(heads.parameters(),100.)
            optimizer.step();parts.append(torch.stack([total.detach(),rec.detach(),reg.detach(),cl.detach()]))
        canonical = {"epoch":epoch,"order_sha256":hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest(),
                     "all_training_epsilon_sha256":noise_digest.hexdigest()}
        assert canonical==baseline_records[epoch-1],(seed,arm,epoch,"paired_rng")
        records.append(canonical)
        if epoch<=100 and epoch%10==0:
            for group in optimizer.param_groups:group["lr"]*=.9
        if epoch==1 or epoch%10==0:
            objective = fixed_objective(model,prior,heads,views,arm,seed,device)
            mean = torch.stack(parts).mean(0).cpu().tolist()
            history.append({"epoch":epoch,"fixed_objective":objective,"training_total":mean[0],
                "training_reconstruction":mean[1],"training_regularizer":mean[2],"training_contrastive":mean[3],
                "pseudo_cluster_counts":counts.cpu().tolist(),"valid_anchors":valid,
                "mean_same_pseudo_other_ids":positive_positions/len(views[0])})
            save_json(output/"progress.json",{"seed":seed,"arm":arm,"epoch":epoch,"target":target,"history":history})
            if epoch==1 or epoch%50==0:
                print({"seed":seed,"arm":arm,"epoch":epoch,"loss":round(objective["total"],5),
                       "pseudo_counts":counts.cpu().tolist(),"seconds":round(time.perf_counter()-start,1)},flush=True)
        if epoch%100==0:
            checkpoint(cp_path,model,prior,heads,optimizer,epsilon,epoch,history,records,device)
            torch.save({"model":model.state_dict(),"prior":prior.state_dict(),"projection":heads.state_dict() if heads is not None else None,
                "eval_epsilon":epsilon.cpu(),"history":list(history)},output/f"epoch{epoch}.pt")
    if arm=="baseline_replay":
        old = torch.load(ref.folder(seed,"path_original")/"final.pt",map_location="cpu",weights_only=False)
        assert all(torch.equal(t.cpu(),old["model"][k]) for k,t in model.state_dict().items())
        assert all(torch.equal(t.cpu(),old["prior"][k]) for k,t in prior.state_dict().items())
    save_json(output/"TRAINING_COMPLETE.json",{"epochs":target,"training_used_features_X_only":True,
        "ground_truth_never_loaded_during_training":True,"all_actual_orders_and_epsilon_paired":True})
    del model,prior,heads,optimizer,network,views
    gc.collect();torch.cuda.empty_cache() if device.type=="cuda" else None


def evaluate_after_training(device):
    # This gate guarantees ground truth becomes available only after ALL runs.
    assert all((folder(s,a)/"TRAINING_COMPLETE.json").exists() for s in SEEDS for a in ARMS)
    assert (folder(SEEDS[0],"baseline_replay")/"TRAINING_COMPLETE.json").exists()
    truth = np.asarray(loadmat(ref.HCL_ROOT/"data/handwritten.mat",variable_names=["Y"])["Y"]).reshape(-1).astype(np.int64)
    views = features_only(device)
    original_views,original_truth = ref.read_data("uci6",device)
    assert np.array_equal(truth,original_truth)
    assert all(torch.equal(a,b) for a,b in zip(views,original_views))
    del original_views
    protocol = read(OUT/"protocol.json")
    for key in ["sources","reference_sha256"]:
        assert all(fingerprint(Path(p))==h for p,h in protocol[key].items())
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            output = folder(seed,arm)
            for epoch in [100,200]:
                model,prior,heads,epsilon = create(seed,arm,views,device)
                cp = torch.load(output/f"epoch{epoch}.pt",map_location="cpu",weights_only=False)
                model.load_state_dict(cp["model"]);prior.load_state_dict(cp["prior"])
                if heads is not None:heads.load_state_dict(cp["projection"])
                actual = evaluate(model,prior,views,truth,epsilon)
                objective = fixed_objective(model,prior,heads,views,arm,seed,device)
                assert objective==cp["history"][-1]["fixed_objective"]
                pred_folder = output/f"epoch{epoch}"
                ref.short.save_predictions(pred_folder,model,prior,views,truth,epsilon)
                pred = np.load(pred_folder/"predictions.npz")
                for key,mode in [("sampled","posterior_sampled_z"),("analytic","posterior_analytic")]:
                    assert evaluate_labels(pred[key],truth)==actual[mode]
                trace = np.load(output/f"relation_trace{epoch}.npz")
                pseudo = trace["gamma"].argmax(1)
                assert np.array_equal(pseudo,trace["pseudo"])
                offdiag = ~np.eye(len(pseudo),dtype=bool)
                positive = (pseudo[:,None]==pseudo[None,:]) & offdiag
                negative = (pseudo[:,None]!=pseudo[None,:]) & offdiag
                assert np.all((positive|negative)==offdiag) and not (positive&negative).any()
                y = truth[trace["sample_ids"]]
                actual_same = y[:,None]==y[None,:]
                diagnosis = {"post_training_only":True,"relation_source_verified_gamma_argmax":True,
                    "positive_positions":int(positive.sum()),"negative_positions":int(negative.sum()),
                    "positive_true_same_class_fraction":float(actual_same[positive].mean()) if positive.any() else None,
                    "negative_true_same_class_fraction":float(actual_same[negative].mean()) if negative.any() else None}
                result = {"complete":True,"seed":seed,"arm":arm,"epochs":epoch,"final":actual,
                    "fixed_objective":objective,"history":cp["history"],"relation_diagnosis":diagnosis,
                    "training_ground_truth_access":False,
                    "convergence":ref.long.convergence(cp["history"],arm,epoch)}
                save_json(output/f"epoch{epoch}.json",result)
                rows.append({"seed":seed,"arm":arm,"epoch":epoch,"final":actual,"relation_diagnosis":diagnosis})
                del model,prior,heads,cp
            cp = torch.load(output/"latest_checkpoint.pt",map_location="cpu",weights_only=False)
            baseline = torch.load(ref.folder(seed,"path_original")/"latest_checkpoint.pt",map_location="cpu",weights_only=False)
            assert cp["records"]==baseline["records"][:EPOCHS]
            del cp,baseline
    save_json(OUT/"FINAL_AUDIT.json",{"passed":True,"models_recomputed":len(rows),
        "all_training_completed_before_Y_loaded":True,"feature_only_loader_matches_reference_exactly":True,
        "all_actual_orders_and_epsilon_paired":True,"baseline100_replayed_bitwise":True,
        "all_saved_relation_traces_match_path_gamma_argmax":True,"rows":rows})
    print({"audit_passed":True,"models":len(rows)},flush=True)


def report():
    names = {"path_original":"无对比路径VaDE","pseudo_mu":"路径伪标签＋融合μ","pseudo_z":"路径伪标签＋融合z",
             "pseudo_projected":"路径伪标签＋六视图投影头"}
    summary = {"seeds":SEEDS,"training_ground_truth_access":False,"fixed_budget":EPOCHS,"budgets":{}}
    lines = ["# 路径GMM伪标签构造正负对：无监督训练复测", "",
        "此目录是修正后的无监督训练。此前97.30%等使用真实类别构造关系的结果只属于标签辅助诊断，不是本方法的无监督成绩。范围纠正见../EXPERIMENT_SCOPE.md。", "",
        "## 实际训练流程", "",
        "六视图编码→融合μ/方差→采样一次z→路径GMM计算gamma→pseudo=argmax(gamma.detach())→同伪标签正例、异伪标签负例→联合VaDE与对比损失。伪标签每个训练批次动态重算，所有视图沿用同一样本的融合路径伪标签。无真实标签、近邻筛选或置信度阈值参与构对。", "",
        "直接μ/z每个ID一个融合表示，自身排除；没有同伪簇其他样本的锚点跳过。投影头沿用六个独立10→64→32头、L2归一化、15视图对，同ID另一视图为正例。z对比与重构/先验共用同一份z。", "",
        "总损失=重构+0.1×VaDE正则+0.5×对比，温度0.2，批次200。与之前基线的初始化、实际训练顺序和epsilon逐轮配对。前100轮学习率每10轮乘0.9，随后保持到200。按照用户200/300轮内结束的要求，本次预先固定200轮，不根据真实标签调参或选择停止轮次。", "",
        "训练读取MAT时仅加载X，全部固定预算训练结束后才加载Y，计算ACC/NMI/ARI和关系质量诊断。种子6/5/7是用户指定沿用的历史高分子集，带有历史评价选择偏差；不能代表新种子或其他数据集。", ""]
    for epoch in [100,200]:
        panel = {};summary["budgets"][str(epoch)] = panel
        lines += [f"## 同样{epoch}轮", "", "| 方法 | 采样ACC% | 解析ACC% | 采样NMI | 采样ARI | 相对基线(pp) |", "|---|---:|---:|---:|---:|---:|"]
        base_entries = [{"final":next(h for h in read(ref.folder(s,"path_original")/"epoch500.json")["history"] if h["epoch"]==epoch)} for s in SEEDS]
        base_mean = np.mean([r["final"]["posterior_sampled_z"]["acc"] for r in base_entries])
        for arm in ["path_original"]+ARMS:
            entries = base_entries if arm=="path_original" else [read(folder(s,arm)/f"epoch{epoch}.json") for s in SEEDS]
            mm = ref.summarize(entries);panel[arm] = mm
            a,b = mm["posterior_sampled_z"],mm["posterior_analytic"]
            lines.append(f"| {names[arm]} | {100*a['acc']['mean']:.3f} ± {100*a['acc']['std']:.3f} | {100*b['acc']['mean']:.3f} | {a['nmi']['mean']:.4f} | {a['ari']['mean']:.4f} | {100*(a['acc']['mean']-base_mean):+.3f} |")
        lines += ["", "| 种子 | 无对比% | μ伪标签% | z伪标签% | 投影头伪标签% |", "|---:|---:|---:|---:|---:|"]
        for i,seed in enumerate(SEEDS):
            vals = [base_entries[i]["final"]["posterior_sampled_z"]["acc"]]+[read(folder(seed,a)/f"epoch{epoch}.json")["final"]["posterior_sampled_z"]["acc"] for a in ARMS]
            lines.append(f"| {seed} | "+" | ".join(f"{100*v:.2f}" for v in vals)+" |")
        lines += [""]
    bests = {}
    for arm in ARMS:
        vals = [(read(folder(s,arm)/"epoch200.json")["final"]["posterior_sampled_z"]["acc"],s) for s in SEEDS]
        best = max(vals);bests[arm] = {"best_final_acc":best[0],"seed":best[1]}
    summary["best_final"] = bests
    lines += ["## 边界", "", "伪标签同簇不保证实际同类；此实验检验直接按当前路径GMM预测划对的效果。投影头版与直接融合版同时存在表示来源及视图对组织的差异。200轮为固定计算预算，不能称为已充分收敛。历史高分种子结论不能推广为所有对比学习有效或无效。", "",
        "FINAL_AUDIT.json验证18个模型的指标、固定目标及保存关系；基线100轮权重逐位重放通过。真实标签仅用于训练完成后的评价与诊断，没有用于划对、调β、过滤样本或选训练轮次。"]
    save_json(OUT/"summary.json",summary)
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print({"report":str(OUT/"REPORT.md"),"best_final":bests},flush=True)


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    files = [Path(__file__),Path(ref.__file__),Path(ref.short.__file__),
             ROOT/"experiments/run_cross_view_contrastive_path_vade.py",
             ref.HCL_ROOT/"vade_hcl_mvc/data.py",ref.HCL_ROOT/"vade_hcl_mvc/models/multiview_vade.py",
             ref.HCL_ROOT/"vade_hcl_mvc/models/deep_gmm_prior.py"]
    refs = [ref.OUT/"initials"/f"seed{s}.pt" for s in SEEDS]
    refs += [ref.folder(s,"path_original")/"latest_checkpoint.pt" for s in SEEDS]
    protocol = {"seeds":SEEDS,"arms":ARMS,"epochs":EPOCHS,"batch":BATCH,"beta":BETA,"temperature":TEMPERATURE,
        "training_data":"loadmat(variable_names=['X']); no Y available to train/loss",
        "pseudo_source":"current fused sampled-z path prior.responsibilities(z).detach().argmax(1)",
        "masks":"same pseudo positive; unequal pseudo negative; self excluded",
        "teacher_or_confidence_filter":False,"budget_selection_uses_ground_truth":False,
        "evaluation":"only after ALL fixed-budget training completes; original fused GMM sampled posterior primary",
        "historical_high_seed_selection_bias_disclosed":True,"prior_gold_runs_not_unsupervised":True,
        "sources":{str(p):fingerprint(p) for p in files},"reference_sha256":{str(p):fingerprint(p) for p in refs},
        "dataset_sha256":fingerprint(ref.HCL_ROOT/"data/handwritten.mat")}
    path = OUT/"protocol.json"
    if path.exists():assert read(path)==protocol,"Frozen protocol changed"
    else:save_json(path,protocol)
    for i,p in enumerate(files):
        q = OUT/"sources"/f"{i}_{p.name}";q.parent.mkdir(exist_ok=True);shutil.copy2(p,q)


def main():
    torch.set_num_threads(4);setup()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train(SEEDS[0],"baseline_replay",device)
    print({"baseline_replay":"bitwise_passed","no_ground_truth_loaded":True},flush=True)
    for seed in SEEDS:
        for arm in ARMS:train(seed,arm,device)
    evaluate_after_training(device);report()
    print({"status":"complete","epochs":EPOCHS,"training_ground_truth_access":False},flush=True)


if __name__=="__main__":main()

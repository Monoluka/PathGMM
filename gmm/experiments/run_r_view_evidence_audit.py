"""Extra view-evidence audit: leave-one-out fusion and raw-feature GMM.

Separate amendment because the original temperature/view probe is frozen.
Truth is only used in report; all component alignment and combination is blind.
"""
from pathlib import Path
import argparse
import shutil
import sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_r_temperature_view_probe as probe

d = probe.d
e = d.e
OUT = ROOT / "results/r_view_evidence_audit"


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = e.read(probe.OUT / "protocol.json")
    sources = [Path(__file__), Path(probe.__file__)]
    protocol = {"reason": "single-view q and fused prior need not share calibrated geometry; latent-GMM limitations do not establish lack of source-view information",
        "seeds": d.SEEDS, "source_models": "dynamic M200",
        "LOO": "same existing model, remove each view, renormalize original weights, score fused leave-one-out q with same prior",
        "raw": "per original feature view StandardScaler then unwhitened PCA min(32,d); full-cov10 GMM n_init5 max1000 tol1e-4 reg1e-4; random seed410000+view; fit ONCE shared for all3 seeds",
        "alignment": "each raw GMM aligned to corresponding seed's original fused P by soft-contingency Hungarian without truth",
        "readouts": "mean probabilities; hard vote ties by original P; selective override if alternative class wins at least4/5/6 of six votes; no true labels used in selector",
        "label_use": "report only; same-data exploratory diagnostic; any-view coverage is posthoc oracle",
        "sources": {**previous["sources"], **{str(p): e.base.fingerprint(p) for p in sources}},
        "inputs": previous["inputs"], "initials": previous["initials"], "data_sha256": previous["data_sha256"]}
    path = OUT / "protocol.json"
    if path.exists(): assert e.read(path) == protocol
    else:
        e.save(path, protocol); (OUT / "sources").mkdir(exist_ok=True)
        for p in sources: shutil.copy2(p, OUT / "sources" / p.name)
    for path, sha in {**protocol["sources"], **protocol["inputs"], **protocol["initials"]}.items():
        assert e.base.fingerprint(Path(path)) == sha
    assert e.base.fingerprint(e.ref.HCL_ROOT / "data/handwritten.mat") == protocol["data_sha256"]


@torch.no_grad()
def prepare(cache_only=False):
    device = torch.device("cpu")
    views = e.features_only(device)
    raw_file = OUT / "raw_unaligned.npz"
    if not raw_file.exists():
        probabilities = []; info = []
        for v, x in enumerate(views):
            with threadpool_limits(limits=2):
                scaled = StandardScaler().fit_transform(x.numpy().astype(np.float64))
                transformed = PCA(n_components=min(32, scaled.shape[1]), svd_solver="full").fit_transform(scaled)
                gm = GaussianMixture(**probe.GMM, random_state=410000+v).fit(transformed)
                probabilities.append(gm.predict_proba(transformed))
            info.append({"view": v, "dimensions": x.shape[1], "PCA_dimensions": transformed.shape[1],
                         "converged": bool(gm.converged_), "iterations": int(gm.n_iter_)})
            print({"raw_view_complete": v, "converged": bool(gm.converged_)}, flush=True)
        np.savez_compressed(raw_file, probabilities=np.stack(probabilities))
        e.save(OUT / "raw.json", {"GMMs": info, "output_sha256": e.base.fingerprint(raw_file), "labels_loaded": False})
    if cache_only:
        return
    with np.load(raw_file) as file: raw = file["probabilities"]
    for seed in d.SEEDS:
        path = OUT / f"seed{seed}.npz"
        if path.exists(): continue
        model, prior, _ = e.ref.create_models(seed, views, device)
        cp = torch.load(d.folder(seed, "dynamic") / "final200.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"])
        sha = e.model_sha(model, prior)
        means, logvars, weights, _, _ = model.encode(views)
        lp, _, _, _, _ = d.full.ORIGINAL_POSTERIOR(model, prior, views, need_consensus=False)
        # CPU inference can differ at roundoff from CUDA; use saved CUDA P for common baseline/alignment.
        with np.load(probe.trace_path(seed)) as file: fused_lp = file["logp"]
        assert np.array_equal(lp.argmax(1).numpy(), fused_lp.argmax(1))
        loo = []
        for v in range(6):
            denominator = 1.-weights[v]
            mu = sum(weights[j]*means[j] for j in range(6) if j != v)/denominator
            var = sum(weights[j]*logvars[j].exp() for j in range(6) if j != v)/denominator
            logits = prior.log_path_probabilities[None]-e.base.gaussian_kl_matrix(prior, mu, var.log())
            loo.append(logits.softmax(1).numpy())
        aligned = []
        for q in raw:
            source, target = linear_sum_assignment(-(q.T @ np.exp(fused_lp)))
            value = np.zeros_like(q); value[:, target] = q[:, source]; aligned.append(value)
        np.savez_compressed(path, logp=fused_lp, loo=np.stack(loo), raw=np.stack(aligned))
        assert e.model_sha(model, prior) == sha
        e.save(OUT / f"seed{seed}.json", {"labels_loaded": False, "model_unchanged": True,
            "output_sha256": e.base.fingerprint(path), "source_model_sha256": sha})
        print({"prepared_seed": seed}, flush=True)
    print({"prepare_complete": True, "labels_loaded": False}, flush=True)


def report():
    _, truth = e.ref.read_data("uci6", torch.device("cpu"))
    rows = []
    for seed in d.SEEDS:
        path = OUT / f"seed{seed}.npz"
        assert e.base.fingerprint(path) == e.read(OUT / f"seed{seed}.json")["output_sha256"]
        with np.load(path) as file: data = dict(file)
        lp = data["logp"]; pred = lp.argmax(1)
        mapping = d.full.probe.controls.alignment(pred, truth, 10)
        correct = mapping[pred] == truth
        for kind in ["loo", "raw"]:
            q = data[kind]; vp = q.argmax(2)
            good_views = mapping[vp] == truth[None]
            mean, vote = probe.combine(q, lp)
            counts = np.eye(10)[vp].sum(0)
            results = [("mean", mean), ("vote", vote)]
            for threshold in [4, 5, 6]:
                result = pred.copy()
                use = counts.max(1) >= threshold
                result[use] = vote[use]
                results.append((f"override{threshold}", result))
            row = {"seed": seed, "kind": kind, "raw_errors": int((~correct).sum()),
                "any_correct_on_errors": int((good_views.any(0) & ~correct).sum()),
                "three_correct_on_errors": int(((good_views.sum(0) >= 3) & ~correct).sum()),
                "four_correct_on_errors": int(((good_views.sum(0) >= 4) & ~correct).sum()),
                "view_acc": good_views.mean(1).tolist()}
            for name, value in results:
                good = mapping[value] == truth
                row[name] = {"acc": float(good.mean()), "corrected": int((good & ~correct).sum()),
                             "new_errors": int((~good & correct).sum()), "net_corrected": int(good.sum()-correct.sum())}
            rows.append(row)
    panels = {}
    lines = ["# 单视图证据补查：去视图融合与原始特征", "", "真实标签仅用于事后诊断；原始视图各自标准化/PCA32/GMM并以融合P软重合对齐；不使用真实标签对齐。未进行完整模型训练。", "",
             "| 来源 | 原P错分次数 | 至少1个读出正确 | 至少3个正确 | 至少4个正确 |", "|---|---:|---:|---:|---:|"]
    for kind in ["loo", "raw"]:
        group = [x for x in rows if x["kind"] == kind]
        item = {k: sum(x[k] for x in group) for k in ["raw_errors", "any_correct_on_errors", "three_correct_on_errors", "four_correct_on_errors"]}
        panels[kind] = item
        lines.append(f"| {kind} | {item['raw_errors']} | {item['any_correct_on_errors']} | {item['three_correct_on_errors']} | {item['four_correct_on_errors']} |")
    lines += ["", "| 来源 | 无标签组合规则 | 平均ACC% | 纠正 | 新增错误 | 净纠正 |", "|---|---|---:|---:|---:|---:|"]
    for kind in ["loo", "raw"]:
        group = [x for x in rows if x["kind"] == kind]
        for method in ["mean", "vote", "override4", "override5", "override6"]:
            panel = {k: sum(x[method][k] for x in group) for k in ["corrected", "new_errors", "net_corrected"]}
            panel["mean_acc"] = float(np.mean([x[method]["acc"] for x in group]))
            panels[kind][method] = panel
            lines.append(f"| {kind} | {method} | {100*panel['mean_acc']:.3f} | {panel['corrected']} | {panel['new_errors']} | {panel['net_corrected']} |")
    lines += ["", "loo的六个读出共享五个输入视图，因此高度相关，不等于六份独立证据。raw的六个GMM只拟合一次，三个种子仅影响对齐。至少一个读出正确是oracle覆盖；不能按真实标签逐样本挑选视图。", "", "直接使用融合GMM判断单视图q不是经校准的单视图分类器；其差结果不能证明原始视图没有信息。原始视图本轮仅检验上述一种GMM读出，不代表所有单视图方法。"]
    (OUT / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    e.save(OUT / "summary.json", {"rows": rows, "panels": panels, "labels_only_in_report": True})
    print({"panels": panels}, flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("phase", choices=["prepare", "report"])
    args = parser.parse_args(); torch.set_num_threads(2); setup()
    if args.phase == "prepare": prepare()
    else: report()


if __name__ == "__main__": main()

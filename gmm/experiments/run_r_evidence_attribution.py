"""Frozen-model component ablation and 200/300 evidence substitutions.

All168 E optimizations use saved X-only evidence, never truth. Report-only
labels attribute gains/errors. No old models or sources are modified.
"""
from pathlib import Path
import argparse
import itertools
import shutil
import sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_r_refresh_interval as parent

r, d, e = parent.r, parent.d, parent.e
OUT = ROOT / "results/r_evidence_attribution"
CONTEXTS = ["consensus200", "consensus250", "consensus300", "eta1_300", "every5_250"]
BITS3 = list(itertools.product([0, 1], repeat=3))
BITS4 = list(itertools.product([0, 1], repeat=4))


def source(context, seed):
    if context == "consensus200": return parent.screen.source(seed, "fresh_E200.npz")
    if context in ["consensus250", "consensus300"]:
        return parent.old.CONTROL / f"seed{seed}" / f"fresh_E{context[-3:]}.npz"
    if context == "eta1_300": return parent.old.OUT / "eta1" / f"seed{seed}/fresh_E300.npz"
    return parent.folder(seed, .5, 5) / "fresh_E250.npz"


def load(context, seed):
    with np.load(source(context, seed)) as file: return dict(file)


def setup():
    r.setup(); OUT.mkdir(parents=True, exist_ok=True)
    previous = e.read(parent.OUT / "protocol.json")
    paths = [source(context, seed) for context in CONTEXTS for seed in d.SEEDS]
    sources = [Path(__file__), Path(parent.__file__)]
    protocol = {
        "seeds": d.SEEDS, "frozen_contexts": CONTEXTS,
        "ablation": "all2^3 combinations raw-view anchor V, positive SKL graph G, negative overlap N; model logP always retained; fixed same pairs within each context; removed relation has zero edges and surviving relation normalization unchanged",
        "time_substitution": "all2^4 combinations logP/raw-view alignment/positive pairs/negative pairs from consensus200 or300; canonical cluster coordinates aligned by soft Hungarian P300.T@P200 without labels",
        "gate": "raw gate re-evaluated against chosen logP; vote distributions from selected aligned raw source; rawGMM fixed; SKL.3 anchor.1 neg1 unchanged",
        "optimizer": "same frozen row solver, standard tolerance1e-5; full ablation must exactly reproduce saved baseline; row residual independently checked; objective retained before/after",
        "labels_in_fit": False, "labels_in_report": "same-data development, per-case error diagnosis only; no true-label edge filtering or model updates",
        "followthrough_gate": "a nonfull V/G/N configuration must gain at least6 net correct of6000 (+.1pp) over full at BOTH consensus200 and300, with no seed worse at either stage, all E converged; choose highest200 mean then fewer removals then lexicographic. Only if passes validate same original200->300 full E/M with unchanged M eta.5 and paired RNG",
        "budget": "120 ablation E solves (5contexts*3seeds*8) plus48 cross-time E solves (3seeds*16); no M training in initial screen",
        "interpretation": "conditional E interventions with fixed models; cannot infer full trained-method gain or global causal root; no heldout claim",
        "sources": {**previous["sources"], **{str(p): e.base.fingerprint(p) for p in sources}},
        "inputs": {**previous["inputs"], **{str(p): e.base.fingerprint(p) for p in paths}}, "data_sha256": previous["data_sha256"]}
    path = OUT / "protocol.json"
    if path.exists(): assert e.read(path) == protocol, "Attribution source frozen"
    else:
        e.save(path, protocol); (OUT / "sources").mkdir(exist_ok=True)
        for p in sources: shutil.copy2(p, OUT / "sources" / p.name)
    for path, expected in {**protocol["sources"], **protocol["inputs"]}.items():
        assert e.base.fingerprint(Path(path)) == expected, path
    assert e.base.fingerprint(e.ref.HCL_ROOT / "data/handwritten.mat") == protocol["data_sha256"]
    return protocol


def make_trace(logp, raw, positive, negative, use_views=True):
    anchor, gate = r.screen.adjusted_anchor(logp, raw, r.CONFIG) if use_views else (logp.copy(), np.zeros(len(logp), bool))
    trace = {"logp": anchor, "agreement": np.zeros(len(logp), np.int64)}
    for name, old in [("pos", positive), ("neg", negative)]:
        for key in ["src", "dst", "weight"]:
            trace[f"{name}_{key}"] = old[f"{name}_{key}"].copy() if old is not None else np.empty(0, np.float64 if key == "weight" else np.int64)
    return trace, gate


def solve_save(dest, trace, original_logp, metadata, expected=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.with_suffix(".json").exists(): return
    inferred, stats = r.ORIGINAL_SOLVE(trace)
    residual = d.full.probe.row_residual(np.log(np.maximum(inferred, 1e-300)), trace["logp"],
        d.full.probe.operators(trace), d.full.solver.CONFIG)
    assert abs(residual-stats["residual"]) < 1e-9
    if expected is not None:
        assert np.allclose(inferred, expected, atol=1e-12, rtol=1e-12)
        assert np.array_equal(inferred.argmax(1), expected.argmax(1))
    np.savez_compressed(dest.with_suffix(".npz"), r=inferred, original_logp=original_logp, **trace)
    e.save(dest.with_suffix(".json"), {**metadata, "stats": stats, "independent_residual": residual,
        "baseline_replayed": expected is not None, "labels_loaded": False,
        "output_sha256": e.base.fingerprint(dest.with_suffix(".npz"))})


def canonical_times(seed):
    before, after = load("consensus200", seed), load("consensus300", seed)
    rows, cols = linear_sum_assignment(-(np.exp(after["logp"]).T @ np.exp(before["logp"])))
    canonical = after.copy(); canonical["logp"] = np.empty_like(after["logp"]); canonical["r"] = np.empty_like(after["r"])
    canonical["logp"][:, cols] = after["logp"][:, rows]; canonical["r"][:, cols] = after["r"][:, rows]
    raw = [r.align_raw(t["logp"])[0] for t in [before, canonical]]
    return [before, canonical], raw, {"source_columns": rows.tolist(), "canonical_columns": cols.tolist(),
        "identity": bool(np.array_equal(rows, cols)), "true_labels_used": False}


def fit():
    for context in CONTEXTS:
        for seed in d.SEEDS:
            data = load(context, seed); raw, _ = r.align_raw(data["logp"])
            for v, g, n in BITS3:
                name = f"V{v}G{g}N{n}"
                trace, gate = make_trace(data["logp"], raw, data if g else None, data if n else None, bool(v))
                solve_save(OUT / context / f"seed{seed}" / name, trace, data["logp"],
                    {"context": context, "seed": seed, "variant": name, "bits": [v,g,n], "gated_rows": int(gate.sum())},
                    expected=data["r"] if (v,g,n) == (1,1,1) else None)
            print({"ablation_complete": context, "seed": seed, "labels_loaded": False}, flush=True)
    for seed in d.SEEDS:
        times, raw, mapping = canonical_times(seed)
        e.save(OUT / f"time_alignment_seed{seed}.json", mapping)
        for p, v, g, n in BITS4:
            name = f"P{p}V{v}G{g}N{n}"
            trace, gate = make_trace(times[p]["logp"], raw[v], times[g], times[n])
            expected = times[p]["r"] if p == v == g == n else None
            solve_save(OUT / "time_swap" / f"seed{seed}" / name, trace, times[p]["logp"],
                {"context": "time_swap", "seed": seed, "variant": name, "bits": [p,v,g,n], "gated_rows": int(gate.sum())}, expected=expected)
        print({"time_swap_complete": seed, "labels_loaded": False}, flush=True)
    print({"fit_complete": True, "E_optimizations": 168, "labels_loaded": False}, flush=True)


def report():
    assert len(list(OUT.glob("*/seed*/*.json"))) == 168
    _, truth = e.ref.read_data("uci6", torch.device("cpu")); rows = []; masks = {}; checks = []
    for context in CONTEXTS+["time_swap"]:
        for seed in d.SEEDS:
            reference = load("consensus200" if context == "time_swap" else context, seed)
            mapping = d.full.probe.controls.alignment(reference["logp"].argmax(1), truth, 10)
            original_good = mapping[reference["logp"].argmax(1)] == truth
            full_name = "P1V1G1N1" if context == "time_swap" else "V1G1N1"
            with np.load(OUT / context / f"seed{seed}" / f"{full_name}.npz") as f: full_good = mapping[f["r"].argmax(1)] == truth
            paths = sorted((OUT / context / f"seed{seed}").glob("*.json"))
            for path in paths:
                meta = e.read(path)
                assert e.base.fingerprint(path.with_suffix(".npz")) == meta["output_sha256"]
                with np.load(path.with_suffix(".npz")) as file: data = dict(file)
                after = data["r"].argmax(1); good = mapping[after] == truth
                metric = e.base.evaluate_labels(after, truth)
                assert abs(metric["acc"]-good.mean()) < 1e-12, "Hungarian mapping drift"
                row = {**meta, "metric": metric, "fixed_mapping_ACC": float(good.mean()),
                    "corrected_vs_P_reference": int((~original_good & good).sum()), "new_errors_vs_P_reference": int((original_good & ~good).sum()),
                    "full_errors_fixed": int((~full_good & good).sum()), "full_correct_lost": int((full_good & ~good).sum())}
                masks[(context,seed,meta["variant"])] = good
                rows.append(row)
                checks.append({"file": str(path), "converged": meta["stats"]["converged"], "residual": meta["independent_residual"]})
    panels = {}; lines = ["# R错误来源：固定模型诊断", "", "V=原始视图共识anchor，G=正邻居SKL，N=负邻居重叠。0表示关闭，1表示保留；原始模型P始终保留。每个上下文固定同一模型、同一候选对，真实标签只在全部168次E优化完成后用于本报告。以下均为R读出，不是新训练模型ACC。", "",
        "| 上下文 | V/G/N | R平均ACC% | 相对P纠正/新增错误 | 修复完整R错误/丢失完整R正确 |", "|---|---|---:|---|---|"]
    for context in CONTEXTS+["time_swap"]:
        variants = sorted({x["variant"] for x in rows if x["context"] == context})
        panels[context] = {}
        for variant in variants:
            group = [x for x in rows if x["context"] == context and x["variant"] == variant]
            x = {"ACC": float(np.mean([z["metric"]["acc"] for z in group])), "per_seed": [z["metric"]["acc"] for z in group],
                "all_converged": all(z["stats"]["converged"] for z in group),
                **{k: sum(z[k] for z in group) for k in ["corrected_vs_P_reference", "new_errors_vs_P_reference", "full_errors_fixed", "full_correct_lost"]}}
            panels[context][variant] = x
            if context != "time_swap":
                lines.append(f"| {context} | {variant} | {100*x['ACC']:.3f} | {x['corrected_vs_P_reference']}/{x['new_errors_vs_P_reference']} | {x['full_errors_fixed']}/{x['full_correct_lost']} |")
    eligible = []
    for variant in panels["consensus200"]:
        if variant == "V1G1N1": continue
        passed = True
        for context in ["consensus200", "consensus300"]:
            a, b = panels[context][variant], panels[context]["V1G1N1"]
            passed &= a["all_converged"] and a["ACC"] >= b["ACC"]+.001-1e-12 and all(x >= y-1e-12 for x,y in zip(a["per_seed"],b["per_seed"]))
        if passed: eligible.append(variant)
    eligible.sort(key=lambda name: (-round(panels["consensus200"][name]["ACC"],12), name.count("0"), name))
    selected = eligible[0] if eligible else None
    lines += ["", "## 200/300轮证据交叉替换", "", "P/V/G/N的0表示来自200轮，1表示来自300轮，所有约束均启用。V只切换原始视图GMM到类别空间的对齐，gate仍对选中的P重算。类别坐标通过无标签软列联Hungarian对齐到200轮。固定证据的条件干预不能直接当成完整训练收益。", "",
        "| P/V/G/N来源 | R平均ACC% | 相对完整300R修复/损失 |", "|---|---:|---|"]
    for name, x in panels["time_swap"].items():
        lines.append(f"| {name} | {100*x['ACC']:.3f} | {x['full_errors_fixed']}/{x['full_correct_lost']} |")
    # Which current components can rescue each E-introduced error when removed?
    error_cases = []
    for context in CONTEXTS:
        for seed in d.SEEDS:
            reference = load(context,seed); mapping = d.full.probe.controls.alignment(reference["logp"].argmax(1),truth,10)
            pg = mapping[reference["logp"].argmax(1)] == truth
            full = masks[(context,seed,"V1G1N1")]
            for index in np.flatnonzero(pg & ~full):
                rescued = [name for name in ["V0G1N1","V1G0N1","V1G1N0"] if masks[(context,seed,name)][index]]
                error_cases.append({"context":context,"seed":seed,"sample_index":int(index),"rescued_by_single_removal":rescued,
                    "model_confidence":float(np.exp(reference["logp"][index]).max())})
    e.save(OUT / "summary.json", {"rows": rows, "panels": panels, "eligible": eligible, "selected_for_EM": selected,
        "introduced_error_cases": error_cases, "labels_in_training": False})
    lines += ["", f"预设完整训练验证门槛：同时在共识200/300上比完整R提高至少0.1个百分点，两个阶段各种子均不退化。满足者：{eligible}；选中：{selected}。候选选择属于同数据开发，不是独立测试。", "",
        "关闭组件可能同时减少错误和丢失有用纠错，应看净变化及交互；同一错误可被多种移除修复，不能强制分配给唯一原因。跨时间交换同时固定其他证据，仅定位条件影响，不证明全局根因或对应训练过程的因果贡献。"]
    (OUT / "REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    e.save(OUT / "FINAL_AUDIT.json", {"passed": True, "E_optimizations": len(rows), "unconverged":sum(not x["converged"] for x in checks),
        "max_residual":max(x["residual"] for x in checks), "baselines_replayed":sum(x["baseline_replayed"] for x in rows),
        "all_saved_outputs_SHA_verified":True,"all_residuals_independently_checked":True,"checks":checks,"model_updates":False})
    print({"selected_for_EM":selected,"ablation_panels":{k:v for k,v in panels.items() if k!="time_swap"},"time_swap":panels["time_swap"]},flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=["fit","report"])
    args=parser.parse_args();torch.set_num_threads(2);setup()
    if args.phase=="fit":fit()
    else:report()


if __name__=="__main__":main()

"""Inject raw-view consensus into the E anchor only on disagreements.

Fixed-model development screen. All proposals/solves are label-free; report
uses truth only to evaluate candidates and gate any later full EM work.
"""
from pathlib import Path
import argparse
import shutil
import sys
import numpy as np
from scipy.special import logsumexp
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_r_temperature_view_probe as probe
from experiments import run_r_view_evidence_audit as evidence

d = probe.d
e = d.e
OUT = ROOT / "results/r_raw_view_e_step"
VARIANTS = {"baseline": {"votes": 7, "mix": 0.}}
VARIANTS.update({f"votes{v}_mix{m:g}": {"votes": v, "mix": m}
                 for v in [4, 5, 6] for m in [.5, .75, 1.]})


def adjusted_anchor(logp, q, config):
    # q must already be aligned to the fused class IDs WITHOUT truth.
    counts = np.eye(logp.shape[1])[q.argmax(2)].sum(0)
    winner = counts.argmax(1)
    gate = (counts.max(1) >= config["votes"]) & (winner != logp.argmax(1))
    anchor = logp.copy()
    consensus = (counts + .1) / (q.shape[0] + .1*logp.shape[1])
    mixed = (1.-config["mix"])*np.exp(logp[gate]) + config["mix"]*consensus[gate]
    anchor[gate] = np.log(mixed)
    return anchor, gate


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = e.read(evidence.OUT / "protocol.json")
    sources = [Path(__file__), Path(evidence.__file__)]
    inputs = [evidence.OUT / "raw_unaligned.npz", evidence.OUT / "summary.json"]
    inputs += [evidence.OUT / f"seed{s}.npz" for s in d.SEEDS]
    protocol = {"seeds": d.SEEDS, "variants": VARIANTS, "E": "same anchor.1 SKL.3 neg1, pairs frozen from original P",
        "gate": "at least4/5/6 raw feature GMM hard predictions agree AND winner differs from original fused P; no truth",
        "anchor": "only gated rows replace P by (1-mix)P+mix*(vote_counts+.1)/7; other rows bitwise unchanged",
        "why": "raw vote5 corrected10/new2 vs original P in prior diagnostic; evaluate E integration without claiming heldout validation",
        "followthrough_gate": "at least6 extra net correct predictions vs baseline R across6000 (+.1pp), no seed lower; choose highest mean then larger vote requirement then smaller mix; late M101:200 initialized at archived dynamic100; optional300 if200 beneficial",
        "labels_in_fit": False, "model_updates": False,
        "sources": {**previous["sources"], **{str(p): e.base.fingerprint(p) for p in sources}},
        "inputs": {**previous["inputs"], **{str(p): e.base.fingerprint(p) for p in inputs}},
        "initials": previous["initials"], "data_sha256": previous["data_sha256"]}
    path = OUT / "protocol.json"
    if path.exists(): assert e.read(path) == protocol
    else:
        e.save(path, protocol); (OUT / "sources").mkdir(exist_ok=True)
        for p in sources: shutil.copy2(p, OUT / "sources" / p.name)
    for path, sha in {**protocol["sources"], **protocol["inputs"], **protocol["initials"]}.items():
        assert e.base.fingerprint(Path(path)) == sha
    assert e.base.fingerprint(e.ref.HCL_ROOT / "data/handwritten.mat") == protocol["data_sha256"]


def fit():
    for seed in d.SEEDS:
        dest = OUT / f"seed{seed}"; dest.mkdir(exist_ok=True)
        with np.load(probe.trace_path(seed)) as file: trace = dict(file)
        with np.load(evidence.OUT / f"seed{seed}.npz") as file:
            assert np.array_equal(file["logp"], trace["logp"])
            q = file["raw"]
        for name, config in VARIANTS.items():
            if (dest / f"{name}.json").exists(): continue
            lp, gate = adjusted_anchor(trace["logp"], q, config)
            assert np.array_equal(lp[~gate], trace["logp"][~gate])
            r, stats = d.full.solver.solve({**trace, "logp": lp}); assert stats["converged"]
            if name == "baseline": assert np.array_equal(r, trace["r"])
            path = dest / f"{name}.npz"
            np.savez_compressed(path, r=r, logp=lp, gate=gate)
            e.save(dest / f"{name}.json", {"seed": seed, "variant": name, "stats": stats,
                "gated": int(gate.sum()), "labels_loaded": False, "sha256": e.base.fingerprint(path)})
        print({"fitted_seed": seed, "variants": len(VARIANTS)}, flush=True)


def report():
    _, truth = e.ref.read_data("uci6", torch.device("cpu"))
    rows = []
    for seed in d.SEEDS:
        with np.load(probe.trace_path(seed)) as file: trace = dict(file)
        positive = d.full.probe.controls.pair_arrays(trace, "pos")
        for name, config in VARIANTS.items():
            dest = OUT / f"seed{seed}"; meta = e.read(dest / f"{name}.json")
            assert e.base.fingerprint(dest / f"{name}.npz") == meta["sha256"]
            with np.load(dest / f"{name}.npz") as file: r = file["r"]
            diag = d.full.probe.controls.diagnose(trace["logp"], r, positive, truth, False)
            rows.append({"seed": seed, "variant": name, "gated": meta["gated"], "stats": meta["stats"], **diag})
    panels = {}
    for name, config in VARIANTS.items():
        group = [x for x in rows if x["variant"] == name]
        panels[name] = {"config": config, "mean_acc": float(np.mean([x["acc"] for x in group])),
            "per_seed_acc": [x["acc"] for x in group],
            **{k: sum(x[k] for x in group) for k in ["corrected", "new_errors", "net_corrected", "gated"]}}
    base = panels["baseline"]
    eligible = [(name, x) for name, x in panels.items() if name != "baseline"
                and x["net_corrected"] >= base["net_corrected"]+6
                and all(a >= b-1e-12 for a, b in zip(x["per_seed_acc"], base["per_seed_acc"]))]
    eligible.sort(key=lambda x: (-x[1]["mean_acc"], -x[1]["config"]["votes"], x[1]["config"]["mix"]))
    selected = eligible[0][0] if eligible else None
    e.save(OUT / "summary.json", {"rows": rows, "panels": panels, "selected_for_EM": selected,
        "same_data_development": True, "model_updates": False})
    e.save(OUT / "FINAL_AUDIT.json", {"passed": True, "E_solutions": len(rows),
        "unconverged": sum(not x["stats"]["converged"] for x in rows), "baseline_bitwise_replay": 3,
        "non_gated_anchors_unchanged": True, "labels_only_in_report": True})
    lines = ["# 原始多视图共识接入E步", "", "仅对无标签视图投票与融合P冲突的样本修改锚定概率；模型、正负边及其他E参数固定。真实标签仅用于开发评价；不是完整训练结果。", "",
             "| 规则 | R平均ACC% | 种子6/5/7 ACC% | 修改锚定行数 | 纠正/新增错误 | 净纠正（相对原P） |", "|---|---:|---|---:|---|---:|"]
    for name, x in panels.items():
        seeds = "/".join(f"{100*a:.2f}" for a in x["per_seed_acc"])
        lines.append(f"| {name} | {100*x['mean_acc']:.3f} | {seeds} | {x['gated']} | {x['corrected']}/{x['new_errors']} | {x['net_corrected']} |")
    lines += ["", f"预先指定的完整EM门槛：相对baseline R至少净增6次正确预测、三个种子均不下降。本轮选中：{selected}。", "", "不是按真实标签选样本/选视图；配置选择仍属于同数据开发。少量额外纠正不保证完整训练收益。"]
    (OUT / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print({"panels": panels, "selected_for_EM": selected}, flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("phase", choices=["fit", "report"])
    args = parser.parse_args(); torch.set_num_threads(2); setup()
    if args.phase == "fit": fit()
    else: report()


if __name__ == "__main__": main()

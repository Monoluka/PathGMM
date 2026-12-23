"""Offline evaluation only. Every score is in percent."""

import argparse
import csv
import json
from collections import defaultdict
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from threadpoolctl import threadpool_limits
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from check_data import ROOT, DEFAULT_OUT, files, SPECS

METRICS = ("ACC", "NMI", "ARI", "PUR")
# Keep the old comparison pairs for archived reports.
COMPARISONS = {
    "E7_C1": ("E0", "E4", "E11_F"),
    "E8_C2": ("E0", "E4", "E7_C1"),
    "E9_BC1": ("E0", "E2", "E6_BC", "E7_C1", "E12_BF"),
    "E10_BC2": ("E0", "E2", "E6_BC", "E8_C2", "E9_BC1"),
    "E12_BF": ("E0", "E2", "E11_F"),
    "E6_BC": ("E0", "E2", "E4"),
    "E3": ("E0", "E1", "E2"),
    "E5": ("E0", "E3"),
}


def score(y, pred, k):
    table = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    sizes = table.sum(0)
    return dict(
        ACC=100 * table[linear_sum_assignment(-table)].sum() / len(y),
        NMI=100 * normalized_mutual_info_score(y, pred),
        ARI=100 * adjusted_rand_score(y, pred),
        PUR=100 * table.max(0).sum() / len(y),
        clusters=int((sizes > 0).sum()),
        largest=sizes.max() / len(y),
    )


def export(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    final, history, diagnosis = [], [], []
    protocol = {}
    paired = {}
    for done in sorted(out.glob("*/s*/E*/done.json")):
        folder = done.parent
        cfg = json.loads((folder / "config.json").read_text())
        name, seed, arm, end = [
            cfg[key] for key in ("dataset", "seed", "experiment", "epochs")
        ]
        common = {
            k: v
            for k, v in cfg.items()
            if k not in ("seed", "experiment", "save_every")
        }
        if protocol.setdefault(name, common) != common:
            raise ValueError(f"Incompatible configurations: {folder}")
        init = json.loads((folder / "initial.json").read_text())
        if paired.setdefault((name, seed, 0), init) != init:
            raise ValueError(f"Initialization differs: {folder}")
        key = "gt" if name == "ORL3" else "Y"
        y = np.unique(
            loadmat(files(name)[0], variable_names=[key])[key].ravel(),
            return_inverse=True,
        )[1].ravel()
        k = SPECS[name][2]
        if len(y) != SPECS[name][1] or len(np.unique(y)) != k:
            raise ValueError(name)
        curve = []
        for epoch in range(1, end + 1):
            log = json.loads((folder / f"m{epoch:03}.json").read_text())
            fingerprint = (log["order"], log["noise"])
            if paired.setdefault((name, seed, epoch), fingerprint) != fingerprint:
                raise ValueError(f"Unpaired sequence: {folder} epoch {epoch}")
            with np.load(folder / f"p{epoch:03}.npz") as data:
                preds = {a: data[a] for a in ("native", "P", "R") if a in data}
                if epoch == end:
                    preds["KMeans"] = KMeans(
                        k, n_init=20, random_state=seed
                    ).fit_predict(data["mu"])
                for kind, pred in preds.items():
                    row = dict(
                        dataset=name,
                        seed=seed,
                        arm=arm,
                        output=kind,
                        **log,
                        **score(y, pred, k),
                    )
                    history.append(row)
                    if epoch == end:
                        final.append(row)
                    if kind == "native":
                        curve.append(row)
        fig, axes = plt.subplots(2, 2, figsize=(9, 6))
        for ax, m in zip(axes.flat, ["ACC", "total", "clusters", "largest"]):
            ax.plot(range(1, end + 1), [r[m] for r in curve])
            ax.set_title(m)
        fig.tight_layout()
        fig.savefig(folder / "curve.png")
        plt.close(fig)
        diagnosis.append(
            dict(
                dataset=name,
                arm=arm,
                seed=seed,
                min_clusters=min(r["clusters"] for r in curve),
                peak_share=max(r["largest"] for r in curve),
                final_empty=k - curve[-1]["clusters"],
                final_share=curve[-1]["largest"],
                seconds=sum(r["seconds"] for r in curve),
                peak_bytes=max(r["peak_bytes"] for r in curve),
            )
        )
    if not final:
        raise SystemExit("No completed experiments")
    export(out / "history.csv", history)
    export(out / "final.csv", final)
    export(out / "collapse.csv", diagnosis)
    groups = defaultdict(list)
    scores = {}
    for r in final:
        groups[r["dataset"], r["arm"], r["output"]].append(r)
        if r["output"] == "native":
            scores[r["dataset"], r["arm"], r["seed"]] = r
    summary = []
    for (name, arm, kind), rows in groups.items():
        row = dict(dataset=name, arm=arm, output=kind, n=len(rows))
        for key in METRICS:
            vals = [r[key] for r in rows]
            row[key + "_mean"] = np.mean(vals)
            row[key + "_sd"] = np.std(vals, ddof=1) if len(vals) > 1 else ""
        summary.append(row)
    export(out / "summary.csv", summary)
    gains = []
    for (name, arm, seed), r in scores.items():
        for base in COMPARISONS.get(arm, ("E0",)):
            ref = scores.get((name, base, seed))
            if ref and arm != base:
                gains.append(
                    dict(
                        dataset=name,
                        arm=arm,
                        baseline=base,
                        seed=seed,
                        **{m: r[m] - ref[m] for m in METRICS},
                    )
                )
    export(out / "gains.csv", [r for r in gains if r["baseline"] == "E0"])
    export(out / "contributions.csv", gains)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=DEFAULT_OUT)
    with threadpool_limits(limits=2):
        main(ROOT / p.parse_args().out)

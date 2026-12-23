"""Offline comparison of paired Path-GMM runs. No training or checkpoint selection."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

import dcl_scratch as dcl


OUT = dcl.ROOT / "results/dcl_bc"
METHODS = (("dcl_bc_control", "Center + prototype", "#21659c"),
           ("dcl_bc", "Consensus B", "#bf4520"))
METRICS = ("ACC", "NMI", "ARI", "PUR", "macro_recall_at_ACC")
KEYS = ("dataset", "seed", "arm", "epochs", "batch", "hidden", "latent", "lr",
        "tau", "beta", "device", "data")


def export(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    paired, aggregate = [], []
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True, sharey="row")
    for col, name in enumerate(("HandWritten", "Caltech7")):
        stem, n, k, _, _ = dcl.DATA[name]
        mat = dcl.ROOT / "data/dataset" / (stem + ".mat")
        y = np.unique(loadmat(mat, variable_names=["Y"])["Y"].ravel(), return_inverse=True)[1].ravel()
        reference = {}
        for method_index, (folder, title, color) in enumerate(METHODS):
            out = dcl.ROOT / "results" / folder / "full" / name
            dcl.evaluate(mat, name, out, {"data": dcl.digest(mat)})
            with (out / "final.csv").open() as f:
                scores = {int(r["seed"]): r for r in csv.DictReader(f) if r["arm"] == "path"}
            counts, shares = [], []
            for seed in range(3):
                run = out / f"s{seed}" / "path"
                cfg = json.loads((run/"config.json").read_text())
                keys = [cfg[key] for key in KEYS]
                if reference.setdefault(seed, keys) != keys or cfg["epochs"] != 300:
                    raise ValueError(f"Not paired: {run}")
                if method_index and (cfg["sources"]["dcl_scratch.py"] != reference[seed,"source"]
                                     or cfg["sources"]["path_gmm.py"] != reference[seed,"prior"]):
                    raise ValueError(f"Different base implementation: {run}")
                if not method_index:
                    reference[seed,"source"] = cfg["source"]
                    reference[seed,"prior"] = cfg["prior"]
                logs = [json.loads((run/f"m{i:03d}.json").read_text()) for i in range(1,301)]
                pred = np.load(run/"native.npy")
                if len(pred) != n or len(np.unique(pred)) != logs[-1]["clusters"]:
                    raise ValueError(f"Invalid endpoint: {run}")
                counts.append([r["clusters"] for r in logs])
                shares.append([100*r["largest"] for r in logs])
                table = np.bincount(y*k + pred, minlength=k*k).reshape(k, k)
                labels, clusters = linear_sum_assignment(-table)
                recall = table[labels, clusters] / table.sum(1)[labels]
                row = dict(dataset=name, seed=seed, objective=title,
                           **{key:float(scores[seed][key]) for key in METRICS[:4]},
                           macro_recall_at_ACC=100*recall.mean(),
                           last_full_epoch=max([0]+[r["epoch"] for r in logs if r["clusters"] == k]),
                           occupied=counts[-1][-1], target=k, largest_pct=shares[-1][-1],
                           consensus_pct=100*logs[-1]["consensus"] if method_index else "")
                paired.append(row)
            summary = dict(dataset=name, objective=title, n=3)
            for key in METRICS:
                vals = [r[key] for r in paired[-3:]]
                summary[key+"_mean"] = np.mean(vals)
                summary[key+"_sd"] = np.std(vals,ddof=1)
            aggregate.append(summary)
            for ax, traces in zip(axes[:,col], (counts, shares)):
                values = np.array(traces)
                epochs = np.arange(1,301)
                ax.fill_between(epochs, values.min(0), values.max(0),color=color,alpha=.12)
                ax.plot(epochs, values.mean(0),color=color,lw=2,label=title)
                ax.spines[["top","right"]].set_visible(False)
                ax.grid(axis="y",alpha=.2)
                ax.set_xlim(1,300)
                ax.set_xticks([1,50,100,150,200,250,300])
        axes[0,col].set_title(f"{name}   /   {k} classes",loc="left",fontweight="bold")
        axes[1,col].set_xlabel("Epoch")
    axes[0,0].set_ylabel("Occupied clusters")
    axes[0,0].set_yticks([1,2,3,4,5,6,7,8,9,10])
    axes[1,0].set_ylabel("Largest cluster (%)")
    axes[1,0].set_ylim(0,100)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper right",ncol=2,frameon=False)
    fig.text(.04,.953,"Path-GMM   /   Same front end and instance loss",weight="bold",size=13)
    fig.text(.04,.016,"Lines show the mean of three seeds. Shading spans the seed minimum and maximum.",size=10)
    fig.tight_layout(rect=(.015,.04,.99,.925))
    fig.savefig(OUT/"clusters.png",dpi=150)
    plt.close(fig)
    export("comparison.csv",aggregate)
    export("per_seed.csv",paired)


if __name__ == "__main__":
    main()

"""Official DMVCVAE file layout. Training reads X only."""

import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = "results/c_variants"
for sub in ("", "HCL-VADE", "gmm", "gmm/src"):
    sys.path.insert(1, str(ROOT / sub))
from vade_hcl_mvc.models import MultiViewVaDE
from vade_hcl_mvc.pretrained import load_dmvcvae_pretrained

# stem, rows, classes, selected columns, input widths, activation
SPECS = {
    "UCI6": ("handwritten", 2000, 10, range(6), [240, 76, 216, 47, 64, 6], "sigmoid"),
    "ORL3": ("ORL_mtv", 400, 40, range(3), [4096, 3304, 6750], "linear"),
    "Caltech7": (
        "Caltech101-7",
        1474,
        7,
        range(6),
        [48, 40, 254, 1984, 512, 928],
        "linear",
    ),
    "Cal2": ("Caltech101-7", 1474, 7, [4, 5], [512, 928], "linear"),
    "NUS5": ("NUSWIDEOBJ", 30000, 31, range(5), [65, 226, 145, 74, 129], "sigmoid"),
}


def files(name):
    data = ROOT / "data"
    stem = "caltech7" if name == "Caltech7" else name
    return data / "dataset" / (SPECS[name][0] + ".mat"), data / "MVCVAE_pretrain" / (
        stem + ".h5"
    )


def load(name, device):
    mat, weights = files(name)
    missing = [str(p) for p in (mat, weights) if not p.is_file()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    _, n, k, columns, dims, activation = SPECS[name]
    raw = loadmat(mat, variable_names=["X"])["X"].ravel()
    views = []
    for i, width in zip(columns, dims):
        x = raw[i].T if name == "ORL3" else raw[i]
        if x.shape != (n, width) or not np.isfinite(x).all():
            raise ValueError(
                f"{name} view {i + 1}: {x.shape}, expected finite {(n, width)}"
            )
        if name == "UCI6":
            from vade_hcl_mvc.data import _minmax

            x = _minmax(x.astype(np.float32))
        else:
            x = MinMaxScaler((-1 if activation == "linear" else 0, 1)).fit_transform(x)
        views.append(torch.as_tensor(x, dtype=torch.float32, device=device))
    model = MultiViewVaDE(dims, 10, [500, 500, 2000], k, activation).to(device)
    load_dmvcvae_pretrained(weights, model)
    return views, model, k


@torch.no_grad()
def check(name):
    import h5py

    views, model, _ = load(name, "cpu")
    # Independent forward pass using original Keras kernel orientation.
    with h5py.File(files(name)[1]) as h:

        def dense(x, key):
            return x @ h[key][key + "_W"][()] + h[key][key + "_b"][()]

        for i, (v, enc, dec) in enumerate(
            zip(views, model.encoders, model.decoders), 1
        ):
            x = v[:8].numpy()
            for j in range(1, 4):
                x = np.maximum(dense(x, f"encode{j}_x{i}"), 0)
            mu = dense(x, f"mean_x{i}")
            out = np.hstack([mu, dense(x, f"var_x{i}")])
            np.testing.assert_allclose(enc(v[:8]).numpy(), out, rtol=2e-4, atol=2e-4)
            x = mu
            for j in range(1, 4):
                x = np.maximum(dense(x, f"decode{j}_x{i}"), 0)
            x = dense(x, f"decode4_x{i}")
            if SPECS[name][-1] == "sigmoid":
                from scipy.special import expit

                x = expit(x)
            np.testing.assert_allclose(
                dec(torch.from_numpy(mu).float()).numpy(), x, rtol=2e-4, atol=2e-4
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=SPECS)
    args = parser.parse_args()
    failed = False
    for name in [args.dataset] if args.dataset else SPECS:
        try:
            check(name)
            print(name, "OK")
        except Exception as exc:
            failed = True
            print(name, repr(exc))
    sys.exit(int(failed))

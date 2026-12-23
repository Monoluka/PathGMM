"""DCL-MVC algorithm 1 from scratch, with a paired Path-GMM variant."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from filelock import FileLock
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import MinMaxScaler
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from path_gmm import PathGMM

ROOT = Path(__file__).resolve().parent
ARMS = ("gmm", "path", "gmm_noins", "path_noins")
# filename, rows, clusters, columns in the local MATLAB cell array, widths
DATA = {
    "HandWritten": ("handwritten", 2000, 10, [0, 1, 4], [240, 76, 64]),
    "UCI6": ("handwritten", 2000, 10, range(6), [240, 76, 216, 47, 64, 6]),
    "ORL3": ("ORL_mtv", 400, 40, range(3), [4096, 3304, 6750]),
    "Caltech7": ("Caltech101-7", 1474, 7, range(6), [48, 40, 254, 1984, 512, 928]),
    "Cal2": ("Caltech101-7", 1474, 7, [4, 5], [512, 928]),
    "NUS5": ("NUSWIDEOBJ", 30000, 31, range(5), [65, 226, 145, 74, 129]),
}


def inputs(mat, name, device):
    _, n, _, cols, dims = DATA[name]
    raw = loadmat(mat, variable_names=["X"])["X"].ravel()
    views = []
    for j, width in zip(cols, dims):
        x = raw[j].T if name == "ORL3" else raw[j]
        if x.shape != (n, width) or not np.isfinite(x).all():
            raise ValueError(f"{name} view {j+1}: expected {(n, width)}, got {x.shape}")
        x = MinMaxScaler().fit_transform(x.astype(np.float32))
        views.append(torch.as_tensor(x, device=device))
    return views


class SphericalGMM(PathGMM):
    """Reuse only the mixture density and ELBO math. No path parameters."""

    def __init__(self, d, k):
        nn.Module.__init__(self)
        self.dimension = d
        self.path_logits = nn.Parameter(torch.zeros(k, dtype=torch.double))
        self.centers = nn.Parameter(torch.randn(k, d, dtype=torch.double) / d**0.5)
        self.log_variance = nn.Parameter(torch.zeros(k, dtype=torch.double))
        self.register_buffer("eye", torch.eye(d, dtype=torch.double))

    def path_parameters(self):
        var = self.log_variance.clamp(-16, 16).exp()[:, None, None]
        return self.centers, var * self.eye, var.sqrt() * self.eye


class RandomPaths(PathGMM):
    def __init__(self, d, k):
        super().__init__(d, 2, (k + 1) // 2)
        self.k = k
        self.path_logits = nn.Parameter(torch.zeros(k, dtype=torch.double))
        for bias in (self.first_biases, self.second_biases):
            nn.init.normal_(bias, std=(2 * d)**-0.5)

    def path_parameters(self):
        return tuple(t[:self.k] for t in super().path_parameters())


def mlp(a, h, b):
    return nn.Sequential(nn.Linear(a, h), nn.ReLU(), nn.Linear(h, b))


class DCL(nn.Module):
    def __init__(self, dims, k, arm, h, d):
        super().__init__()
        self.enc = nn.ModuleList(mlp(w, 500, h) for w in dims)
        self.dec = nn.ModuleList(nn.Sequential(mlp(d, 500, w), nn.Sigmoid()) for w in dims)
        self.view_heads = nn.ModuleList(nn.Linear(h, d * 2) for _ in dims)
        self.query = nn.Linear(h, h, bias=False)
        self.key = nn.Linear(h, h, bias=False)
        self.proj = nn.ModuleList(mlp(h, h, h) for _ in dims)
        self.shared = nn.Linear(h, d * 2)
        self.prior = (RandomPaths if arm.startswith("path") else SphericalGMM)(d, k)

    def encode(self, views):
        h = [enc(x) for enc, x in zip(self.enc, views)]
        # Eq. 9 has no separate loss or downstream edge in Eqs. 11-26.
        local = [p(v).chunk(2, -1) for p, v in zip(self.view_heads, h)]
        stack = torch.stack(h, 1)
        score = self.query(stack) @ self.key(stack).transpose(1, 2)
        alpha = (score / stack.size(-1)**0.5).softmax(-1).mean(1)
        fused = (alpha.unsqueeze(-1) * stack).sum(1)
        mu, lv = self.shared(fused).chunk(2, -1)
        return h, fused, mu, lv.clamp(-16, 16), local

    def instance(self, h, fused, tau):
        r = F.normalize(torch.stack([p(a) for p, a in zip(self.proj, h)]), dim=-1)
        f = F.normalize(fused, dim=-1)
        sim = r @ f.T
        labels = torch.arange(len(f), device=f.device).repeat(len(h))
        losses = F.cross_entropy(sim.flatten(0, 1) / tau, labels, reduction="none")
        rr = (r @ r.transpose(1, 2) - 1).exp().mean((1, 2))
        ff = (f @ f.T - 1).exp().mean()
        rf = (sim - 1).exp().mean((1, 2))
        weights = (2 * rf - rr - ff).softmax(0)
        return weights @ losses.view(len(h), -1).mean(1)

    def objective(self, views, eps, epoch, args, use_ins):
        h, fused, mu, lv, _ = self.encode(views)
        ins = self.instance(h, fused, args.tau) if use_ins else mu.new_zeros(())
        z = mu + eps * (0.5 * lv).exp()
        q = self.prior.responsibilities(z)
        rec = 0.5 * sum((dec(z) - x).square().sum(1).mean()
                        for dec, x in zip(self.dec, views))
        kl = self.prior.vae_regularizer(mu, lv, q)
        centers = F.normalize(self.prior.path_parameters()[0], dim=-1)
        sim = centers @ centers.T / args.tau
        mask = torch.eye(len(centers), device=z.device, dtype=torch.bool)
        center = sim.masked_fill(mask, -torch.inf).logsumexp(1).mean()
        targets, hard = curriculum(q, epoch, args.epochs, args.theta)
        match = F.normalize(z.double(), dim=-1) @ centers.T / args.tau
        proto = -(targets * match.log_softmax(1)).sum(1).mean()
        loss = rec + kl + args.beta * ins + args.gamma * (center + proto)
        return loss, torch.stack([loss, rec, kl, ins, center, proto, hard.float().mean()]).detach()


def curriculum(q, epoch, epochs, theta):
    # Zero-based epoch. The soft target remains differentiable (appendix A).
    best = q.topk(2, dim=1).values
    margin = best[:, 0] - best[:, 1]
    threshold = theta if 10 * epoch < 7 * epochs else theta / 2
    hard = (margin >= threshold) & (10 * epoch >= 3 * epochs)
    onehot = F.one_hot(q.argmax(1), q.size(1)).to(q)
    return torch.where(hard[:, None], onehot, q), hard


@torch.no_grad()
def predict(model, views, eps):
    model.eval()
    preds = []
    for i in range(0, len(eps), 1024):
        sl = slice(i, i + 1024)
        _, _, mu, lv, _ = model.encode([v[sl] for v in views])
        z = mu + eps[sl] * (0.5 * lv).exp()
        preds.append(model.prior.log_joint(z).argmax(1))
    return torch.cat(preds).cpu().numpy()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def train(args, views, arm, seed, folder, config, stop=None):
    conf = folder / "config.json"
    if conf.exists() and json.loads(conf.read_text()) != config:
        raise ValueError(f"Different settings in {folder}. Choose a fresh --out.")
    if (folder / "done.json").exists():
        print("skip", folder, flush=True)
        return
    write_json(conf, config)
    device = views[0].device
    torch.manual_seed(seed)
    _, n, k, _, dims = DATA[args.dataset]
    model = DCL(dims, k, arm, args.hidden, args.latent).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    def generator(offset):
        return torch.Generator(device=device).manual_seed(seed + offset)
    order, noise = generator(101), generator(202)
    eval_eps = torch.randn(n, args.latent, generator=generator(303), device=device)
    ckpt = folder / "latest.pt"
    start = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        order.set_state(state["order"])
        noise.set_state(state["noise"])
        start = state["epoch"]
        del state
    for epoch in range(start, stop or args.epochs):
        model.train()
        sums = torch.zeros(7, device=device, dtype=torch.double)
        for ids in torch.randperm(n, device=device, generator=order).split(args.batch):
            opt.zero_grad(set_to_none=True)
            eps = torch.randn(len(ids), args.latent, device=device, generator=noise)
            loss, metrics = model.objective([x[ids] for x in views], eps, epoch, args,
                                            not arm.endswith("_noins"))
            if not torch.isfinite(loss):
                raise FloatingPointError((arm, seed, epoch + 1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 100., error_if_nonfinite=True)
            opt.step()
            sums += metrics * len(ids)
        pred = predict(model, views, eval_eps)
        fields = "total rec kl instance center prototype hard_fraction".split()
        log = dict(zip(fields, (sums / n).tolist()))
        log.update(epoch=epoch+1, clusters=len(np.unique(pred)),
                   largest=float(np.bincount(pred).max()/n))
        write_json(folder / f"m{epoch+1:03d}.json", log)
        print(args.dataset, arm, seed, epoch+1, f"loss={log['total']:.4f}",
              f"K={log['clusters']}/{k}", f"hard={log['hard_fraction']:.3f}", flush=True)
        if (epoch+1) % 20 == 0 or epoch+1 in (args.epochs, stop):
            tmp = folder / "state.tmp"
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch+1,
                            order=order.get_state(), noise=noise.get_state()), tmp)
            tmp.replace(ckpt)
    if stop is None:
        np.save(folder / "native.npy", predict(model, views, eval_eps))
        write_json(folder / "done.json", {"epoch": args.epochs})


def evaluate(mat, name, out, fingerprints):
    key = "gt" if name == "ORL3" else "Y"
    y = np.unique(loadmat(mat, variable_names=[key])[key].ravel(), return_inverse=True)[1].ravel()
    _, n, k, _, _ = DATA[name]
    if len(y) != n or len(np.unique(y)) != k:
        raise ValueError("Unexpected labels")
    rows, protocol = [], None
    for done in sorted(out.glob("s*/*/done.json")):
        cfg = json.loads((done.parent / "config.json").read_text())
        common = {a: b for a, b in cfg.items() if a not in ("seed", "arm")}
        if cfg["data"] != fingerprints["data"] or (protocol is not None and common != protocol):
            raise ValueError(f"Mixed protocols in {out}")
        protocol = common
        pred = np.load(done.parent / "native.npy")
        table = np.bincount(y*k+pred, minlength=k*k).reshape(k, k)
        acc = table[linear_sum_assignment(-table)].sum()/n
        rows.append([cfg["arm"], cfg["seed"], 100*acc, 100*normalized_mutual_info_score(y, pred),
                     100*adjusted_rand_score(y, pred), 100*table.max(0).sum()/n, len(np.unique(pred))])
    if not rows:
        raise SystemExit("No completed experiments")
    with (out / "final.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("arm seed ACC NMI ARI PUR clusters".split())
        w.writerows(rows)
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "n"] + [m+s for m in ("ACC","NMI","ARI","PUR") for s in ("_mean","_sd")])
        for arm in ARMS:
            vals = np.array([r[2:6] for r in rows if r[0] == arm])
            if len(vals):
                w.writerow([arm, len(vals)] + [v for col in vals.T for v in
                           (col.mean(), col.std(ddof=1) if len(vals) > 1 else "")])
    print((out / "summary.csv").read_text())


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATA, default="HandWritten")
    p.add_argument("--arms", choices=ARMS, nargs="+", default=["gmm", "path"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--gpu", default="0", help="GPU index or cpu")
    p.add_argument("--out", default="results/dcl_scratch")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    for key, v in dict(epochs=300, batch=200, hidden=128, latent=10, lr=0.001,
                       beta=1.0, gamma=1.0, theta=0.4, tau=0.5).items():
        p.add_argument("--"+key, type=type(v), default=v)
    return p


def main():
    args = parser().parse_args()
    if args.smoke:
        args.epochs, args.seeds = 4, [0]
    if (min(args.epochs, args.latent, args.hidden, args.lr, args.tau) <= 0 or args.batch < 2
            or min(args.beta, args.gamma) < 0 or not 0 < args.theta <= 1):
        raise ValueError("Invalid training settings")
    mat = ROOT / "data" / "dataset" / (DATA[args.dataset][0]+".mat")
    out = ROOT / args.out / ("smoke" if args.smoke else "full") / args.dataset
    fingerprints = dict(data=digest(mat), source=digest(Path(__file__)),
                        prior=digest(ROOT / "path_gmm.py"))
    if args.evaluate:
        return evaluate(mat, args.dataset, out, fingerprints)
    device = torch.device("cpu" if args.gpu == "cpu" else "cuda:"+args.gpu)
    views = inputs(mat, args.dataset, device)
    settings = {k: v for k, v in vars(args).items() if k not in ("seeds","arms","out","gpu","evaluate")}
    for seed in args.seeds:
        for arm in args.arms:
            folder = out / f"s{seed}" / arm
            folder.mkdir(parents=True, exist_ok=True)
            config = dict(settings, **fingerprints, seed=seed, arm=arm, device=device.type)
            with FileLock(str(folder / "run.lock"), timeout=0):
                train(args, views, arm, seed, folder, config)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        main()

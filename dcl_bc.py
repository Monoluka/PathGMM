"""DCL front end with the project's consensus Gaussian contrast in place of both boundary terms."""
from pathlib import Path
import json
import sys

import numpy as np
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits

import dcl_scratch as dcl
from objective import Latent, contrast_loss
from path_gmm import analytic_logp
from settings import Settings

sys.path.append(str(dcl.ROOT / "gmm"))
sys.path.append(str(dcl.ROOT / "gmm/src"))
from experiments_v2.components import bank, neighbors


@torch.no_grad()
def posterior(model, views):
    model.eval()
    parts = []
    for start in range(0, len(views[0]), 1024):
        _, _, mu, lv, _ = model.encode([x[start:start+1024] for x in views])
        parts.append(analytic_logp(model.prior, mu, lv).exp())
    return torch.cat(parts)


def objective(model, x, eps, args, cfg, ctx, ids, streams, use_ins):
    h, fused, mu, lv, _ = model.encode(x)
    ins = model.instance(h, fused, args.tau) if use_ins else mu.new_zeros(())
    z = mu + eps * (0.5 * lv).exp()
    q = model.prior.responsibilities(z)
    rec = 0.5 * sum((dec(z) - v).square().sum(1).mean() for dec, v in zip(model.dec, x))
    kl = model.prior.vae_regularizer(mu, lv, q)
    b, _, _, active = contrast_loss(cfg, model.prior, Latent(mu, lv, z), ctx, ids, *streams)
    loss = rec + kl + args.beta * ins + cfg.weight * b
    return loss, torch.stack([loss, rec, kl, ins, b, active.float().mean()]).detach()


def train(args, views, knn, arm, seed, folder, config, stop=None):
    path = folder / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f"Config mismatch in {folder}. Use a new --out.")
    if (folder / "done.json").exists():
        print("skip", folder, flush=True)
        return
    dcl.write_json(path, config)
    device = views[0].device
    torch.manual_seed(seed)
    _, n, k, _, dims = dcl.DATA[args.dataset]
    model = dcl.DCL(dims, k, arm, args.hidden, args.latent).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    cfg = Settings(seed=seed, device=device.type, start="now", delay=0,
                   epochs=args.epochs, positive="consensus", scale="fixed", alpha=1.,
                   temperature=args.b_tau, weight=args.b_weight, topk=5,
                   positives=1, negatives=4, anchor="mu", mode="e2e")
    cfg.validate(n)
    order, noise, pos, neg, evaluation = [
        torch.Generator(device=device).manual_seed(seed + i)
        for i in (101, 202, 81300, 917300, 303)
    ]
    eps_eval = torch.randn(n, args.latent, generator=evaluation, device=device)
    streams = [order, noise, pos, neg]
    checkpoint = folder / "latest.pt"
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        for gen, saved in zip(streams, state["streams"]):
            gen.set_state(saved)
        start = state["epoch"]
        del state
    for epoch in range(start+1, (stop or args.epochs)+1):
        ctx = bank(cfg, model.prior, posterior(model, views), knn)
        model.train()
        sums = torch.zeros(6, device=device, dtype=torch.double)
        for ids in torch.randperm(n, device=device, generator=order).split(args.batch):
            opt.zero_grad(set_to_none=True)
            eps = torch.randn(len(ids), args.latent, device=device, generator=noise)
            loss, metrics = objective(model, [v[ids] for v in views], eps, args, cfg,
                                      ctx, ids, (pos, neg), not arm.endswith("_noins"))
            if not torch.isfinite(loss):
                raise FloatingPointError((arm, seed, epoch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100., error_if_nonfinite=True)
            opt.step()
            sums += metrics * len(ids)
        pred = dcl.predict(model, views, eps_eval)
        log = dict(zip("total rec kl instance B active".split(), (sums/n).tolist()))
        log.update(epoch=epoch, clusters=len(np.unique(pred)), largest=float(np.bincount(pred).max()/n),
                   consensus=(ctx.suggestions >= 0).float().mean().item())
        dcl.write_json(folder / f"m{epoch:03d}.json", log)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(args.dataset, arm, seed, epoch, f"B={log['B']:.4f} C={log['instance']:.4f}",
                  f"K={log['clusters']}/{k} largest={log['largest']:.3f}", flush=True)
        if epoch % 20 == 0 or epoch in (args.epochs, stop):
            tmp = folder / "state.tmp"
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch,
                            streams=[g.get_state() for g in streams]), tmp)
            tmp.replace(checkpoint)
    if stop is None:
        np.save(folder / "native.npy", dcl.predict(model, views, eps_eval))
        dcl.write_json(folder / "done.json", dict(epoch=args.epochs))


def parser():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("HandWritten","Caltech7"), default="HandWritten")
    p.add_argument("--arms", nargs="+", choices=dcl.ARMS, default=["path"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0,1,2])
    p.add_argument("--gpu", default="0")
    p.add_argument("--out", default="results/dcl_bc")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    for key, val in dict(epochs=300, batch=200, hidden=128, latent=10, lr=0.001,
                         beta=1., tau=0.5, b_tau=0.05, b_weight=1.).items():
        p.add_argument("--"+key.replace("_","-"), type=type(val), default=val)
    return p


def main():
    args = parser().parse_args()
    if args.smoke:
        args.epochs, args.seeds = 4, [0]
    if min(args.epochs,args.latent,args.hidden,args.lr,args.tau,args.b_tau) <= 0 or args.batch < 2:
        raise ValueError("Invalid training configuration")
    mat = dcl.ROOT / "data/dataset" / (dcl.DATA[args.dataset][0]+".mat")
    out = dcl.ROOT / args.out / ("smoke" if args.smoke else "full") / args.dataset
    data = dcl.digest(mat)
    if args.evaluate:
        return dcl.evaluate(mat, args.dataset, out, dict(data=data))
    dev = torch.device("cpu" if args.gpu == "cpu" else "cuda:"+args.gpu)
    views = dcl.inputs(mat, args.dataset, dev)
    knn = neighbors(views, 5)
    settings = {k:v for k,v in vars(args).items() if k not in ("seeds","arms","out","gpu","evaluate")}
    src = {f:dcl.digest(dcl.ROOT/f) for f in ("dcl_bc.py","dcl_scratch.py","path_gmm.py",
           "experiments_v2/components.py","objective.py","settings.py","consensus.py","pairs.py")}
    for seed in args.seeds:
        for arm in args.arms:
            folder = out / f"s{seed}" / arm
            folder.mkdir(parents=True, exist_ok=True)
            config = dict(settings, data=data, sources=src, seed=seed, arm=arm, device=dev.type)
            with FileLock(str(folder/"run.lock"), timeout=0):
                train(args, views, knn, arm, seed, folder, config)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        main()

"""Run one paired ablation. No labels or metric-based decisions."""

import argparse
import hashlib
import json
from filelock import FileLock
import time
import random
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from check_data import ROOT, DEFAULT_OUT, SPECS, load, files
from components import ARMS, Prior, projections, instance_loss, neighbors, bank
from components import AttentionFusion, mean_contrast
from objective import contrast_loss, Latent
from settings import Settings
from path_gmm import analytic_logp


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=SPECS, required=True)
    p.add_argument("--experiment", choices=ARMS, required=True)
    p.add_argument("--gpu", default="0", help="GPU index or cpu")
    p.add_argument("--out", type=str, default=DEFAULT_OUT)
    for key, value in dict(
        seed=0,
        epochs=300,
        delay=50,
        delay_ins=50,
        projection_dim=128,
        temperature_ins=0.5,
        weight_ins=0.1,
        weight=1.0,
        temperature=0.05,
        alpha=1.0,
        topk=5,
        positives=1,
        negatives=4,
        save_every=20,
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return p


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_sha(model, prior):
    h = hashlib.sha256()
    for module in (model, prior):
        for name, tensor in module.state_dict().items():
            h.update(name.encode())
            h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2))
    tmp.replace(path)


def sample(mu, lv, g):
    eps = torch.randn(mu.shape, device=mu.device, generator=g)
    return mu + eps * (lv * 0.5).exp(), eps


@torch.no_grad()
def encode(model, views):
    parts = [
        model.encode([x[i : i + 2048] for x in views])[3:]
        for i in range(0, len(views[0]), 2048)
    ]
    return tuple(torch.cat(t) for t in zip(*parts))


@torch.no_grad()
def readout(model, prior, views, eps, path, fusion=None):
    model.eval()
    if fusion is None:
        mu, lv = encode(model, views)
        importance = model.view_logits.softmax(0)
    else:
        fusion.eval()
        parts = []
        for i in range(0, len(views[0]), 2048):
            parts.append(fusion(model, [v[i:i+2048] for v in views])[1:4])
        weights, mu, lv = (torch.cat(t) for t in zip(*parts))
        importance = weights.mean(0)
    lp = analytic_logp(prior, mu, lv)
    p = lp.exp()
    native = prior.log_joint(mu + eps * (0.5 * lv).exp()).argmax(1)
    arrays = dict(
        native=native.cpu().numpy(), P=p.argmax(1).cpu().numpy(), mu=mu.cpu().numpy()
    )
    np.savez(path, **arrays)
    stats = dict(
        confidence=p.max(1).values.mean().item(),
        entropy=-(p * lp).sum(1).mean().item(),
        mixture=prior.log_path_probabilities.exp().tolist(),
        views=importance.tolist(),
        native_clusters=int(torch.bincount(native, minlength=len(prior.path_logits)).gt(0).sum()),
    )
    return p, stats


def train(c, folder, device, views, model, k, stop=None):
    arm = ARMS[c.experiment]
    seed = c.seed
    prior = Prior(k).to(device)

    def rng(offset):
        return torch.Generator(device=device).manual_seed(seed + offset)

    streams = [rng(i) for i in (81300, 917300)]
    # Legacy CUDA training starts a separate stream after prior initialization.
    torch.manual_seed(seed + 100000)
    hidden = {}
    heads = None
    net = [
        *model.encoders.parameters(),
        *model.decoders.parameters(),
        model.view_logits,
    ]
    groups = [
        dict(params=net, lr=1e-4),
        dict(params=list(prior.parameters()), lr=0.002),
    ]
    fusion = None
    if "F" in arm:
        fusion = AttentionFusion(model, c.projection_dim, seed).to(device)
        heads = fusion
    elif arm in ("C", "BC"):
        heads = projections(model, c.projection_dim, seed).to(device)
        for i, enc in enumerate(model.encoders):
            enc[-1].register_forward_pre_hook(
                lambda m, args, i=i: hidden.update({i: args[0]})
            )
    if heads is not None:
        groups.append(dict(params=list(heads.parameters()), lr=1e-4))
    opt = torch.optim.Adam(groups, eps=1e-4)
    ids = neighbors(views, c.topk) if "B" in arm else None
    cfg = Settings(
        seed=seed,
        positive="consensus",
        scale="fixed",
        alpha=c.alpha,
        delay=c.delay,
        start="delay" if ids is not None and c.epochs > c.delay else "off",
        temperature=c.temperature,
        weight=c.weight,
        topk=c.topk,
        positives=c.positives,
        negatives=c.negatives,
        device=device.type,
        epochs=c.epochs,
    )
    cfg.validate(len(views[0]))
    checkpoint = folder / "latest.pt"
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        prior.load_state_dict(state["prior"])
        if heads is not None:
            heads.load_state_dict(state["heads"])
        opt.load_state_dict(state["opt"])
        eps = state["eps"].to(device)
        start = state["epoch"]
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], device)
        for g, s in zip(streams, state["streams"]):
            g.set_state(s)
        del state
    else:
        with torch.no_grad():
            mu, lv = encode(model, views)
            z, _ = sample(mu, lv, rng(40001))
            _, eps = sample(mu, lv, rng(60001))
            prior.initialize(z.cpu().numpy(), seed)
            write(
                folder / "initial.json",
                dict(
                    model=model_sha(model, prior),
                    eval_noise=hashlib.sha256(eps.cpu().numpy()).hexdigest(),
                ),
            )
    p, _ = readout(model, prior, views, eps, folder / f"p{start:03}.npz", fusion)
    for epoch in range(start + 1, (stop or c.epochs) + 1):
        begin = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        ctx = bank(cfg, prior, p, ids) if ids is not None and epoch > c.delay else None
        model.train()
        if fusion is not None:
            fusion.train()
        order = torch.randperm(len(p), device=device)
        noise = hashlib.sha256()
        sums = []
        for batch in order.split(200):
            opt.zero_grad(set_to_none=True)
            x = [v[batch] for v in views]
            if fusion is not None:
                features, weights, mu, lv, fused = fusion(model, x)
            else:
                means, _, weights, mu, lv = model.encode(x)
            epsilon = torch.randn_like(mu)
            z = mu + epsilon * (0.5 * lv).exp()
            noise.update(epsilon.cpu().numpy())
            rec = sum(
                F.mse_loss(dec(z), v, reduction="none").sum(1).mean()
                for dec, v in zip(model.decoders, x)
            )
            gamma = prior.responsibilities(z)
            reg = prior.vae_regularizer(mu, lv, gamma)
            b = ins = reg.new_zeros(())
            if ctx is not None:
                b = contrast_loss(cfg, prior, Latent(mu, lv, z), ctx, batch, *streams)[
                    0
                ]
            if "C" in arm and epoch > c.delay_ins:
                if fusion is not None:
                    ins = fusion.contrast(features, fused, c.temperature_ins)
                elif "M" in arm:
                    ins = mean_contrast(means, mu, c.temperature_ins)
                else:
                    ins = instance_loss(
                        heads, [hidden[i] for i in range(len(x))], weights, c.temperature_ins
                    )
            terms = [rec, 0.1 * reg, c.weight * b, c.weight_ins * ins]
            loss = sum(terms)
            if not torch.isfinite(loss):
                raise FloatingPointError(epoch)
            loss.backward()
            for group in groups:
                torch.nn.utils.clip_grad_norm_(
                    group["params"], 100.0, error_if_nonfinite=True
                )
            opt.step()
            sums.append(torch.stack([reg, b, ins, *terms, loss]).detach())
        if epoch <= 100 and epoch % 10 == 0:
            for group in opt.param_groups:
                group["lr"] *= 0.9
        p, stats = readout(model, prior, views, eps, folder / f"p{epoch:03}.npz", fusion)
        names = "vade contrast instance rec w_vade w_contrast w_instance total".split()
        log = dict(zip(names, torch.stack(sums).mean(0).tolist()))
        log.update(
            epoch=epoch,
            order=hashlib.sha256(order.cpu().numpy()).hexdigest(),
            noise=noise.hexdigest(),
            seconds=time.perf_counter() - begin,
            peak_bytes=torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else 0,
        )
        log.update(stats)
        write(folder / f"m{epoch:03}.json", log)
        if epoch % c.save_every == 0 or epoch in (stop, c.epochs):
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(
                dict(
                    epoch=epoch,
                    model=model.state_dict(),
                    prior=prior.state_dict(),
                    opt=opt.state_dict(),
                    heads=heads.state_dict() if heads is not None else None,
                    eps=eps.cpu(),
                    cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(device)
                    if device.type == "cuda"
                    else None,
                    python=random.getstate(),
                    numpy=np.random.get_state(),
                    streams=[g.get_state() for g in streams],
                ),
                tmp,
            )
            tmp.replace(checkpoint)
        print(c.dataset, c.experiment, seed, epoch, log["total"], flush=True)
    if stop is None:
        write(folder / "done.json", dict(epoch=c.epochs))


def run(c):
    if not (
        min(c.save_every, c.epochs, c.projection_dim, c.temperature_ins) > 0
        and min(c.delay, c.delay_ins, c.weight_ins) >= 0
    ):
        raise ValueError("invalid schedule")
    device = torch.device("cpu" if c.gpu == "cpu" else "cuda:" + c.gpu)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(2)
    random.seed(c.seed)
    np.random.seed(c.seed)
    torch.manual_seed(c.seed)
    folder = ROOT / c.out / c.dataset / f"s{c.seed}" / c.experiment
    folder.mkdir(parents=True, exist_ok=True)
    mat, h5 = files(c.dataset)
    config = {k: v for k, v in vars(c).items() if k not in ("gpu", "out")}
    config.update(data=digest(mat), weights=digest(h5), device=device.type, version=3)
    config["sources"] = {
        p.name: digest(p)
        for p in (
            ROOT / "experiments_v2" / f
            for f in ["train.py", "components.py", "check_data.py"]
        )
    }
    path = folder / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Configuration changed. Choose another --out")
    if (folder / "done.json").exists():
        return
    write(path, config)
    views, model, k = load(c.dataset, device)
    train(c, folder, device, views, model, k)


if __name__ == "__main__":
    args = parser().parse_args()
    destination = ROOT / args.out / args.dataset / f"s{args.seed}" / args.experiment
    destination.mkdir(parents=True, exist_ok=True)
    with (
        FileLock(str(destination / "run.lock"), timeout=0),
        threadpool_limits(limits=2),
    ):
        run(args)

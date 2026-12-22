"""E-only responsibility optimization with thresholded positive/negative pairs.

Training loads X only. Labels enter only the explicit posthoc report phase.
Frozen pretrained geometry supplies positives, not current pseudo-class equality.
Negatives use confident, leave-one-view-out-consistent current posteriors.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.neighbors import NearestNeighbors
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import run_em_soft_contrastive_path_vade as base
from experiments.run_path_pseudo_contrastive_v2 import features_only

ref = base.reference
OUT = ROOT / "results/r_constrained_em"
SEEDS = [6, 5, 7]
PROFILES = {
    "loose": {"kernel": .50, "support": 1, "negative_confidence": .90},
    "medium": {"kernel": .70, "support": 2, "negative_confidence": .95},
    "strict": {"kernel": .85, "support": 3, "negative_confidence": .99},
}
STRENGTH = 1.0
E_STEPS = 200
NEGATIVES_PER_ANCHOR = 20
BUDGETS = [100, 200]


def folder(seed, arm):
    return OUT / arm / f"seed{seed}"


def save(path, value):
    base.save_json(path, value)


def read(path):
    return base.read(path)


def model_sha(model, prior):
    h = hashlib.sha256()
    for obj in (model, prior):
        for k, v in obj.state_dict().items():
            h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def geometry(model, views):
    model.eval()
    means, _, _, fused, _ = model.encode(views)
    n = len(fused)
    def neighbors(latent):
        x = F.normalize(latent.double(), dim=1).cpu().numpy()
        ds, ix = NearestNeighbors(n_neighbors=11).fit(x).kneighbors(x)
        ids = np.stack([row[row != i][:10] for i, row in enumerate(ix)])
        distance = np.stack([d[row != i][:10] for i, (d, row) in enumerate(zip(ds, ix))])
        directed = np.zeros((n, n), dtype=bool)
        directed[np.arange(n)[:, None], ids] = True
        return x, distance, directed
    x, d, directed = neighbors(fused)
    support = np.zeros((n, n), dtype=np.uint8)
    for mean in means:
        _, _, adjacency = neighbors(mean)
        support += adjacency | adjacency.T
    src, dst = np.where(np.triu(directed & directed.T, 1))
    sigma = float(np.median(d[:, -1][d[:, -1] > 1e-12]))
    weight = np.exp(-np.square(x[src] - x[dst]).sum(1) / (2 * sigma**2))
    return {"src": src, "dst": dst, "weight": weight, "support": support[src, dst],
            "near": directed | directed.T, "sigma": sigma}


def load_geometry(seed, model, views):
    p = OUT / "geometry" / f"seed{seed}.npz"
    if p.exists():
        a = np.load(p)
        return {k: a[k] for k in a.files}
    g = geometry(model, views)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **g)
    return g


def positive_pairs(g, config, device):
    keep = (g["weight"] >= config["kernel"]) & (g["support"] >= config["support"])
    return tuple(torch.as_tensor(g[k][keep], device=device,
                                dtype=torch.long if k in ("src", "dst") else torch.float64)
                 for k in ("src", "dst", "weight"))


@torch.no_grad()
def posterior(model, prior, views, need_consensus=True):
    model.eval()
    means, logvars, weights, mu, lv = model.encode(views)
    distance = base.gaussian_kl_matrix(prior, mu, lv)
    logp = (prior.log_path_probabilities[None] - distance).log_softmax(1)
    agreement = torch.zeros(len(mu), device=mu.device, dtype=torch.long)
    if need_consensus:
        for i in range(len(views)):
            denom = 1. - weights[i]
            loo_mu = sum(weights[j] * means[j] for j in range(len(views)) if j != i) / denom
            loo_var = sum(weights[j] * logvars[j].exp() for j in range(len(views)) if j != i) / denom
            scores = prior.log_path_probabilities[None] - base.gaussian_kl_matrix(prior, loo_mu, loo_var.log())
            agreement += scores.argmax(1) == logp.argmax(1)
    return logp.detach(), agreement, mu, lv, distance


def negative_priority(n, seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed + 92001)
    return torch.rand((n, n), generator=generator).to(device)


@torch.no_grad()
def negative_pairs(logp, agreement, near, priority, confidence):
    p = logp.exp()
    reliable = (p.max(1).values >= confidence) & (agreement >= 5)
    overlap = p @ p.T
    mask = reliable[:, None] & reliable[None, :]
    mask &= p.argmax(1)[:, None] != p.argmax(1)[None, :]
    mask &= overlap <= 1. - confidence
    mask &= ~near
    # Independent deterministic random ranking, frozen within each seed; avoids
    # choosing all negatives from low-index samples or a single class.
    scores = priority.masked_fill(~mask, -1.)
    values, ids = scores.topk(NEGATIVES_PER_ANCHOR, dim=1)
    anchors = torch.arange(len(p), device=p.device)[:, None].expand_as(ids)
    valid = values >= 0
    a, b = anchors[valid], ids[valid]
    unique = torch.unique(torch.minimum(a, b) * len(p) + torch.maximum(a, b), sorted=True)
    return unique // len(p), unique % len(p), torch.ones(len(unique), device=p.device, dtype=torch.float64)


def normalized_pairs(pair):
    a, b, w = pair
    return a, b, w / w.sum().clamp_min(1e-300)


def e_terms(logr, logp, positive, negative, strength=STRENGTH):
    r = logr.exp()
    anchor = (r * (logr - logp)).sum(1).mean()
    a, b, w = positive
    pos = (w * (r[a] - r[b]).square().sum(1)).sum()
    a, b, w = negative
    neg = (w * (r[a] * r[b]).sum(1)).sum()
    return anchor + strength * (pos + neg), anchor, pos, neg


def solve_r(logp, positive, negative, steps=E_STEPS, strength=STRENGTH):
    """Optimize only free categorical logits, using exact model logP anchors."""
    assert not logp.requires_grad
    positive, negative = normalized_pairs(positive), normalized_pairs(negative)
    if strength == 0 or (len(positive[0]) + len(negative[0]) == 0):
        return logp.exp().detach(), {"objective_before": 0., "objective_after": 0.,
            "iterations": 0, "evaluations": 0, "mean_l1_change": 0., "argmax_changes": 0,
            "anchor_kl": 0., "positive_loss": 0., "negative_loss": 0., "accepted": True}
    connected = torch.zeros(len(logp), device=logp.device, dtype=torch.bool)
    for a, b, _ in (positive, negative):
        connected[a] = True; connected[b] = True
    start = logp.clamp_min(np.log(1e-6)).log_softmax(1)
    logits = torch.nn.Parameter(start.clone())
    opt = torch.optim.LBFGS([logits], lr=1., max_iter=steps, max_eval=steps*2,
                           tolerance_grad=1e-7, tolerance_change=1e-10,
                           history_size=10, line_search_fn="strong_wolfe")
    with torch.no_grad():
        initial = e_terms(logp, logp, positive, negative, strength)
    best_log, best_value = logp.clone(), float(initial[0])
    evaluations = 0
    def candidate():
        # Exact original posterior for nodes untouched by any pair.
        return torch.where(connected[:, None], logits.log_softmax(1), logp)
    def closure():
        nonlocal best_log, best_value, evaluations
        opt.zero_grad(set_to_none=True)
        logr = candidate()
        obj = e_terms(logr, logp, positive, negative, strength)[0]
        assert torch.isfinite(obj)
        if float(obj.detach()) < best_value:
            best_value, best_log = float(obj.detach()), logr.detach().clone()
        scaled = len(logp) * obj
        scaled.backward()
        evaluations += 1
        return scaled
    with torch.enable_grad():
        opt.step(closure)
    with torch.no_grad():
        last = candidate()
        if float(e_terms(last, logp, positive, negative, strength)[0]) < best_value:
            best_log = last.detach().clone()
        terms = e_terms(best_log, logp, positive, negative, strength)
        r = best_log.exp().detach()
    assert float(terms[0]) <= float(initial[0]) + 1e-10
    assert not r.requires_grad and torch.allclose(r.sum(1), torch.ones_like(r[:, 0]), atol=1e-9)
    assert torch.equal(r[~connected], logp.exp()[~connected])
    stats = dict(zip(["objective_after", "anchor_kl", "positive_loss", "negative_loss"],
                     [float(x) for x in terms]))
    stats.update({"objective_before": float(initial[0]), "accepted": True,
                  "iterations": opt.state[logits].get("n_iter", 0), "evaluations": evaluations,
                  "mean_l1_change": float((r - logp.exp()).abs().sum(1).mean()),
                  "max_l1_change": float((r - logp.exp()).abs().sum(1).max()),
                  "argmax_changes": int((r.argmax(1) != logp.argmax(1)).sum()),
                  "isolated_exact": int((~connected).sum())})
    return r, stats


def save_trace(path, logp, r, agreement, pos, neg):
    np.savez_compressed(path, logp=logp.cpu().numpy(), r=r.cpu().numpy(),
        agreement=agreement.cpu().numpy(),
        **{f"{name}_{key}": x.detach().cpu().numpy()
           for name, pair in [("pos", pos), ("neg", neg)]
           for key, x in zip(["src", "dst", "weight"], pair)})


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), Path(base.__file__), Path(ref.__file__),
             ROOT / "experiments/run_path_pseudo_contrastive_v2.py",
             ROOT / "experiments/run_local_consistency_path_vade.py",
             ROOT / "experiments/run_multiview_path_vade_paper.py",
             ROOT / "experiments/run_cross_view_contrastive_path_vade.py",
             ref.HCL_ROOT / "vade_hcl_mvc/models/multiview_vade.py",
             ref.HCL_ROOT / "vade_hcl_mvc/models/deep_gmm_prior.py"]
    protocol = {"seeds": SEEDS, "profiles": PROFILES, "budgets": BUDGETS,
        "E": "min mean KL(R||P) + lambda*(weighted positive squared distances + mean negative overlap); only R optimized",
        "M": "reconstruction + 0.1*VaDE regularizer with detached refined R; no contrast term",
        "positive": "frozen pretrained fused mutual k10; Gaussian kernel threshold; undirected per-view k10 support threshold; NO pseudo-class equality filter",
        "negative": "both confident, different argmax, overlap<=1-confidence, each agrees with >=5/6 leave-one-view-out posteriors; exclude frozen near pairs; up to20 directed candidates/anchor, deduplicate undirected",
        "pair_weight_normalization": "positive kernel weights sum1; negative uniform weights sum1, separately",
        "strength": STRENGTH, "inner_max_steps": E_STEPS, "batch": 200, "alpha": .1,
        "negative_cap": NEGATIVES_PER_ANCHOR,
        "labels": "features-only training process; labels only report/diagnosis; seeds historically label-selected",
        "schedule": "paired original initialization and actual orders/epsilon; decay through100 then hold; fixed200, no selection by best epoch",
        "solver": "double precision LBFGS strong_wolfe; keep best iterate incl exact P; isolated rows exact P; 800-step posthoc solver check",
        "limits": "no guarantee all selected relations correct; LOO views correlated; dynamic negative selection gives no global exact-EM monotonicity guarantee; pretrained provenance not audited",
        "sources": {str(p): base.fingerprint(p) for p in files},
        "initials": {str(ref.OUT / "initials" / f"seed{s}.pt"): base.fingerprint(ref.OUT / "initials" / f"seed{s}.pt") for s in SEEDS},
        "data_sha256": base.fingerprint(ref.HCL_ROOT / "data/handwritten.mat")}
    p = OUT / "protocol.json"
    if p.exists():
        assert read(p) == protocol, "Frozen experiment sources/protocol changed"
    else:
        save(p, protocol)
        for i, src in enumerate(files):
            dst = OUT / "sources" / f"{i}_{src.name}"
            dst.parent.mkdir(exist_ok=True); shutil.copy2(src, dst)


def preflight(device):
    output = OUT / "PREFLIGHT.json"
    if output.exists():
        assert read(output)["passed"]; return
    views = features_only(device)
    model, prior, epsilon = ref.create_models(6, views, device)
    g = load_geometry(6, model, views)
    near = torch.as_tensor(g["near"], device=device)
    priority = negative_priority(len(views[0]), 6, device)
    before = model_sha(model, prior)
    for obj in (model, prior): obj.zero_grad(set_to_none=True)
    logp, agreement, mu, lv, distance = posterior(model, prior, views)
    pos = positive_pairs(g, PROFILES["medium"], device)
    neg = negative_pairs(logp, agreement, near, priority, .95)
    r, info = solve_r(logp, pos, neg)
    r_long, longer = solve_r(logp, pos, neg, steps=800)
    assert model_sha(model, prior) == before
    assert all(p.grad is None for obj in (model, prior) for p in obj.parameters())
    identity = ((r * distance).sum(1) + (r * (r.clamp_min(1e-300).log() - prior.log_path_probabilities[None])).sum(1)).mean()
    assert abs(float(identity - prior.vae_regularizer(mu, lv, r))) < 1e-7
    # Check both actual parameter groups receive M gradients and fixed R does not.
    total, _, cl, _, _, _ = base.loss_terms(model, prior, [v[:200] for v in views], r[:200], "em_only")
    assert float(cl) == 0
    total.backward()
    enc = [float(sum(p.grad.square().sum() for p in e.parameters() if p.grad is not None).sqrt()) for e in model.encoders]
    pri = float(sum(p.grad.square().sum() for p in prior.parameters() if p.grad is not None).sqrt())
    assert all(v > 0 for v in enc) and pri > 0 and r.grad is None
    zero, _ = solve_r(logp, pos, neg, strength=0)
    assert torch.equal(zero, logp.exp())
    # Meaningful three-node fixture: a positive can correct a different argmax;
    # a negative reduces same-cluster overlap. No data labels are involved.
    toy = torch.tensor([[.55,.45],[.99,.01],[.98,.02]], dtype=torch.float64, device=device).log()
    a = torch.tensor([0], device=device); b = torch.tensor([1], device=device)
    empty = (a[:0], b[:0], torch.empty(0, dtype=torch.float64, device=device))
    one = torch.ones(1, dtype=torch.float64, device=device)
    rp, _ = solve_r(toy, (a,b,one), empty, steps=100)
    rn, _ = solve_r(toy, empty, (a,b,one), steps=100)
    assert ((rp[0]-rp[1])**2).sum() < ((toy.exp()[0]-toy.exp()[1])**2).sum()
    assert (rn[0]*rn[1]).sum() < (toy.exp()[0]*toy.exp()[1]).sum()
    save(output, {"passed": True, "E_changes_no_model_tensors_or_gradients": True,
        "M_encoder_gradient_norms": enc, "M_prior_gradient_norm": pri,
        "zero_strength_exact_P": True, "M_no_contrast": True,
        "external_R_regularizer_identity": True, "positive_negative_direction_checks": True,
        "E200": info, "E800": longer,
        "E200_vs_E800_mean_l1": float((r-r_long).abs().sum(1).mean())})
    print({"preflight": "passed", "E200": info, "E800": longer}, flush=True)


def run(seed, arm, device, target=200):
    output = folder(seed, arm); output.mkdir(parents=True, exist_ok=True)
    if (output / f"trained{target}.json").exists(): return
    views = features_only(device)
    model, prior, epsilon = ref.create_models(seed, views, device)
    g = load_geometry(seed, model, views)
    near = torch.as_tensor(g["near"], device=device)
    priority = negative_priority(len(views[0]), seed, device)
    cfg = PROFILES.get(arm, PROFILES["medium"])
    pos = positive_pairs(g, cfg, device)
    network = list(model.encoders.parameters()) + list(model.decoders.parameters()) + [model.view_logits]
    opt = torch.optim.Adam([{"params": network, "lr": 1e-4},
                            {"params": list(prior.parameters()), "lr": .002}], eps=1e-4)
    cp_ref = torch.load(base.folder(seed, "em_only") / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    reference_records = cp_ref["records"]; del cp_ref
    start_epoch, history, records = 0, [], []
    cp_path = output / "latest_checkpoint.pt"
    if cp_path.exists():
        cp = torch.load(cp_path, map_location="cpu", weights_only=False)
        model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"]); opt.load_state_dict(cp["optimizer"])
        start_epoch, history, records = cp["epoch"], cp["history"], cp["records"]
        torch.set_rng_state(cp["cpu_rng"])
        if device.type == "cuda": torch.cuda.set_rng_state(cp["cuda_rng"], device)
        del cp
    started = time.perf_counter()
    for epoch in range(start_epoch+1, target+1):
        for obj in (model, prior): obj.zero_grad(set_to_none=True)
        logp, agreement, _, _, _ = posterior(model, prior, views, need_consensus=arm!="replay")
        neg = negative_pairs(logp, agreement, near, priority, cfg["negative_confidence"])
        if arm == "replay":
            r, info = base.e_step(model, prior, views), {"accepted": True, "mean_l1_change": 0., "argmax_changes": 0}
        else:
            r, info = solve_r(logp, pos, neg)
        assert all(p.grad is None for obj in (model, prior) for p in obj.parameters())
        r_sha = base.tensor_sha(r)
        if epoch == 1 or epoch % 50 == 0:
            save_trace(output / f"e_trace{epoch}.npz", logp, r, agreement, pos, neg)
        model.train(); order = torch.randperm(len(r), device=device)
        noise_sha = hashlib.sha256(); losses = []
        for ids in order.split(200):
            opt.zero_grad(set_to_none=True)
            total, _, cl, rec, reg, ctx = base.loss_terms(model, prior, [v[ids] for v in views], r[ids], "em_only")
            assert float(cl) == 0 and torch.isfinite(total)
            noise_sha.update(ctx["noise"].detach().cpu().numpy().tobytes())
            total.backward()
            torch.nn.utils.clip_grad_norm_(network, 100.)
            torch.nn.utils.clip_grad_norm_(prior.parameters(), 100.)
            opt.step(); losses.append([float(total.detach()), float(rec.detach()), float(reg.detach())])
        assert not r.requires_grad and r.grad is None and base.tensor_sha(r) == r_sha
        record = {"epoch": epoch, "order_sha256": base.tensor_sha(order),
                  "all_training_epsilon_sha256": noise_sha.hexdigest()}
        assert record == reference_records[epoch-1], (seed, arm, epoch, "unpaired RNG")
        records.append(record)
        if epoch <= 100 and epoch % 10 == 0:
            for group in opt.param_groups: group["lr"] *= .9
        row = {"epoch": epoch, "e": info, "positive_pairs": len(pos[0]), "negative_pairs": len(neg[0]),
               "r_sha256": r_sha, "R_detached_unchanged_in_M": True,
               "training_total": float(np.mean(losses, axis=0)[0]),
               "training_reconstruction": float(np.mean(losses, axis=0)[1]),
               "training_regularizer": float(np.mean(losses, axis=0)[2])}
        if epoch == 1 or epoch % 10 == 0:
            row["fixed_objective"] = base.fixed_objective(model, prior, views, "em_only", seed, device)
        history.append(row)
        save(output / "progress.json", {"seed": seed, "arm": arm, "epoch": epoch, "target": target, "latest": row})
        if epoch == 1 or epoch % 25 == 0:
            print({"seed": seed, "arm": arm, "epoch": epoch, "E_l1": info["mean_l1_change"],
                   "E_class_changes": info["argmax_changes"], "positive_pairs": len(pos[0]),
                   "negative_pairs": len(neg[0]), "seconds": round(time.perf_counter()-started, 1)}, flush=True)
        if epoch % 100 == 0:
            state = {"model": model.state_dict(), "prior": prior.state_dict(), "eval_epsilon": epsilon.cpu(),
                     "last_train_r": r.cpu(), "last_m_order": order.cpu()}
            torch.save(state, output / f"final{epoch}.pt")
            torch.save({**state, "optimizer": opt.state_dict(), "epoch": epoch, "history": history,
                "records": records, "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}, cp_path)
            save(output / f"trained{epoch}.json", {"complete": True, "epoch": epoch, "seed": seed,
                "arm": arm, "features_only_training": True, "history": history, "records": records})
            if arm == "replay":
                old = torch.load(base.folder(seed,"em_only") / f"final{epoch}.pt", map_location="cpu", weights_only=False)
                assert all(torch.equal(v.cpu(), old["model"][k]) for k, v in model.state_dict().items())
                assert all(torch.equal(v.cpu(), old["prior"][k]) for k, v in prior.state_dict().items())
                save(output / "REPLAY.json", {"passed": True, "epoch": epoch, "model_prior_bitwise_match": True})
                del old
    del model, prior, opt, network, views
    gc.collect()
    if device.type == "cuda": torch.cuda.empty_cache()


def pair_diagnosis(pair, truth, raw_pred):
    a, b, w = [np.asarray(x) for x in pair]
    n = len(truth)
    same = truth[a] == truth[b]
    degree = np.bincount(np.concatenate([a,b]), minlength=n)
    table = np.zeros((int(raw_pred.max())+1, int(truth.max())+1), dtype=int)
    np.add.at(table, (raw_pred, truth), 1)
    row, col = linear_sum_assignment(-table)
    mapping = dict(zip(row, col))
    correct = np.array([mapping.get(int(x), -1) for x in raw_pred]) == truth
    errors = ~correct
    return {"pairs": len(a), "same_class_fraction": float(same.mean()) if len(a) else None,
        "weighted_same_class_fraction": float(np.average(same, weights=w)) if len(a) else None,
        "covered_samples": int((degree>0).sum()), "coverage": float((degree>0).mean()),
        "raw_misclustered_samples": int(errors.sum()),
        "covered_raw_misclustered": int(((degree>0)&errors).sum()),
        "edges_with_at_least_one_raw_error": int((errors[a]|errors[b]).sum()),
        "same_class_fraction_touching_raw_errors": float(same[errors[a]|errors[b]].mean()) if (errors[a]|errors[b]).any() else None}


def trace_diagnosis(trace, truth, device, check_solver=False):
    raw = trace["logp"].argmax(1)
    result = {"raw": base.evaluate_labels(raw, truth),
              "refined": base.evaluate_labels(trace["r"].argmax(1), truth)}
    for name in ["pos", "neg"]:
        pair = tuple(trace[f"{name}_{key}"] for key in ["src", "dst", "weight"])
        d = pair_diagnosis(pair, truth, raw)
        d["precision"] = d["same_class_fraction"] if name == "pos" else (None if d["same_class_fraction"] is None else 1.-d["same_class_fraction"])
        result[name] = d
    if check_solver:
        pairs = [tuple(torch.as_tensor(trace[f"{name}_{key}"], device=device) for key in ["src", "dst", "weight"]) for name in ["pos", "neg"]]
        logp = torch.as_tensor(trace["logp"], device=device)
        actual, info = solve_r(logp, *pairs)
        replay_error = float(np.max(np.abs(actual.cpu().numpy()-trace["r"])))
        assert np.allclose(actual.cpu().numpy(), trace["r"], rtol=1e-8, atol=1e-9), ("E inference replay differs", replay_error)
        longer, longer_info = solve_r(logp, *pairs, steps=800)
        result["solver"] = {"E200_replay_max_error": replay_error, "E200": info, "E800": longer_info,
            "additional_objective_drop": info["objective_after"]-longer_info["objective_after"],
            "mean_l1_200_vs800": float((actual-longer).abs().sum(1).mean()),
            "argmax_200_vs800": int((actual.argmax(1)!=longer.argmax(1)).sum())}
    return result


def threshold_scan(device):
    # All profiles already frozen before any truth-based diagnostic is read.
    rows = []
    views, truth = ref.read_data("uci6", device)
    for seed in SEEDS:
        model, prior, _ = ref.create_models(seed, views, device)
        g = load_geometry(seed, model, views)
        near = torch.as_tensor(g["near"], device=device)
        priority = negative_priority(len(truth), seed, device)
        for epoch in [0, 100, 200]:
            if epoch:
                state = torch.load(base.folder(seed, "em_only") / f"final{epoch}.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(state["model"]); prior.load_state_dict(state["prior"]); del state
            logp, agreement, _, _, _ = posterior(model, prior, views)
            raw = logp.argmax(1).cpu().numpy()
            for kernel in [.50,.70,.85]:
                for support in [1,2,3]:
                    pair = positive_pairs(g, {"kernel":kernel,"support":support}, device)
                    d = pair_diagnosis(tuple(x.cpu().numpy() for x in pair), truth, raw)
                    rows.append({"seed": seed, "epoch": epoch, "kind": "positive", "kernel": kernel,
                                 "support": support, "precision": d["same_class_fraction"], **d})
            for confidence in [.90,.95,.99,.999]:
                pair = negative_pairs(logp, agreement, near, priority, confidence)
                d = pair_diagnosis(tuple(x.cpu().numpy() for x in pair), truth, raw)
                rows.append({"seed":seed,"epoch":epoch,"kind":"negative","confidence":confidence,
                    "precision":None if d["same_class_fraction"] is None else 1.-d["same_class_fraction"],**d})
        del model, prior
    save(OUT / "THRESHOLD_SCAN.json", {"posthoc_only": True, "profiles_not_selected_by_these_labels": True, "rows": rows})
    lines = ["# 正负关系阈值诊断", "", "三种子6/5/7。正例图固定于预训练表示；负例使用已完成纯E/M模型。真实标签只在本诊断中计算精度，不过滤训练边。三个训练档位已在诊断前冻结，下面是同数据探索结果。", "",
             "## 正例：预训练几何阈值", "", "| 核权重阈值 | 最少视图支持 | 平均边数 | 正例正确率% | 样本覆盖率% |", "|---:|---:|---:|---:|---:|"]
    for kernel in [.50,.70,.85]:
        for support in [1,2,3]:
            selected = [x for x in rows if x["kind"]=="positive" and x["epoch"]==0 and x["kernel"]==kernel and x["support"]==support]
            means = [np.mean([x[k] for x in selected]) for k in ["pairs","precision","coverage"]]
            lines.append(f"| {kernel} | {support} | {means[0]:.0f} | {100*means[1]:.3f} | {100*means[2]:.2f} |")
    lines += ["", "## 负例：纯E/M第200轮模型", "", "两端置信度≥阈值，各自至少5/6次留一视图预测一致，预测异簇，后验重叠≤1−阈值，排除几何近邻，每端最多20个候选后去重。", "", "| 置信阈值 | 平均边数 | 负例正确率% | 样本覆盖率% |", "|---:|---:|---:|---:|"]
    for confidence in [.90,.95,.99,.999]:
        selected = [x for x in rows if x["kind"]=="negative" and x["epoch"]==200 and x["confidence"]==confidence]
        means = [np.mean([x[k] for x in selected]) for k in ["pairs","precision","coverage"]]
        lines.append(f"| {confidence} | {means[0]:.0f} | {100*means[1]:.3f} | {100*means[2]:.2f} |")
    (OUT / "THRESHOLD_SCAN.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print({"threshold_scan_complete":len(rows)}, flush=True)


def report_and_audit(device):
    protocol = read(OUT / "protocol.json")
    for path, digest in {**protocol["sources"], **protocol["initials"]}.items():
        assert base.fingerprint(Path(path)) == digest
    assert base.fingerprint(ref.HCL_ROOT / "data/handwritten.mat") == protocol["data_sha256"]
    views, truth = ref.read_data("uci6", device)
    assert all(torch.equal(x,y) for x,y in zip(views,features_only(device)))
    rows, audits = [], []
    for seed in SEEDS:
        for arm in PROFILES:
            output = folder(seed, arm)
            if not (output / "trained200.json").exists(): continue
            trained = read(output / "trained200.json")
            assert all(x["R_detached_unchanged_in_M"] and x["e"]["accepted"] for x in trained["history"])
            old = read(base.folder(seed,"em_only") / "batch_records.json")
            assert trained["records"] == old
            for epoch in BUDGETS:
                model, prior, epsilon = ref.create_models(seed, views, device)
                g = load_geometry(seed, model, views)
                near = torch.as_tensor(g["near"], device=device)
                priority = negative_priority(len(truth), seed, device)
                cp = torch.load(output / f"final{epoch}.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(cp["model"]); prior.load_state_dict(cp["prior"])
                trace = np.load(output / f"e_trace{epoch}.npz")
                assert np.array_equal(trace["r"], cp["last_train_r"].numpy())
                assert base.tensor_sha(cp["last_train_r"]) == trained["history"][epoch-1]["r_sha256"]
                metrics = base.evaluate(model, prior, views, truth, epsilon)
                fixed = base.fixed_objective(model, prior, views, "em_only", seed, device)
                assert fixed == trained["history"][epoch-1]["fixed_objective"]
                diagnosis = trace_diagnosis(trace, truth, device, check_solver=True)
                logp, agreement, _, _, _ = posterior(model, prior, views)
                pos = positive_pairs(g, PROFILES[arm], device)
                neg = negative_pairs(logp, agreement, near, priority, PROFILES[arm]["negative_confidence"])
                refined, e_stats = solve_r(logp, pos, neg)
                result = {"seed":seed,"arm":arm,"epoch":epoch,"final":metrics,"fixed_objective":fixed,
                    "last_training_E":diagnosis,"fresh_E":e_stats,
                    "fresh_refined_R":base.evaluate_labels(refined.argmax(1).cpu().numpy(),truth)}
                save(output / f"epoch{epoch}.json", result)
                ref.short.save_predictions(output / f"epoch{epoch}", model, prior, views, truth, epsilon)
                predictions = np.load(output / f"epoch{epoch}" / "predictions.npz")
                assert np.array_equal(predictions["labels"], truth)
                for key, mode in [("sampled","posterior_sampled_z"),("analytic","posterior_analytic")]:
                    assert base.evaluate_labels(predictions[key],truth) == metrics[mode]
                rows.append(result)
                audits.append({"seed":seed,"arm":arm,"epoch":epoch,"metrics":metrics,"E_solver":diagnosis["solver"]})
                del model, prior, cp
            print({"audit_complete":arm,"seed":seed},flush=True)
    summary = {"rows":rows,"profiles":PROFILES,"labels_in_training":False,"epochs":{}}
    lines = ["# E步约束R，M步固定R：正负阈值实验", "",
        "训练只加载X。E固定模型，最小化mean KL(R||P) + 正例加权平方距离 + 负例平均同簇概率；只优化R。M固定R，仅优化重构+0.1×VaDE正则，不附加表示对比损失。", "",
        "正例由固定预训练融合表示的互为10近邻、Gaussian核权重与六视图近邻支持筛选，不要求当前同簇，保留修正错分的可能。负例来自两端高置信、异簇、至少5/6留一视图一致，排除几何近邻。候选不是实际同/异类保证，正确率在训练后用标签测量。", "",
        "三个档位在训练前冻结：loose=(核0.50/支持1/负置信0.90)，medium=(0.70/2/0.95)，strict=(0.85/3/0.99)。λ+=λ−=1（相对于mean KL），每类边分别归一化。种子6/5/7来自历史标签筛选，本次无独立测试集；不宣称所有超参或所有对比学习已排除。", "",
        "## 共同终点模型表现", "", "| 方法 | 100轮采样ACC% | 200轮采样ACC% | 200轮解析ACC% |", "|---|---:|---:|---:|"]
    for arm in ["em_only"] + list(PROFILES):
        stats={}
        for epoch in BUDGETS:
            selected = [read(base.folder(s,"em_only") / f"epoch{epoch}.json") for s in SEEDS] if arm=="em_only" else [x for x in rows if x["arm"]==arm and x["epoch"]==epoch]
            if len(selected)!=3: continue
            stats[epoch] = ref.summarize(selected)
            summary["epochs"].setdefault(str(epoch),{})[arm]=stats[epoch]
        if len(stats)==2:
            lines.append(f"| {arm} | {100*stats[100]['posterior_sampled_z']['acc']['mean']:.3f} | {100*stats[200]['posterior_sampled_z']['acc']['mean']:.3f} | {100*stats[200]['posterior_analytic']['acc']['mean']:.3f} |")
    lines += ["", "## 第200轮实际E步骤的配对与R变化", "", "| 档位 | 正例数 | 正例正确率% | 正例覆盖率% | 负例正确率% | 原始R ACC% | 修改后R ACC% |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in PROFILES:
        selected = [x for x in rows if x["arm"]==arm and x["epoch"]==200]
        if len(selected)!=3: continue
        ds=[x["last_training_E"] for x in selected]
        def mean(f): return float(np.mean([f(d) for d in ds]))
        lines.append(f"| {arm} | {mean(lambda d:d['pos']['pairs']):.0f} | {100*mean(lambda d:d['pos']['precision']):.3f} | {100*mean(lambda d:d['pos']['coverage']):.2f} | {100*mean(lambda d:d['neg']['precision']):.3f} | {100*mean(lambda d:d['raw']['acc']):.3f} | {100*mean(lambda d:d['refined']['acc']):.3f} |")
    lines += ["", "原始/修改后R是第200次E（第199次M之后），与200轮终点模型读出不是同一个时刻；最终新模型再推断R的结果另见epoch200.json。", "",
        "## 预算与边界", "", "统一100/200轮，200轮结束；没有按种子最佳轮数截取，不声称已完全收敛。每轮记录E下降、R变化、配对数、实际M排列/epsilon。零约束seed6重放100轮要求与旧纯E/M全部模型张量逐位匹配。200步E求解另用800步离线检查；求解不足会如实报告。", "",
        "固定当前关系时，关系目标只依赖R，M不遗漏对模型的直接梯度；每轮根据模型刷新负例仍不具备固定全局目标的标准EM单调性保证。高精度低覆盖不自动意味着提高最终聚类。"]
    save(OUT / "summary.json", summary)
    (OUT / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    expected = len(SEEDS)*len(PROFILES)*len(BUDGETS)
    save(OUT / "FINAL_AUDIT.json", {"passed":len(audits)==expected,"models_recomputed":len(audits),
         "expected":expected,"paired_training_rng":True,"rows":audits})
    print({"finished_models":len(audits),"expected":expected},flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase", choices=["preflight","scan","train","report"])
    args=parser.parse_args()
    torch.set_num_threads(4)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase != "preflight": setup()
    if args.phase=="preflight": preflight(device)
    elif args.phase=="scan": threshold_scan(device)
    elif args.phase=="report": report_and_audit(device)
    else:
        preflight(device)
        run(6,"replay",device,target=100)
        for seed in SEEDS:
            for arm in PROFILES: run(seed,arm,device)
        print({"training_complete":True,"labels_not_loaded":"run report in separate process"},flush=True)


if __name__=="__main__": main()

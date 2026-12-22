"""基础目标与对比目标分开实现，以便单独检查梯度。"""
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from pairs import NegativeSet, make_negatives, make_positives
from path_gmm import analytic_logp
from consensus import choose_source


@dataclass
class Latent:
    mu: Tensor
    lv: Tensor
    z: Tensor


def base_loss(model, prior, batch):
    """保持原无图版损失与随机调用顺序。z 锚点复用重构用的那次采样。"""
    _, _, _, mu, lv = model.encode(batch)
    z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
    reconstruction = sum(F.mse_loss(decoder(z), x, reduction="none").sum(1).mean()
                         for decoder, x in zip(model.decoders, batch))
    gamma = prior.responsibilities(z)
    regularizer = prior.vae_regularizer(mu, lv, gamma)
    return reconstruction + 0.1 * regularizer, Latent(mu, lv, z)


def info_nce(anchor, positives, neg: NegativeSet, temperature, reduction):
    """逐正例计算。每个负簇先按有效个数求均值，或直接汇总所有有效项。"""
    a = F.normalize(anchor.double(), dim=-1)
    p = F.normalize(positives.double(), dim=-1)
    n = F.normalize(neg.points.double(), dim=-1)
    pos_logits = (a[:, None] * p).sum(-1) / temperature
    neg_logits = (a[:, None, None] * n).sum(-1) / temperature + neg.log_weight
    counts = neg.valid.sum(-1)
    if reduction == "mean":
        # 除以存活个数，保留后验权重本身的衰减作用。
        neg_logits = neg_logits - counts.clamp_min(1).double().log().unsqueeze(-1)

    active = counts.sum(1) > 0
    masked = neg_logits.masked_fill(~neg.valid, -torch.inf).flatten(1)
    # 全空行先用有限值代替，避免 logsumexp(-inf,...,-inf) 的未定义梯度。
    safe = torch.where(active[:, None], masked, 0.0)
    log_total = torch.logsumexp(safe, dim=1)
    per_anchor = F.softplus(log_total[:, None] - pos_logits).mean(1)
    return (per_anchor * active).sum() / active.sum().clamp_min(1), active


def contrast_loss(cfg, prior, latent, ctx, ids, positive_rng, negative_rng):
    anchor = latent.mu if cfg.anchor == "mu" else latent.z
    with torch.no_grad():
        probs = analytic_logp(prior, latent.mu, latent.lv).exp()
        owner = probs.argmax(1)
        if ctx.suggestions is not None:
            ctx.original[ids] = owner
            owner = choose_source(owner, ctx.suggestions[ids])
    means, _, chol = prior.path_parameters()
    pos, indices = make_positives(cfg, ctx, ids, anchor, latent.mu, latent.lv,
                                  owner, means, chol, positive_rng)
    neg = make_negatives(cfg, prior, probs, means, chol, ctx.scale, negative_rng, owner)
    loss, active = info_nce(anchor, pos, neg, cfg.temperature, cfg.reduction)
    stats = torch.stack([active.sum(), neg.eligible.sum() * neg.points.size(2), neg.valid.sum()])
    return loss, stats, indices, active

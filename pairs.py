"""只构造向量和权重，不使用标签。B 批量，K 分量数，M 每簇负样本数，D 潜在维数。"""
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from path_gmm import analytic_logp
from consensus import vote


@dataclass
class EpochContext:
    scale: Tensor                  # [K]
    keys: list[Tensor]             # 每项 [N,D]，已归一化的轮初近邻库
    suggestions: Tensor | None = None
    original: Tensor | None = None  # 记录构对前的实时预测，供离线核查


@dataclass
class NegativeSet:
    points: Tensor                 # [B,K,M,D]
    valid: Tensor                  # [B,K,M] 通过筛选的有效负样本
    log_weight: Tensor             # [B,K,M] 样本权重与负簇权重之积的对数
    eligible: Tensor               # [B,K] 筛选之前的可用负簇


@torch.no_grad()
def component_scales(cfg, progress, prior, probabilities=None):
    scale = torch.full_like(prior.path_logits, cfg.alpha)
    if cfg.scale == "fixed":
        return scale
    if cfg.scale == "linear":
        return scale.fill_(cfg.alpha_min + progress * (cfg.alpha_max - cfg.alpha_min))

    # 只对分到该簇的样本求平均。空簇回退到最小尺度。
    confidence, owner = probabilities.max(dim=1)
    total = torch.zeros_like(scale).scatter_add_(0, owner, confidence.to(scale))
    count = torch.bincount(owner, minlength=scale.numel())
    return cfg.alpha_min + (cfg.alpha_max - cfg.alpha_min) * total / count.clamp_min(1)


@torch.no_grad()
def prepare_epoch(cfg, progress, model, prior, views, view_ids=None):
    keys, probabilities = [], None
    need_keys = cfg.positive in ("view", "fused", "mixed")
    need_probs = cfg.scale == "adaptive" or cfg.positive == "consensus"
    if need_keys or need_probs:
        per_view, _, _, mu, lv = model.encode(views)
        if need_keys:
            targets = per_view if cfg.positive == "view" else [mu]
            keys = [F.normalize(x, dim=-1) for x in targets]
        if need_probs:
            probabilities = analytic_logp(prior, mu, lv).exp()
    ctx = EpochContext(component_scales(cfg, progress, prior, probabilities), keys)
    if cfg.positive == "consensus":
        if view_ids is None:
            raise ValueError("consensus 需要预先计算的原始视图近邻")
        ctx.suggestions = vote(probabilities, view_ids)
        ctx.original = torch.full_like(ctx.suggestions, -1)
    return ctx


@torch.no_grad()
def neighbors(anchor, keys, ids, k):
    """返回 [B,V,k] 全局对象编号。先排自身再取 Top-K，不能假设第一名就是自身。"""
    query = F.normalize(anchor, dim=-1)
    selected = []
    for key in keys:
        scores = query @ key.T
        scores.scatter_(1, ids[:, None], -torch.inf)
        selected.append(scores.topk(k, dim=1).indices)
    return torch.stack(selected, dim=1)


def make_positives(cfg, ctx, ids, anchor, mu, lv, owner, means, chol, rng):
    """真实邻居固定为轮初均值方向。生成正例使用与锚点独立的随机数。"""
    groups, selected = [], None
    if ctx.keys:
        selected = neighbors(anchor, ctx.keys, ids, cfg.topk)
        for v, key in enumerate(ctx.keys):
            groups.append(key[selected[:, v]])

    shape = (len(ids), cfg.positives, mu.size(-1))
    if cfg.positive in ("posterior", "mixed"):
        noise = torch.randn(shape, generator=rng, device=mu.device, dtype=mu.dtype)
        perturbation = noise * (0.5 * lv).exp()[:, None, :]
        groups.append(mu[:, None, :] + cfg.positive_scale * perturbation)
    elif cfg.positive in ("component", "consensus"):
        noise = torch.randn(shape, generator=rng, device=means.device, dtype=means.dtype)
        perturbation = noise @ chol[owner].transpose(-1, -2)
        groups.append(means[owner, None, :] + cfg.positive_scale * perturbation)

    points = torch.cat(groups, dim=1)
    return (points.detach() if cfg.mode == "detach" else points), selected


@torch.no_grad()
def negative_clusters(cfg, probabilities, positive_source=None):
    confidence, owner = probabilities.max(dim=1)
    if positive_source is not None:
        owner = positive_source
    mask = torch.ones_like(probabilities, dtype=torch.bool)
    mask.scatter_(1, owner[:, None], False)
    if cfg.clusters == "confident":
        mask &= confidence[:, None] >= cfg.anchor_confidence
    elif cfg.clusters == "low":
        mask &= probabilities < cfg.low_threshold
    weights = 1 - probabilities if cfg.clusters == "soft" else torch.ones_like(probabilities)
    return mask, weights


@torch.no_grad()
def point_policy(cfg, prior, points, whitened):
    """白化后的偏移量恰为 alpha * epsilon。筛选及权重只作为决策，不传梯度。"""
    shape = points.shape[:-1]
    valid = torch.ones(shape, dtype=torch.bool, device=points.device)
    log_weight = points.new_zeros(shape)
    if cfg.weighting == "distance":
        log_weight = -whitened.square().sum(-1) / (2 * cfg.distance_temp)
    if cfg.filtering != "none" or cfg.weighting == "posterior":
        # 分块限制 [B*K*M,K,D] 的中间内存
        flat = points.reshape(-1, points.size(-1))
        parts = [prior.log_joint(z).log_softmax(1) for z in flat.split(4096)]
        log_p = torch.cat(parts).reshape(*shape, -1)
        source = torch.arange(shape[1], device=points.device)[None, :, None]
        assigned = log_p.gather(-1, source.expand(shape).unsqueeze(-1)).squeeze(-1)
        if cfg.filtering == "match":
            valid = log_p.argmax(-1) == source
        elif cfg.filtering == "confident":
            valid = assigned.exp() >= cfg.sample_confidence
        if cfg.weighting == "posterior":
            log_weight = assigned
    return valid, log_weight


def make_negatives(cfg, prior, probabilities, means, chol, scale, rng, positive_source=None):
    """每个锚点、每个候选簇独立抽样。每次使用本批最新的中心和 Cholesky 因子。"""
    eligible, cluster_weight = negative_clusters(cfg, probabilities, positive_source)
    batch, components = probabilities.shape
    # 在零尺度下每簇只保留一个中心，避免 sum 模式把同一点重复 M 次。
    centers_only = cfg.scale == "fixed" and cfg.alpha == 0
    count = 1 if centers_only else cfg.negatives
    shape = (batch, components, count, means.size(-1))
    noise = torch.randn(shape, generator=rng, device=means.device, dtype=means.dtype)
    whitened = noise * scale[None, :, None, None]
    points = means[None, :, None, :] + whitened @ chol.transpose(-1, -2)
    if cfg.mode == "detach":
        points = points.detach()
    valid, log_weight = point_policy(cfg, prior, points, whitened)
    valid &= eligible[:, :, None]
    log_weight = log_weight + cluster_weight.log()[:, :, None]
    return NegativeSet(points, valid, log_weight, eligible)

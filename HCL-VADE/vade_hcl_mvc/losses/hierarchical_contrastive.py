from __future__ import annotations

from typing import Mapping, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F


def masked_ratio_contrastive(query: Tensor, key: Tensor, positive: Tensor, negative: Tensor, temperature: float) -> Tensor:
    """Paper-style -log(sum positive exp(sim/tau) / sum negative exp(sim/tau))."""
    logits = F.normalize(query, dim=1) @ F.normalize(key, dim=1).T / temperature
    neg_inf = torch.finfo(logits.dtype).min
    positive_logsum = logits.masked_fill(~positive, neg_inf).logsumexp(dim=1)
    negative_logsum = logits.masked_fill(~negative, neg_inf).logsumexp(dim=1)
    valid = positive.any(dim=1) & negative.any(dim=1)
    if not valid.any():
        return logits.sum() * 0.0
    return -(positive_logsum[valid] - negative_logsum[valid]).sum()


def balanced_soft_pair_bce(
    query: Tensor,
    key: Tensor,
    posterior: Tensor,
    reliability: Tensor,
    temperature: float,
    logit_bias: float = 0.0,
) -> Tensor:
    """Balanced Bernoulli pair loss with frozen posterior pair probabilities."""
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if posterior.ndim != 2 or posterior.shape[0] != query.shape[0]:
        raise ValueError("posterior must have shape [batch, clusters].")
    if reliability.shape != (query.shape[0],):
        raise ValueError("reliability must have shape [batch].")
    logits = F.normalize(query, dim=1) @ F.normalize(key, dim=1).T
    logits = logits / temperature + logit_bias
    affinity = posterior @ posterior.T
    pair_weight = reliability[:, None] * reliability[None, :]
    off_diagonal = ~torch.eye(
        query.shape[0], dtype=torch.bool, device=query.device)
    pair_weight = pair_weight * off_diagonal
    positive_weight = pair_weight * affinity
    negative_weight = pair_weight * (1.0 - affinity)
    eps = torch.finfo(logits.dtype).eps
    positive = -(positive_weight * F.logsigmoid(logits)).sum()
    negative = -(negative_weight * F.logsigmoid(-logits)).sum()
    return (
        positive / positive_weight.sum().clamp_min(eps)
        + negative / negative_weight.sum().clamp_min(eps)
    )


def supervised_contrastive_loss(
    features: Tensor,
    labels: Tensor,
    temperature: float,
) -> Tensor:
    """Full-batch supervised contrastive loss on one feature per sample."""
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if labels.shape != (features.shape[0],):
        raise ValueError("labels must have shape [batch].")
    normalized = F.normalize(features, dim=1)
    logits = normalized @ normalized.T / temperature
    off_diagonal = ~torch.eye(
        features.shape[0], dtype=torch.bool, device=features.device)
    positive = labels[:, None].eq(labels[None, :]) & off_diagonal
    valid = positive.any(dim=1)
    if not valid.any():
        return features.sum() * 0.0
    neg_inf = torch.finfo(logits.dtype).min
    log_denominator = logits.masked_fill(
        ~off_diagonal, neg_inf).logsumexp(dim=1)
    mean_positive_logit = (
        (logits * positive).sum(dim=1)
        / positive.sum(dim=1).clamp_min(1))
    return (log_denominator[valid] - mean_positive_logit[valid]).mean()


def prototype_contrastive_loss(
    features: Tensor,
    labels: Tensor,
    num_classes: int,
    temperature: float,
) -> Tensor:
    """Class-prototype cross entropy with detached full-batch centroids."""
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if labels.shape != (features.shape[0],):
        raise ValueError("labels must have shape [batch].")
    if labels.min() < 0 or labels.max() >= num_classes:
        raise ValueError("labels must be in [0, num_classes).")
    normalized = F.normalize(features, dim=1)
    one_hot = F.one_hot(labels, num_classes=num_classes).to(features.dtype)
    mass = one_hot.sum(dim=0)
    if (mass == 0).any():
        raise ValueError("Every class must occur in the full batch.")
    prototypes = one_hot.T @ normalized / mass[:, None]
    prototypes = F.normalize(prototypes.detach(), dim=1)
    logits = normalized @ prototypes.T / temperature
    return F.cross_entropy(logits, labels)


def soft_supervised_contrastive_loss(
    features: Tensor,
    posterior: Tensor,
    reliability: Tensor,
    temperature: float,
) -> Tensor:
    """SupCon with frozen soft class affinity and reliability weighting."""
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if posterior.ndim != 2 or posterior.shape[0] != features.shape[0]:
        raise ValueError("posterior must have shape [batch, clusters].")
    if reliability.shape != (features.shape[0],):
        raise ValueError("reliability must have shape [batch].")
    normalized = F.normalize(features, dim=1)
    logits = normalized @ normalized.T / temperature
    off_diagonal = ~torch.eye(
        features.shape[0], dtype=torch.bool, device=features.device)
    key_weight = reliability[None, :].expand_as(logits) * off_diagonal
    valid_key = key_weight > 0
    eps = torch.finfo(logits.dtype).eps
    weighted_logits = logits + key_weight.clamp_min(eps).log()
    neg_inf = torch.finfo(logits.dtype).min
    log_denominator = weighted_logits.masked_fill(
        ~valid_key, neg_inf).logsumexp(dim=1)
    log_probability = weighted_logits - log_denominator[:, None]
    log_probability = torch.where(
        valid_key, log_probability, torch.zeros_like(log_probability))
    affinity = posterior @ posterior.T
    target_weight = affinity * key_weight
    target_mass = target_weight.sum(dim=1)
    valid_anchor = (reliability > 0) & (target_mass > eps)
    if not valid_anchor.any():
        return features.sum() * 0.0
    per_anchor = -(
        target_weight * log_probability).sum(dim=1) / target_mass.clamp_min(eps)
    anchor_weight = reliability * valid_anchor
    return (per_anchor * anchor_weight).sum() / anchor_weight.sum().clamp_min(eps)


@torch.no_grad()
def build_master_neighborhood_masks(
    features: Tensor,
    posterior: Tensor,
    num_neighbors: int,
) -> Mapping[str, Tensor]:
    """Build directed MASTER-style approach/leave/stay relations.

    This project adaptation computes cosine KNN on deterministic fused mu.
    Neighbor/same-cluster pairs approach, while non-neighbor/different-cluster
    pairs leave. The two conflicting cases are excluded from both the target
    and the contrastive denominator.
    """
    if features.ndim != 2:
        raise ValueError("features must have shape [batch, dimension].")
    if posterior.ndim != 2 or posterior.shape[0] != features.shape[0]:
        raise ValueError("posterior must have shape [batch, clusters].")
    sample_count = features.shape[0]
    if not 1 <= num_neighbors < sample_count:
        raise ValueError(
            "num_neighbors must be in [1, batch_size - 1].")

    normalized = F.normalize(features.detach(), dim=1)
    similarity = normalized @ normalized.T
    diagonal = torch.eye(
        sample_count, dtype=torch.bool, device=features.device)
    neighbor_indices = similarity.masked_fill(
        diagonal, torch.finfo(similarity.dtype).min
    ).topk(num_neighbors, dim=1, largest=True, sorted=False).indices
    neighbor = torch.zeros_like(diagonal)
    neighbor.scatter_(1, neighbor_indices, True)

    labels = posterior.detach().argmax(dim=1)
    same_cluster = labels[:, None].eq(labels[None, :])
    off_diagonal = ~diagonal
    approach = neighbor & same_cluster & off_diagonal
    leave = ~neighbor & ~same_cluster & off_diagonal
    near_different = neighbor & ~same_cluster & off_diagonal
    far_same = ~neighbor & same_cluster & off_diagonal
    return {
        "candidate": approach | leave,
        "positive": approach,
        "approach": approach,
        "leave": leave,
        "near_different": near_different,
        "far_same": far_same,
    }


def master_neighborhood_soft_supervised_contrastive_loss(
    features: Tensor,
    posterior: Tensor,
    reliability: Tensor,
    temperature: float,
    relations: Mapping[str, Tensor],
) -> Tensor:
    """Soft-SupCon restricted by MASTER-style pair-level relations."""
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if posterior.ndim != 2 or posterior.shape[0] != features.shape[0]:
        raise ValueError("posterior must have shape [batch, clusters].")
    if reliability.shape != (features.shape[0],):
        raise ValueError("reliability must have shape [batch].")
    expected_shape = (features.shape[0], features.shape[0])
    candidate = relations["candidate"]
    positive = relations["positive"]
    if candidate.shape != expected_shape or positive.shape != expected_shape:
        raise ValueError("relation masks must have shape [batch, batch].")
    if candidate.dtype != torch.bool or positive.dtype != torch.bool:
        raise ValueError("relation masks must be boolean tensors.")
    if (positive & ~candidate).any():
        raise ValueError("Every positive relation must be a candidate.")

    normalized = F.normalize(features, dim=1)
    logits = normalized @ normalized.T / temperature
    key_weight = reliability[None, :].expand_as(logits) * candidate
    valid_key = key_weight > 0
    eps = torch.finfo(logits.dtype).eps
    weighted_logits = logits + key_weight.clamp_min(eps).log()
    neg_inf = torch.finfo(logits.dtype).min
    log_denominator = weighted_logits.masked_fill(
        ~valid_key, neg_inf).logsumexp(dim=1)
    log_probability = weighted_logits - log_denominator[:, None]
    log_probability = torch.where(
        valid_key, log_probability, torch.zeros_like(log_probability))

    affinity = posterior @ posterior.T
    target_weight = affinity * key_weight * positive
    target_mass = target_weight.sum(dim=1)
    valid_anchor = (
        (reliability > 0)
        & valid_key.any(dim=1)
        & (target_mass > eps)
    )
    if not valid_anchor.any():
        return features.sum() * 0.0
    per_anchor = -(
        target_weight * log_probability).sum(dim=1) / target_mass.clamp_min(eps)
    anchor_weight = reliability * valid_anchor
    return (per_anchor * anchor_weight).sum() / anchor_weight.sum().clamp_min(eps)


def soft_prototype_contrastive_loss(
    features: Tensor,
    posterior: Tensor,
    reliability: Tensor,
    temperature: float,
) -> Tensor:
    """Soft-target prototype CE using frozen responsibility-weighted centroids."""
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if posterior.ndim != 2 or posterior.shape[0] != features.shape[0]:
        raise ValueError("posterior must have shape [batch, clusters].")
    if reliability.shape != (features.shape[0],):
        raise ValueError("reliability must have shape [batch].")
    eps = torch.finfo(features.dtype).eps
    normalized = F.normalize(features, dim=1)
    weighted_posterior = posterior * reliability[:, None]
    mass = weighted_posterior.sum(dim=0)
    if (mass <= eps).any():
        raise ValueError("Every soft cluster must have positive reliable mass.")
    prototypes = weighted_posterior.T @ normalized / mass[:, None]
    prototypes = F.normalize(prototypes.detach(), dim=1)
    logits = normalized @ prototypes.T / temperature
    target = posterior / posterior.sum(dim=1, keepdim=True).clamp_min(eps)
    per_sample = -(target * F.log_softmax(logits, dim=1)).sum(dim=1)
    if reliability.sum() <= eps:
        return features.sum() * 0.0
    return (per_sample * reliability).sum() / reliability.sum()


def hierarchical_soft_pair_loss(
    single_features: Sequence[Tensor],
    consensus_feature: Tensor,
    teacher: Mapping[str, Tensor],
    temperature: float,
    aggregation: str = "mcsf_source",
    logit_bias: float = 0.0,
) -> Mapping[str, Tensor]:
    posterior = teacher["posterior"]
    reliability = teacher["reliability"]
    vsp_terms = torch.stack([
        balanced_soft_pair_bce(
            feature, feature, posterior, reliability, temperature, logit_bias)
        for feature in single_features
    ])
    vca_terms = torch.stack([
        balanced_soft_pair_bce(
            feature, consensus_feature, posterior, reliability,
            temperature, logit_bias)
        for feature in single_features
    ])
    csr_term = balanced_soft_pair_bce(
        consensus_feature, consensus_feature, posterior, reliability,
        temperature, logit_bias)
    if aggregation == "mcsf_source":
        vsp, vca = vsp_terms.sum(), vca_terms.sum()
        csr = len(single_features) * csr_term
    elif aggregation == "idea_normalized":
        vsp, vca, csr = vsp_terms.mean(), vca_terms.mean(), csr_term
    else:
        raise ValueError(f"Unsupported contrastive aggregation: {aggregation}")
    return {"vsp": vsp, "vca": vca, "csr": csr}


def hierarchical_contrastive_loss(
    single_mu: Sequence[Tensor],
    consensus_mu: Tensor,
    pairs: Mapping[str, Tensor],
    temperature: float,
    aggregation: str = "mcsf_source",
) -> Mapping[str, Tensor]:
    positive, negative = pairs["positive"], pairs["negative"]
    vsp_terms = torch.stack([masked_ratio_contrastive(mu, mu, positive, negative, temperature) for mu in single_mu])
    vca_terms = torch.stack([masked_ratio_contrastive(mu, consensus_mu, positive, negative, temperature) for mu in single_mu])
    csr_term = masked_ratio_contrastive(consensus_mu, consensus_mu, positive, negative, temperature)
    if aggregation == "mcsf_source":
        # Eq. (10) and the released MCSF code sum over views; CSR is therefore
        # counted once per view inside the outer sum.
        vsp, vca, csr = vsp_terms.sum(), vca_terms.sum(), len(single_mu) * csr_term
    elif aggregation == "idea_normalized":
        # Normalized variant documented in the V1 idea, useful as an ablation.
        vsp, vca, csr = vsp_terms.mean(), vca_terms.mean(), csr_term
    else:
        raise ValueError(f"Unsupported contrastive aggregation: {aggregation}")
    return {"vsp": vsp, "vca": vca, "csr": csr}

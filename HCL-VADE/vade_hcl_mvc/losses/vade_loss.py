from __future__ import annotations

from typing import Mapping, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F


def _gmm_regularizer(mu: Tensor, logvar: Tensor, gamma: Tensor, gmm: object) -> Tensor:
    prior_var = gmm.log_vars.exp().unsqueeze(0)
    q_var = logvar.exp().unsqueeze(1)
    delta_sq = (mu.unsqueeze(1) - gmm.means.unsqueeze(0)).pow(2)
    expected_neg_log_prior = 0.5 * (gmm.log_vars.unsqueeze(0) + (q_var + delta_sq) / prior_var).sum(dim=-1)
    mixture_nll = -(gamma * torch.log_softmax(gmm.mixture_logits, dim=0).unsqueeze(0)).sum(dim=1)
    categorical_entropy = (gamma * gamma.clamp_min(1e-8).log()).sum(dim=1)
    posterior_entropy = -0.5 * (1.0 + logvar).sum(dim=1)
    return ((gamma * expected_neg_log_prior).sum(dim=1) + mixture_nll + categorical_entropy + posterior_entropy).mean()


def vade_loss(x: Tensor, output: Mapping[str, Tensor], gmm: object, regularizer_weight: float = 0.1) -> Tensor:
    reconstruction = F.mse_loss(output["recon"], x, reduction="none").sum(dim=1).mean()
    return reconstruction + regularizer_weight * _gmm_regularizer(output["mu"], output["logvar"], output["gamma"], gmm)


def multiview_vade_loss(views: Sequence[Tensor], output: Mapping[str, Tensor | list[Tensor]], gmm: object, regularizer_weight: float = 0.1) -> Tensor:
    reconstruction = sum(F.mse_loss(recon, x, reduction="none").sum(dim=1).mean() for x, recon in zip(views, output["recons"]))
    return reconstruction + regularizer_weight * _gmm_regularizer(output["mu"], output["logvar"], output["gamma"], gmm)

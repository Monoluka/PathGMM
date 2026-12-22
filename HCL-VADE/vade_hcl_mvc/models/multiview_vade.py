from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch import Tensor, nn

from .vade import GMMHead, make_mlp


class MultiViewVaDE(nn.Module):
    """AAAI-style shared latent VaDE with learned non-negative view weights."""

    def __init__(self, input_dims: Sequence[int], latent_dim: int, hidden_dims: Sequence[int], num_clusters: int, decoder_activation: str = "sigmoid") -> None:
        super().__init__()
        self.encoders = nn.ModuleList([make_mlp(dim, hidden_dims, 2 * latent_dim) for dim in input_dims])
        self.decoders = nn.ModuleList([make_mlp(latent_dim, tuple(reversed(hidden_dims)), dim, decoder_activation) for dim in input_dims])
        self.view_logits = nn.Parameter(torch.zeros(len(input_dims)))
        self.gmm = GMMHead(latent_dim, num_clusters)

    def encode(self, views: Sequence[Tensor]) -> tuple[list[Tensor], list[Tensor], Tensor, Tensor, Tensor]:
        encoded = [encoder(x) for encoder, x in zip(self.encoders, views)]
        per_view_mu = [item.chunk(2, dim=1)[0] for item in encoded]
        per_view_logvar = [item.chunk(2, dim=1)[1] for item in encoded]
        weights = torch.softmax(self.view_logits, dim=0)
        mu = sum(weight * value for weight, value in zip(weights, per_view_mu))
        # The released DMVCVAE ``mixture_z`` uses
        # sum_v zeta_v * exp(logvar_v), i.e. a linear variance mixture.
        variance = sum(weight * value.exp() for weight, value in zip(weights, per_view_logvar))
        return per_view_mu, per_view_logvar, weights, mu, variance.log()

    def forward(self, views: Sequence[Tensor]) -> Dict[str, Tensor | list[Tensor]]:
        per_view_mu, per_view_logvar, weights, mu, logvar = self.encode(views)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return {"per_view_mu": per_view_mu, "per_view_logvar": per_view_logvar, "view_weights": weights,
                "mu": mu, "logvar": logvar, "z": z, "recons": [decoder(z) for decoder in self.decoders],
                "gamma": self.gmm.responsibilities(mu, logvar)}

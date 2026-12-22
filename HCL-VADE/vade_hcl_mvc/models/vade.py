from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def make_mlp(input_dim: int, hidden_dims: Sequence[int], output_dim: int, output_activation: str | None = None) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_dim
    for width in hidden_dims:
        layers.extend((nn.Linear(previous, width), nn.ReLU()))
        previous = width
    layers.append(nn.Linear(previous, output_dim))
    if output_activation == "sigmoid":
        layers.append(nn.Sigmoid())
    elif output_activation not in (None, "linear"):
        raise ValueError(f"Unsupported output activation: {output_activation}")
    return nn.Sequential(*layers)


class GMMHead(nn.Module):
    """Diagonal GMM with deterministic posterior expectation responsibilities."""

    def __init__(self, latent_dim: int, num_clusters: int) -> None:
        super().__init__()
        self.mixture_logits = nn.Parameter(torch.zeros(num_clusters))
        self.means = nn.Parameter(torch.zeros(num_clusters, latent_dim))
        self.log_vars = nn.Parameter(torch.zeros(num_clusters, latent_dim))

    def responsibilities(self, mu: Tensor, logvar: Tensor) -> Tensor:
        # E_q[log p(z, c)] used by the V1.0 design; no sampled z is involved.
        q_var = logvar.exp().unsqueeze(1)
        prior_var = self.log_vars.exp().unsqueeze(0)
        delta_sq = (mu.unsqueeze(1) - self.means.unsqueeze(0)).pow(2)
        logits = F.log_softmax(self.mixture_logits, dim=0).unsqueeze(0)
        logits = logits - 0.5 * (self.log_vars.unsqueeze(0) + (q_var + delta_sq) / prior_var).sum(dim=-1)
        return F.softmax(logits, dim=1)


class SingleViewVaDE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, hidden_dims: Sequence[int], num_clusters: int, decoder_activation: str = "sigmoid") -> None:
        super().__init__()
        self.encoder = make_mlp(input_dim, hidden_dims, 2 * latent_dim)
        self.decoder = make_mlp(latent_dim, tuple(reversed(hidden_dims)), input_dim, decoder_activation)
        self.gmm = GMMHead(latent_dim, num_clusters)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        # The released DMVCVAE network exposes its ``var`` head directly as
        # log-variance. In particular, the supplied UCI6 checkpoint has valid
        # values below -12 for several views. Clamping changes its posterior.
        return mu, logvar

    @staticmethod
    def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
        return mu + torch.randn_like(mu) * (0.5 * logvar).exp()

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return {"mu": mu, "logvar": logvar, "z": z, "recon": self.decoder(z), "gamma": self.gmm.responsibilities(mu, logvar)}

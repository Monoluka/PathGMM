"""A two-layer Deep GMM prior for a single-view VaDE latent space.

Each complete path is a Gaussian.  The path means and full covariance matrices
share affine transforms across paths, as in van den Oord and Schrauwen (2014).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class DeepGMMPrior(nn.Module):
    def __init__(self, dimension: int, first_layer: int = 5, second_layer: int = 2,
                 covariance_floor: float = 1e-4) -> None:
        super().__init__()
        if dimension < 1 or first_layer < 1 or second_layer < 1:
            raise ValueError("All dimensions and component counts must be positive")
        self.dimension = dimension
        self.first_layer = first_layer
        self.second_layer = second_layer
        self.num_paths = first_layer * second_layer
        self.covariance_floor = covariance_floor
        identity = torch.eye(dimension, dtype=torch.float64)
        self.first_transforms = nn.Parameter(identity.repeat(first_layer, 1, 1))
        self.first_biases = nn.Parameter(torch.zeros(first_layer, dimension, dtype=torch.float64))
        self.second_transforms = nn.Parameter(identity.repeat(second_layer, 1, 1))
        self.second_biases = nn.Parameter(torch.zeros(second_layer, dimension, dtype=torch.float64))
        self.register_buffer("log_path_probabilities", torch.full(
            (self.num_paths,), -math.log(self.num_paths), dtype=torch.float64))

    def path_parameters(self) -> tuple[Tensor, Tensor, Tensor]:
        # Path ordering is (first_component, second_component).
        transforms = torch.einsum("jdh,ihk->ijdk", self.second_transforms,
                                  self.first_transforms).reshape(self.num_paths, self.dimension, self.dimension)
        means = (
            torch.einsum("jdh,ih->ijd", self.second_transforms, self.first_biases)
            + self.second_biases.unsqueeze(0)
        ).reshape(self.num_paths, self.dimension)
        covariance = transforms @ transforms.transpose(-1, -2)
        covariance = covariance + self.covariance_floor * torch.eye(
            self.dimension, dtype=covariance.dtype, device=covariance.device)
        return means, covariance, torch.linalg.cholesky(covariance)

    def log_joint(self, z: Tensor) -> Tensor:
        means, _, chol = self.path_parameters()
        delta = z.to(torch.float64).unsqueeze(1) - means.unsqueeze(0)
        solved = torch.linalg.solve_triangular(
            chol.unsqueeze(0), delta.unsqueeze(-1), upper=False).squeeze(-1)
        quadratic = solved.square().sum(dim=-1)
        logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)
        return self.log_path_probabilities.unsqueeze(0) - 0.5 * (
            self.dimension * math.log(2.0 * math.pi) + logdet.unsqueeze(0) + quadratic)

    def responsibilities(self, z: Tensor) -> Tensor:
        return torch.softmax(self.log_joint(z), dim=1)

    def vae_regularizer(self, mu: Tensor, logvar: Tensor, gamma: Tensor) -> Tensor:
        means, covariance, chol = self.path_parameters()
        mu64, logvar64, gamma64 = mu.double(), logvar.double(), gamma.double()
        delta = mu64.unsqueeze(1) - means.unsqueeze(0)
        solved = torch.linalg.solve_triangular(
            chol.unsqueeze(0), delta.unsqueeze(-1), upper=False).squeeze(-1)
        quadratic = solved.square().sum(dim=-1)
        precision = torch.cholesky_inverse(chol)
        trace = (logvar64.exp().unsqueeze(1)
                 * torch.diagonal(precision, dim1=-2, dim2=-1).unsqueeze(0)).sum(dim=-1)
        logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)
        expected_neg_log_prior = 0.5 * (
            self.dimension * math.log(2.0 * math.pi)
            + logdet.unsqueeze(0) + quadratic + trace)
        mixture_nll = -(gamma64 * self.log_path_probabilities.unsqueeze(0)).sum(dim=1)
        categorical_entropy = (gamma64 * gamma64.clamp_min(1e-12).log()).sum(dim=1)
        posterior_log_density = -0.5 * (
            self.dimension * (1.0 + math.log(2.0 * math.pi)) + logvar64.sum(dim=1))
        return ((gamma64 * expected_neg_log_prior).sum(dim=1)
                + mixture_nll + categorical_entropy + posterior_log_density).mean()

    @torch.no_grad()
    def set_initial_parameters(self, first_means: Tensor, second_offsets: Tensor,
                               first_covariances: Tensor, path_counts: Tensor) -> None:
        if first_means.shape != self.first_biases.shape:
            raise ValueError("Incorrect first-layer means shape")
        if second_offsets.shape != self.second_biases.shape:
            raise ValueError("Incorrect second-layer offsets shape")
        self.first_biases.copy_(first_means.double())
        self.second_biases.copy_(second_offsets.double())
        self.first_transforms.copy_(torch.linalg.cholesky(
            first_covariances.double() + self.covariance_floor * torch.eye(self.dimension,
                dtype=torch.float64, device=first_covariances.device)))
        self.second_transforms.copy_(torch.eye(self.dimension, dtype=torch.float64,
                                                device=first_means.device).repeat(self.second_layer, 1, 1))
        probabilities = (path_counts.double() + 1.0) / (path_counts.sum() + self.num_paths)
        self.log_path_probabilities.copy_(probabilities.log())

    @torch.no_grad()
    def sufficient_statistics(self, mu: Tensor, logvar: Tensor, gamma: Tensor
                              ) -> tuple[Tensor, Tensor, Tensor]:
        mu64, variance64, gamma64 = mu.double(), logvar.double().exp(), gamma.double()
        counts = gamma64.sum(dim=0)
        first_moment = gamma64.transpose(0, 1) @ mu64
        second_moment = torch.einsum("np,nd,ne->pde", gamma64, mu64, mu64)
        second_moment = second_moment + torch.diag_embed(gamma64.transpose(0, 1) @ variance64)
        return counts.detach(), first_moment.detach(), second_moment.detach()

    def m_step(self, stats: tuple[Tensor, Tensor, Tensor], max_iter: int = 20) -> float:
        """Generalized EM M-step: fixed responsibilities, L-BFGS for tied affines."""
        counts, first_moment, second_moment = stats
        with torch.no_grad():
            probabilities = (counts + 1e-3) / (counts.sum() + 1e-3 * self.num_paths)
            self.log_path_probabilities.copy_(probabilities.log())
        def objective() -> Tensor:
            means, _, chol = self.path_parameters()
            centered = (second_moment
                        - torch.einsum("pd,pe->pde", means, first_moment)
                        - torch.einsum("pd,pe->pde", first_moment, means)
                        + counts[:, None, None] * torch.einsum("pd,pe->pde", means, means))
            trace = torch.diagonal(torch.cholesky_solve(centered, chol), dim1=-2, dim2=-1).sum(dim=-1)
            logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)
            loss = 0.5 * (counts * logdet + trace).sum() / counts.sum().clamp_min(1)
            if not torch.isfinite(loss):
                raise FloatingPointError("Deep GMM M-step produced a non-finite objective")
            return loss

        # The 2014 paper optimizes one layer at a time, from the output side
        # toward the base Gaussian, while keeping the E-step fixed.
        for parameters in (
            [self.second_transforms, self.second_biases],
            [self.first_transforms, self.first_biases],
        ):
            optimizer = torch.optim.LBFGS(
                parameters, lr=0.5, max_iter=max_iter,
                line_search_fn="strong_wolfe")

            def closure() -> Tensor:
                self.zero_grad(set_to_none=True)
                loss = objective()
                loss.backward()
                return loss

            optimizer.step(closure)
        return float(objective().detach())

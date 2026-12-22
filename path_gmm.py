import math
import numpy as np
import torch
from torch import Tensor,nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

class PathGMM(nn.Module):
    def __init__(self, dimension: int, first_layer: int = 2, second_layer: int = 5,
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
        self.path_logits = nn.Parameter(torch.zeros(self.num_paths, dtype=torch.float64))

    @property
    def log_path_probabilities(self):
        return F.log_softmax(self.path_logits, dim=0)

    def path_parameters(self) -> tuple[Tensor, Tensor, Tensor]:
        # 物理编号 k=5a+b。T=B_b A_a，中心为 B_b b_a+c_b。十个分量共享两组 A、五组 B。
        # 协方差 TTᵀ+δI，Cholesky 用于稳定求密度和马氏距离。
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
# 每行一个样本。对 q 的方差做解析积分，gamma 加权各路径负对数密度。
        # 再加类别 KL 的权重及熵项与连续后验的负熵，最后取批均值。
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


def gaussian_kl_matrix(prior, mu, logvar):
    """D[n,c] = KL(N(mu_n, diag(exp(logvar_n))) || path_c)."""
    means, _, chol = prior.path_parameters()
    mu, logvar = mu.double(), logvar.double()
    delta = mu[:, None] - means[None]
    solved = torch.linalg.solve_triangular(
        chol[None], delta[..., None], upper=False).squeeze(-1)
    precision = torch.cholesky_inverse(chol)
    trace = (logvar.exp()[:, None] * precision.diagonal(dim1=-2, dim2=-1)[None]).sum(-1)
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    return 0.5 * (logdet[None] - logvar.sum(-1, keepdim=True) - mu.shape[-1]
                  + trace + solved.square().sum(-1))

def analytic_logp(prior,mu,logvar):
    """[N,10]。每条路径的 log 权重减 KL(q_i||路径高斯)，随后在路径维归一化。"""
    return (prior.log_path_probabilities[None]-gaussian_kl_matrix(prior,mu,logvar)).log_softmax(1)

def direct_kmeans_2xm(latent: np.ndarray, seed: int, paths: int
                     ) -> tuple[dict[str, np.ndarray], dict]:
    latent = np.asarray(latent, dtype=np.float64)
    if latent.ndim != 2 or latent.shape[1] < 2:
        raise ValueError("Expected a two-dimensional latent array with dimension >= 2")
    if paths < 2 or paths % 2:
        raise ValueError("The number of paths must be even and at least two")
    fitted = KMeans(n_clusters=paths, n_init=20, random_state=seed).fit(latent)
    centers = fitted.cluster_centers_
    d = latent.shape[1]
    eye = np.eye(d)

    def pairings(indices: tuple[int, ...]):
        if not indices:
            yield ()
            return
        first = indices[0]
        for position in range(1, len(indices)):
            second = indices[position]
            remaining = indices[1:position] + indices[position + 1:]
            for rest in pairings(remaining):
                yield ((first, second),) + rest

    def score(pairs: tuple[tuple[int, int], ...]) -> tuple[float, float]:
        distances = np.array([np.linalg.norm(centers[j] - centers[i]) for i, j in pairs])
        return float(np.var(np.log(distances))), float(distances.mean())

    assert paths == 10
    # 枚举十个中心的五组配对，使对数间距方差最小。
    pairs = min(pairings(tuple(range(paths))), key=score)
    distances = np.array([np.linalg.norm(centers[j] - centers[i]) for i, j in pairs])
    if np.any(distances < 1e-10):
        raise ValueError("K-means produced coincident centers")
    # 共同基准长度和各组 Householder 变换使初始路径中心逐一命中 K-means 中心。
    reference = float(np.median(distances))
    second_transforms = []
    second_biases = []
    for (i, j), distance in zip(pairs, distances):
        target = (centers[j] - centers[i]) / distance
        reflection = eye[:, 0] - target
        if np.linalg.norm(reflection) < 1e-10:
            rotation = eye
        else:
            rotation = eye - 2 * np.outer(reflection, reflection) / np.dot(reflection, reflection)
        scaling = eye.copy()
        scaling[0, 0] = distance / reference
        second_transforms.append(rotation @ scaling)
        second_biases.append(centers[i])
    first_biases = np.zeros((2, d))
    first_biases[1, 0] = reference
    transforms = np.stack(second_transforms)
    offsets = np.stack(second_biases)
    mapped = (np.einsum("jdh,ih->ijd", transforms, first_biases)
              + offsets[None]).reshape(paths, d)
    desired = np.stack([centers[[i for i, _ in pairs]],
                        centers[[j for _, j in pairs]]]).reshape(paths, d)
    state = {
        "first_transforms": np.repeat(eye[None], 2, axis=0),
        "first_biases": first_biases,
        "second_transforms": transforms,
        "second_biases": offsets,
        "logits": np.zeros(paths),
    }
    diagnostic = {
        "pairs": [list(pair) for pair in pairs],
        "paired_center_distances": distances.tolist(),
        "center_match_error": float(np.max(np.abs(mapped - desired))),
    }
    return state, diagnostic

def initialize_priors(path_prior, z_init: np.ndarray, seed: int):
    k = path_prior.num_paths
    state, diagnostic = direct_kmeans_2xm(z_init, seed, k)
    with torch.no_grad():
        for name, key in (("first_transforms", "first_transforms"),
                          ("first_biases", "first_biases"),
                          ("second_transforms", "second_transforms"),
                          ("second_biases", "second_biases"),
                          ("path_logits", "logits")):
            target = getattr(path_prior, name)
            target.copy_(torch.as_tensor(state[key], dtype=target.dtype,
                                         device=target.device))
    return diagnostic

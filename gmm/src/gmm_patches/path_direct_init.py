"""Map unlabeled K-means centers onto a two-base affine Deep GMM path grid."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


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

    if paths <= 10:
        pairs = min(pairings(tuple(range(paths))), key=score)
    else:
        import networkx as nx
        pairwise = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
        target = float(np.median(pairwise[np.triu_indices(paths, k=1)]))
        graph = nx.Graph()
        graph.add_nodes_from(range(paths))
        for i in range(paths):
            for j in range(i + 1, paths):
                distance = max(float(pairwise[i, j]), 1e-12)
                graph.add_edge(i, j, weight=(np.log(distance / target) ** 2))
        matching = nx.algorithms.matching.min_weight_matching(graph)
        if len(matching) != paths // 2:
            raise RuntimeError("Could not pair all K-means centers")
        pairs = tuple(sorted(tuple(sorted(pair)) for pair in matching))
    distances = np.array([np.linalg.norm(centers[j] - centers[i]) for i, j in pairs])
    if np.any(distances < 1e-10):
        raise ValueError("K-means produced coincident centers")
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


def direct_kmeans_2x5(latent: np.ndarray, seed: int) -> tuple[dict[str, np.ndarray], dict]:
    return direct_kmeans_2xm(latent, seed, 10)

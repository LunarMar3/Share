from __future__ import annotations

import torch
import torch.nn.functional as F

from .defaults import KMEANS_ITERATIONS
from .sketch import stable_seed


def pairwise_sq(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    sums = a.square().sum(dim=-1, keepdim=True) + b.square().sum(dim=-1).unsqueeze(0)  # [N, M]
    product = a @ b.T  # [N, M]
    product.mul_(2.0)
    sums.sub_(product)
    del product
    return sums.clamp_min_(0.0)


def native_kmeans(
    features: torch.Tensor,
    k: int,
    iterations: int = KMEANS_ITERATIONS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = int(features.shape[0])
    k = max(1, min(int(k), n))

    if k == n:
        index = torch.arange(n, device=features.device)
        return index, index, torch.zeros(n, device=features.device, dtype=features.dtype)

    seed = stable_seed(f"ffn-kmeans-init:{n}:{features.shape[1]}:{k}")
    j = torch.arange(features.shape[1], device=features.device, dtype=torch.float32)
    direction = torch.sin(j * 0.173 + float(seed % 997))  # [d_s]
    order = torch.argsort(features @ direction, stable=True)  # [V]
    positions = (torch.arange(k, device=features.device, dtype=torch.float32) + 0.5) * n / k
    positions = positions.floor().long().clamp_max(n - 1)  # [K]
    centers = features[order[positions]].clone()  # [K, d_s]

    for _ in range(int(iterations)):
        distance = pairwise_sq(features, centers)  # [V, K]
        labels = distance.argmin(dim=1)  # [V]
        del distance
        weights = torch.zeros((n, k), device=features.device, dtype=features.dtype)
        weights.scatter_(1, labels[:, None], 1)
        counts = weights.sum(dim=0)  # [K]
        sums = weights.T @ features  # [K, d_s]
        del weights, labels
        updated = sums / counts.clamp_min(1.0).unsqueeze(1)
        centers = torch.where((counts > 0).unsqueeze(1), updated, centers)
        centers = F.normalize(centers, dim=-1, eps=1e-6)
        del counts, sums, updated

    center_to_token = pairwise_sq(centers, features)  # [K, V]
    carriers = center_to_token.argmin(dim=1)  # [K]
    del center_to_token
    carriers = torch.unique(carriers, sorted=True)

    if int(carriers.numel()) < k:
        current = pairwise_sq(features, features[carriers]).min(dim=1).values  # [V]
        current[carriers] = -1.0
        fill = current.topk(k - int(carriers.numel()), largest=True).indices
        carriers = torch.cat([carriers, fill]).sort().values
        del current, fill

    distance = pairwise_sq(features, features[carriers])  # [V, K]
    assignment = distance.argmin(dim=1)  # [V]
    carrier_rank = torch.arange(k, device=features.device)
    assignment[carriers] = carrier_rank

    score = distance.gather(1, assignment[:, None]).squeeze(1)  # [V]
    score[carriers] = 0.0
    return carriers, assignment, score

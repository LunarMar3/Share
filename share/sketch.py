from __future__ import annotations

import hashlib
import math

import torch
import torch.nn.functional as F

from .defaults import SKETCH_WIDTH

_SIGN_CACHE: dict[tuple[str, str, str, int, int], torch.Tensor] = {}


def stable_seed(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return int(digest, 16) % (2**31 - 1)


def make_sketch(
    values: torch.Tensor,
    operator: str,
    ratio: float,
    width: int = SKETCH_WIDTH,
) -> torch.Tensor:

    values = values.float()  # [V, D]
    n_dim = int(values.shape[-1])
    width = min(int(width), n_dim)

    block = int(math.ceil(n_dim / width))
    padded_dim = width * block
    if padded_dim != n_dim:
        values = F.pad(values, (0, padded_dim - n_dim))  # [V, width * block]

    ratio_key = f"{float(ratio):.6f}"
    cache_key = (str(values.device), str(operator), ratio_key, n_dim, width)
    signs = _SIGN_CACHE.get(cache_key)
    if signs is None:
        seed = float(stable_seed(f"share-projection:{operator}:{ratio_key}:{n_dim}") % 10007)
        channel = torch.arange(padded_dim, device=values.device, dtype=torch.float32)
        signs = torch.where(torch.sin(channel * 12.9898 + seed) >= 0, 1.0, -1.0)  # [padded_dim]
        _SIGN_CACHE[cache_key] = signs

    projected = (values * signs).reshape(values.shape[0], width, block).sum(dim=-1)  # [V, width]
    projected = projected / math.sqrt(block)
    projected = projected - projected.mean(dim=-1, keepdim=True)
    return F.normalize(projected, dim=-1, eps=1e-6)  # [V, width]

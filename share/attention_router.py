from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .defaults import ATTENTION_WINDOW, POSITION_WEIGHT, SKETCH_WIDTH
from .sketch import make_sketch


@dataclass(frozen=True)
class QueryLayout:
    carriers_rel: torch.Tensor
    carriers_abs: torch.Tensor
    text_idx: torch.Tensor
    query_idx: torch.Tensor
    carrier_query_rows: torch.Tensor
    text_query_rows: torch.Tensor


def layout_from_carriers(
    vid_pos: torch.Tensor,
    seq_len: int,
    carriers_rel: torch.Tensor,
) -> QueryLayout:

    carriers_rel = carriers_rel.unique(sorted=True)  # [K_A]
    carriers_abs = vid_pos[carriers_rel]  # [K_A]

    visual_mask = torch.zeros(seq_len, dtype=torch.bool, device=vid_pos.device)
    visual_mask[vid_pos] = True
    text_idx = torch.arange(seq_len, device=vid_pos.device)[~visual_mask]  # [N - V]

    query_idx = torch.cat((text_idx, carriers_abs)).sort().values  # [N_q]
    inverse = torch.full((seq_len,), -1, dtype=torch.long, device=vid_pos.device)
    inverse[query_idx] = torch.arange(query_idx.numel(), device=vid_pos.device)

    return QueryLayout(
        carriers_rel=carriers_rel,
        carriers_abs=carriers_abs,
        text_idx=text_idx,
        query_idx=query_idx,
        carrier_query_rows=inverse[carriers_abs],
        text_query_rows=inverse[text_idx],
    )


def _select_group_medoids(
    features: torch.Tensor,
    group_id: torch.Tensor,
    n_groups: int,
) -> torch.Tensor:
    
    n = int(features.shape[0])

    sums = torch.zeros(
        (n_groups, features.shape[-1]), dtype=features.dtype, device=features.device
    )
    sums.index_add_(0, group_id, features)
    counts = torch.bincount(group_id, minlength=n_groups).to(features.dtype)
    centers = F.normalize(sums / counts[:, None].clamp_min(1.0), dim=-1, eps=1e-6)  # [n_groups, d_s]

    distance = 1.0 - torch.sum(features * centers[group_id], dim=-1)  # [V]

    group_min = torch.full(
        (n_groups,), torch.inf, dtype=distance.dtype, device=distance.device
    )
    group_min.scatter_reduce_(0, group_id, distance, reduce="amin", include_self=True)
    token_index = torch.arange(n, device=features.device)
    candidate = torch.where(
        distance <= group_min[group_id] + 1e-7,
        token_index,
        torch.full_like(token_index, n),
    )
    selected = torch.full((n_groups,), n, dtype=torch.long, device=features.device)
    selected.scatter_reduce_(0, group_id, candidate, reduce="amin", include_self=True)

    if n_groups > 0 and int(selected[0].item()) != 0:
        selected[0] = 0
    return selected  # [n_groups]


def select_attention_carriers(
    features: torch.Tensor,
    vid_pos: torch.Tensor,
    seq_len: int,
    ratio: float,
    *,
    geometry: dict[str, Any] | None = None,
    frame_ids: torch.Tensor | None = None,
) -> QueryLayout:
    n = int(features.shape[0])
    device = features.device

    if frame_ids is not None:
    
        if n != int(vid_pos.numel()) or n != int(frame_ids.numel()):
            raise ValueError("ragged visual metadata mismatch")
        order = torch.argsort(frame_ids, stable=True)
        sorted_frames = frame_ids[order]
        _, counts = torch.unique_consecutive(sorted_frames, return_counts=True)

        carriers_per_frame = torch.clamp(
            torch.round(counts.to(torch.float64) * float(ratio)).to(torch.long),
            min=1,
        )
        carriers_per_frame = torch.minimum(carriers_per_frame, counts)
        block_start = torch.cumsum(counts, dim=0) - counts
        group_offset = torch.cumsum(carriers_per_frame, dim=0) - carriers_per_frame
        n_groups = int(carriers_per_frame.sum().item())

        local_rank = torch.arange(n, device=device) - torch.repeat_interleave(block_start, counts)
        group_sorted = (
            torch.div(
                local_rank * torch.repeat_interleave(carriers_per_frame, counts),
                torch.repeat_interleave(counts, counts),
                rounding_mode="floor",
            )
            + torch.repeat_interleave(group_offset, counts)
        )
        group_id = torch.empty(n, dtype=torch.long, device=device)
        group_id[order] = group_sorted
    else:
        if geometry is None:
            raise ValueError("")
        frames = int(geometry["T"])
        spatial = int(geometry["H"]) * int(geometry["W"])
        if n != frames * spatial:
            raise ValueError(f"visual geometry mismatch: n={n} vs T*H*W={frames * spatial}")
        per_frame = max(1, min(spatial, int(round(spatial * float(ratio))))) 
        n_groups = frames * per_frame
        spatial_id = torch.arange(spatial, device=device)
        spatial_group = torch.div(spatial_id * per_frame, spatial, rounding_mode="floor")  
        group_id = (
            torch.arange(frames, device=device)[:, None] * per_frame
            + spatial_group[None, :]
        ).reshape(-1) 

    selected = _select_group_medoids(features, group_id, n_groups)
    return layout_from_carriers(vid_pos, seq_len, selected)


def position_aware_route(
    features: torch.Tensor,
    phase_visual: torch.Tensor,
    layout: QueryLayout,
    *,
    position_weight: float = POSITION_WEIGHT,
    route_window: int = ATTENTION_WINDOW,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    carriers = layout.carriers_rel  # [K_A]
    n = int(features.shape[0])
    k = int(carriers.numel())
    width = max(1, min(int(route_window), k))

    phase = F.normalize(phase_visual.float(), dim=-1, eps=1e-6)  # [V, P]

    receiver_position = torch.arange(n, device=features.device)  # [V]
    eligible_count = torch.searchsorted(carriers, receiver_position, right=True)  # [V]
    offsets = torch.arange(width, device=features.device)  # [M]
    candidate_rank = (eligible_count[:, None] - 1 - offsets[None, :]).clamp_min(0)  # [V, M]
    candidate_rel = carriers[candidate_rank]  # [V, M]
    content_distance = 1.0 - torch.sum(features[:, None, :] * features[candidate_rel], dim=-1)
    phase_distance = 1.0 - torch.sum(phase[:, None, :] * phase[candidate_rel], dim=-1)
    score = content_distance + float(position_weight) * phase_distance  # [V, M]

    valid = offsets[None, :] < eligible_count[:, None]
    score.masked_fill_(~valid, torch.inf)
    chosen_local = score.argmin(dim=1)  # [V]
    assignment = candidate_rank.gather(1, chosen_local[:, None]).squeeze(1)  # [V]

    carrier_rank = torch.arange(k, device=features.device)
    assignment[carriers] = carrier_rank

    chosen_score = score.gather(1, chosen_local[:, None]).squeeze(1)
    chosen_score[carriers] = 0.0
    span = receiver_position - carriers[assignment]
    return assignment, chosen_score, span


def build_attention_assignment(
    hidden_visual: torch.Tensor,
    phase_visual: torch.Tensor,
    vid_pos: torch.Tensor,
    seq_len: int,
    ratio: float,
    *,
    geometry: dict[str, Any] | None = None,
    frame_ids: torch.Tensor | None = None,
    sketch_width: int = SKETCH_WIDTH,
    position_weight: float = POSITION_WEIGHT,
    route_window: int = ATTENTION_WINDOW,
) -> tuple[QueryLayout, torch.Tensor]:

    features = make_sketch(hidden_visual, "attention", ratio, width=sketch_width)
    layout = select_attention_carriers(
        features,
        vid_pos,
        seq_len,
        ratio,
        geometry=geometry,
        frame_ids=frame_ids,
    )
    assignment, _, _ = position_aware_route(
        features,
        phase_visual,
        layout,
        position_weight=position_weight,
        route_window=route_window,
    )
    return layout, assignment

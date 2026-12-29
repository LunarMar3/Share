#!/usr/bin/env python3
# Adapted from EarlyTom for Qwen3-VL.
# Modified by the Compute Once, Update Many authors.
from __future__ import annotations

import types

import torch
import torch.nn.functional as F


def _score(attention: torch.Tensor) -> torch.Tensor:
    return attention.reshape(-1, attention.shape[-1]).mean(dim=0)


def _stream_groups(frames: torch.Tensor, tau: float, ema: float, max_window: int):
    normalized = F.normalize(frames, p=2, dim=-1)
    count = frames.shape[0]
    if count <= 1:
        return [(0, count - 1)]
    groups = []
    start = 0
    reference = normalized[0]
    similarity = frames.new_tensor(1.0)
    for index in range(1, count):
        current = F.cosine_similarity(reference, normalized[index], dim=-1).mean()
        similarity = ema * current + (1.0 - ema) * similarity
        if similarity < tau or (index - start + 1) >= max_window:
            groups.append((start, index - 1))
            start = index
            reference = normalized[index]
            similarity = frames.new_tensor(1.0)
    groups.append((start, count - 1))
    return groups


def _fine_plan(frames: torch.Tensor, indices, threshold: torch.Tensor):
    if len(indices) < 2:
        return [[(index, 1.0)] for index in indices]
    part = F.normalize(frames[indices], dim=-1)
    similarities = F.cosine_similarity(part[:-1], part[1:], dim=-1).mean(dim=-1)
    plan = []
    offset = 0
    while offset < len(indices) - 1:
        current = similarities[offset]
        if offset + 1 < len(indices) - 1:
            following = similarities[offset + 1]
            merge = bool(current > threshold and current > following)
        else:
            following = current.new_tensor(0.0)
            merge = bool(current > threshold)
        if merge:
            weight = float((current / (current + following)).item()) if float(following) != 0 else 1.0
            plan.append([(indices[offset], weight), (indices[offset + 1], 1.0 - weight)])
            offset += 2
        else:
            plan.append([(indices[offset], 1.0)])
            offset += 1
    return plan


def _compression_plan(frames: torch.Tensor, tau: float, ema: float, max_window: int):
    groups = _stream_groups(frames, tau, ema, max_window)
    normalized = F.normalize(frames, dim=-1)
    plan = []
    for start, end in groups:
        length = end - start + 1
        if length <= 2:
            plan.extend([[(index, 1.0)] for index in range(start, end + 1)])
            continue
        plan.append([(start, 1.0)])
        threshold = F.cosine_similarity(normalized[start], normalized[end], dim=-1).mean()
        plan.extend(_fine_plan(frames, list(range(start + 1, end)), threshold))
        plan.append([(end, 1.0)])
    return plan


def _apply_plan(tensor: torch.Tensor, plan):
    outputs = []
    for contributors in plan:
        value = sum(tensor[index] * weight for index, weight in contributors)
        outputs.append(value)
    return torch.stack(outputs, dim=0)


def _block_with_attention(block, hidden, position_embeddings, spatial_tokens: int):
    outputs, scores = [], []
    for start in range(0, hidden.shape[0], spatial_tokens):
        stop = start + spatial_tokens
        chunk = hidden[start:stop]
        cos = position_embeddings[0][start:stop]
        sin = position_embeddings[1][start:stop]
        cu = torch.tensor([0, spatial_tokens], dtype=torch.int32, device=hidden.device)
        attention_output, attention = block.attn(
            block.norm1(chunk),
            cu_seqlens=cu,
            position_embeddings=(cos, sin),
            return_attn_weights=True,
        )
        outputs.append(attention_output)
        scores.append(_score(attention))
    hidden = hidden + torch.cat(outputs, dim=0)
    hidden = hidden + block.mlp(block.norm2(hidden))
    return hidden, torch.stack(scores, dim=0)


def _local_window_indices(scores: torch.Tensor, target: int):
    count = scores.numel()
    target = max(1, min(target, count))
    base, remainder = divmod(count, target)
    result = []
    cursor = 0
    for window in range(target):
        width = base + (1 if window < remainder else 0)
        local = int(torch.argmax(scores[cursor:cursor + width]).item())
        result.append(cursor + local)
        cursor += width
    return torch.tensor(result, device=scores.device, dtype=torch.long)


def _global_indices(scores: torch.Tensor, target: int):
    target = max(1, min(target, scores.numel()))
    return torch.sort(torch.topk(scores, target).indices)[0]


def _earlytom_forward(self, hidden_states, grid_thw, illava_config=None, **kwargs):
    if illava_config is None or not illava_config.get("enable_earlytom", False):
        return self._earlytom_original_forward(hidden_states, grid_thw, illava_config=illava_config, **kwargs)
    if grid_thw.shape[0] != 1:
        raise NotImplementedError("")

    temporal, height, width = map(int, grid_thw[0].tolist())
    spatial_tokens = height * width
    merge_unit = self.spatial_merge_size ** 2
    if spatial_tokens % merge_unit:
        raise RuntimeError(("spatial tokens not aligned to Qwen3 merger", spatial_tokens, merge_unit))
    merged_spatial = spatial_tokens // merge_unit
    original_temporal = temporal
    original_video_tokens = temporal * merged_spatial

    layers = list(map(int, illava_config.get("earlytom_vision_layers", [8, 21, 23])))
    tau = float(illava_config.get("earlytom_tau", 0.5))
    ema = float(illava_config.get("earlytom_ema", 0.9))
    max_window = int(illava_config.get("earlytom_max_window", 6))
    retain_ratio = float(illava_config.get("earlytom_retain_ratio", 0.2))
    if not 0 < retain_ratio <= 1:
        raise ValueError(("invalid EarlyTom retention", retain_ratio))
    if not layers or layers[-1] >= len(self.blocks):
        raise ValueError(("invalid EarlyTom vision layers", layers, len(self.blocks)))

    hidden_states = self.patch_embed(hidden_states)
    hidden_states = hidden_states + self.fast_pos_embed_interpolate(grid_thw)
    rotary = self.rot_pos_emb(grid_thw).reshape(hidden_states.shape[0], -1)
    embedding = torch.cat((rotary, rotary), dim=-1)
    position_embeddings = (embedding.cos(), embedding.sin())
    cu_seqlens = torch.arange(
        temporal + 1, dtype=torch.int32, device=hidden_states.device
    ) * spatial_tokens

    frame_origins = torch.arange(temporal, device=hidden_states.device, dtype=torch.long)
    deepstack = []
    final_scores = None
    selected_groups = [(0, temporal - 1)]
    frame_trace = []

    for layer_index, block in enumerate(self.blocks):
        before = temporal
        if layer_index in layers:
            hidden_states, scores = _block_with_attention(
                block, hidden_states, position_embeddings, spatial_tokens
            )
            frame_hidden = hidden_states.reshape(temporal, spatial_tokens, -1)
            plan = _compression_plan(frame_hidden, tau, ema, max_window)
            hidden_states = _apply_plan(frame_hidden, plan).flatten(0, 1)
            scores = _apply_plan(scores, plan)
            cos = position_embeddings[0].reshape(temporal, spatial_tokens, -1)
            sin = position_embeddings[1].reshape(temporal, spatial_tokens, -1)
            position_embeddings = (
                _apply_plan(cos, plan).flatten(0, 1),
                _apply_plan(sin, plan).flatten(0, 1),
            )
            frame_origins = torch.tensor(
                [min(int(frame_origins[index]) for index, _ in contributors) for contributors in plan],
                device=hidden_states.device,
                dtype=torch.long,
            )
            for index, value in enumerate(deepstack):
                shaped = value.reshape(temporal, merged_spatial, -1)
                deepstack[index] = _apply_plan(shaped, plan).flatten(0, 1)
            temporal = len(plan)
            cu_seqlens = torch.arange(
                temporal + 1, dtype=torch.int32, device=hidden_states.device
            ) * spatial_tokens
            final_scores = scores
            if layer_index == layers[-1]:
                selected_groups = _stream_groups(
                    hidden_states.reshape(temporal, spatial_tokens, -1), tau, ema, max_window
                )
        else:
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
            )
        frame_trace.append({"layer": layer_index, "frames_before": before, "frames_after": temporal})
        if layer_index in self.deepstack_visual_indexes:
            deepstack.append(
                self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_index)](
                    hidden_states
                )
            )

    if final_scores is None:
        raise RuntimeError("")
    final_features = self.merger(hidden_states).reshape(temporal, merged_spatial, -1)
    score_merged = final_scores.reshape(temporal, merged_spatial, merge_unit).mean(dim=-1)
    adjusted_ratio = min(retain_ratio / (temporal / original_temporal), 1.0)
    target_per_frame = max(1, round(merged_spatial * adjusted_ratio))
    target_total_override = illava_config.get("earlytom_target_visual_tokens")
    if target_total_override is None:
        targets_by_frame = [target_per_frame] * temporal
    else:
        target_total = max(temporal, min(int(target_total_override), temporal * merged_spatial))
        base, extra = divmod(target_total, temporal)
        targets_by_frame = [base + (1 if frame < extra else 0) for frame in range(temporal)]

    static_frames = set()
    for start, end in selected_groups:
        if end - start + 1 > 2:
            static_frames.update(range(start + 1, end))
    selected_flat = []
    keep_relative = []
    frame_ids = []
    selected_counts = []
    for frame in range(temporal):
        frame_target = targets_by_frame[frame]
        if frame in static_frames:
            spatial = _local_window_indices(score_merged[frame], frame_target)
        else:
            spatial = _global_indices(score_merged[frame], frame_target)
        selected_counts.append(int(spatial.numel()))
        selected_flat.extend((frame * merged_spatial + spatial).tolist())
        origin = int(frame_origins[frame])
        keep_relative.extend((origin * merged_spatial + spatial).tolist())
        frame_ids.extend([origin] * spatial.numel())

    selected_flat = torch.tensor(selected_flat, device=hidden_states.device, dtype=torch.long)
    keep_relative = torch.tensor(keep_relative, device=hidden_states.device, dtype=torch.long)
    order = torch.argsort(keep_relative)
    keep_relative = keep_relative[order]
    selected_flat = selected_flat[order]
    frame_ids = torch.tensor(frame_ids, device=hidden_states.device, dtype=torch.long)[order]
    if keep_relative.unique().numel() != keep_relative.numel():
        raise RuntimeError("")

    final_features = final_features.flatten(0, 1)[selected_flat]
    deepstack = [value[selected_flat] for value in deepstack]
    illava_config["_earlytom_keep_video_indices"] = keep_relative
    illava_config["_earlytom_original_video_tokens"] = original_video_tokens
    illava_config["_runtime_visual_frame_ids"] = frame_ids
    illava_config["_earlytom_audit"] = {
        "initial_temporal_tokens": original_temporal,
        "final_temporal_tokens": temporal,
        "spatial_tokens_after_merger": merged_spatial,
        "target_retention": retain_ratio,
        "adjusted_spatial_retention": adjusted_ratio,
        "target_spatial_tokens_per_retained_frame": target_per_frame,
        "target_visual_tokens_override": target_total_override,
        "final_visual_tokens": int(final_features.shape[0]),
        "actual_visual_retention": float(final_features.shape[0] / original_video_tokens),
        "vision_frame_trace": frame_trace,
        "final_segments": selected_groups,
        "selected_tokens_by_retained_frame": selected_counts,
    }
    raw_counts = torch.tensor(selected_counts, device=hidden_states.device, dtype=torch.int32) * merge_unit
    cu_final = F.pad(raw_counts.cumsum(0), (1, 0), value=0)
    return final_features, deepstack, cu_final


def install_earlytom_q3(model):
    visual = model.model.visual
    if not hasattr(visual, "_earlytom_original_forward"):
        visual._earlytom_original_forward = visual.forward
        visual.forward = types.MethodType(_earlytom_forward, visual)
    return model

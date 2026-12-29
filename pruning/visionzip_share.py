#!/usr/bin/env python3
# Adapted from EarlyTom's VisionZip implementation for computation sharing.
# Modified by the Compute Once, Update Many authors.
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from eval.backend import VideoLLMBackend
from eval.datasets import DEFAULT_FRAMES, DEFAULT_LONGER_EDGE, FramePrefetch, load_dataset_items
from share import (
    DEFAULT_SHARING_LEVEL,
    ShareConfig,
    compute_prefill_flops,
    dense_layer_macs,
    get_schedule,
)

from .matched_flops import balanced_frame_targets, solve_visual_total

DEFAULT_KEEP_RATIO: float = 0.10

def _qwen_capture_tower(visual, pixels: torch.Tensor, grid_thw: torch.Tensor, apply_rope_fn):
    hidden = visual.patch_embed(pixels)
    if hasattr(visual, "pos_embed"):
        hidden = hidden + visual.fast_pos_embed_interpolate(grid_thw)
    rotary = visual.rot_pos_emb(grid_thw)
    emb = torch.cat((rotary, rotary), dim=-1)
    position_embeddings = (emb.cos(), emb.sin())
    cu_seqlens = torch.repeat_interleave(
        grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
    ).cumsum(dim=0, dtype=torch.int32)
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

    attn_mod = visual.blocks[-1].attn
    captured: dict[str, torch.Tensor] = {}
    old_forward = attn_mod.forward

    def capture_forward(hidden_states, cu_seqlens=None, rotary_pos_emb=None, position_embeddings=None, **kwargs):
        seq_length = hidden_states.shape[0]
        heads = attn_mod.num_heads
        q, k, v = (
            attn_mod.qkv(hidden_states)
            .reshape(seq_length, 3, heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        q, k = apply_rope_fn(q, k, cos, sin)
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        qs, ks, vs = (torch.split(t, lengths, dim=0) for t in (q, k, v))
        outs = []
        score_patch = torch.zeros(seq_length, dtype=torch.float32, device=q.device)
        offset = 0
        for qc, kc, vc in zip(qs, ks, vs):
            length = int(qc.shape[0])
            aw = torch.einsum("lhd,mhd->hlm", qc.float(), kc.float()) * attn_mod.scaling
            aw = torch.softmax(aw, dim=-1)
            score_patch[offset : offset + length] = aw.mean(dim=0).sum(dim=0)
            out = torch.einsum("hlm,mhd->lhd", aw.to(vc.dtype), vc)
            outs.append(out)
            offset += length
        captured["score_patch"] = score_patch
        captured["k"] = k
        return attn_mod.proj(torch.cat(outs, dim=0).reshape(seq_length, -1))

    try:
        attn_mod.forward = capture_forward
        for blk in visual.blocks:
            hidden = blk(hidden, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings)
    finally:
        attn_mod.forward = old_forward

    score_token = captured["score_patch"].view(-1, 4).mean(dim=-1)
    key_token = captured["k"].view(-1, 4, captured["k"].shape[1], captured["k"].shape[2]).mean(dim=(1, 2))
    return score_token, key_token


@torch.inference_mode()
def capture_visionzip_signals(backend: VideoLLMBackend, gpu_inputs: dict[str, Any]):
    if backend.model_family == "qwen3_vl":
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

        return _qwen_capture_tower(
            backend.model.model.visual,
            gpu_inputs["pixel_values_videos"],
            gpu_inputs["video_grid_thw"],
            apply_rotary_pos_emb_vision,
        )
    if backend.model_family == "qwen2_vl":
        from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_rotary_pos_emb_vision

        return _qwen_capture_tower(
            backend.model.model.visual,
            gpu_inputs["pixel_values_videos"],
            gpu_inputs["video_grid_thw"],
            apply_rotary_pos_emb_vision,
        )

    tower = backend.model.model.vision_tower
    pixels = gpu_inputs["pixel_values_videos"]
    if pixels.dim() == 5:
        pixels = pixels.reshape(-1, pixels.shape[2], pixels.shape[3], pixels.shape[4])
    attn = tower.vision_model.encoder.layers[-2].self_attn
    captured: dict[str, torch.Tensor] = {}
    old_forward = attn.forward

    def capture_forward(hidden_states, attention_mask=None, **kwargs):
        bsz, seq_len, embed_dim = hidden_states.shape
        heads = attn.num_heads
        q = attn.q_proj(hidden_states).view(bsz, seq_len, heads, -1).transpose(1, 2)
        k = attn.k_proj(hidden_states).view(bsz, seq_len, heads, -1).transpose(1, 2)
        v = attn.v_proj(hidden_states).view(bsz, seq_len, heads, -1).transpose(1, 2)
        aw = torch.softmax(torch.matmul(q.float(), k.float().transpose(-1, -2)) * attn.scale, dim=-1)
        out = torch.matmul(aw.to(v.dtype), v).transpose(1, 2).reshape(bsz, seq_len, embed_dim)
        captured["received"] = aw.mean(dim=1).sum(dim=1)
        captured["k"] = k
        return attn.out_proj(out), None

    try:
        attn.forward = capture_forward
        tower(pixels)
    finally:
        attn.forward = old_forward

    received = captured["received"].float()
    keys = captured["k"].float().mean(dim=1)
    frames, patches, dim = keys.shape
    side = int(math.isqrt(patches))
    pooled = (side + 1) // 2
    score = F.interpolate(
        received.view(frames, 1, side, side), size=(pooled, pooled), mode="bilinear"
    ).view(frames, -1)
    keys = F.interpolate(
        keys.view(frames, side, side, dim).permute(0, 3, 1, 2), size=(pooled, pooled), mode="bilinear"
    ).permute(0, 2, 3, 1).reshape(frames * pooled * pooled, dim)
    return score.reshape(-1), keys


def make_visionzip_plan(
    score_token: torch.Tensor,
    key_token: torch.Tensor,
    t: int,
    h: int,
    w: int,
    target_per_frame: int | Sequence[int],
) -> tuple[torch.Tensor, list[tuple[int, torch.Tensor]], torch.Tensor]:
    device = score_token.device
    count = h * w
    n = t * count
    if isinstance(target_per_frame, int):
        targets = [max(1, min(int(target_per_frame), count))] * t
    else:
        targets = [max(1, min(int(x), count)) for x in target_per_frame]
        if len(targets) != t:
            raise ValueError(f"Expected {t} per-unit targets, got {len(targets)}")

    keep = torch.zeros(n, dtype=torch.bool, device=device)
    merges: list[tuple[int, torch.Tensor]] = []

    for f, tgt in enumerate(targets):
        base = f * count
        if tgt >= count:
            keep[base : base + count] = True
            continue
        if tgt <= 1:
            top = int(score_token[base : base + count].argmax())
            keep[base + top] = True
            continue
        contextual = min(max(1, int(0.1 * tgt)), tgt - 1)
        dominant = tgt - contextual
        s = score_token[base : base + count]
        top_idx = torch.topk(s, dominant).indices
        sel = torch.zeros(count, dtype=torch.bool, device=device)
        sel[top_idx] = True
        nondom = (~sel).nonzero(as_tuple=True)[0]
        if int(nondom.numel()) <= contextual:
            sel[nondom] = True
            keep[base : base + count] = sel
            continue
        step = max(1, int(nondom.numel()) // contextual)
        tgt_local = nondom[torch.arange(0, int(nondom.numel()), step, device=device)[:contextual]]
        sel[tgt_local] = True

        keys = F.normalize(key_token[base : base + count].float(), dim=-1)
        tgt_keys = keys[tgt_local]
        member_mask = torch.ones(count, dtype=torch.bool, device=device)
        member_mask[top_idx] = False
        member_mask[tgt_local] = False
        member_idx = member_mask.nonzero(as_tuple=True)[0]
        if int(member_idx.numel()):
            assign = (keys[member_idx] @ tgt_keys.T).argmax(dim=1)
            for c in range(contextual):
                members = member_idx[assign == c]
                if int(members.numel()):
                    merges.append((base + int(tgt_local[c]), members + base))
        keep[base : base + count] = sel

    keep_rel = keep.nonzero(as_tuple=True)[0]
    frame_ids = torch.div(keep_rel, count, rounding_mode="floor")
    return keep_rel, merges, frame_ids


def make_variable_visionzip_plan(
    score_token: torch.Tensor,
    key_token: torch.Tensor,
    t: int,
    h: int,
    w: int,
    total_visual: int,
) -> tuple[torch.Tensor, list[tuple[int, torch.Tensor]], torch.Tensor]:
    targets = balanced_frame_targets(total_visual, t)
    keep_rel, merges, frame_ids = make_visionzip_plan(score_token, key_token, t, h, w, targets)
    if int(keep_rel.numel()) != int(total_visual):
        raise RuntimeError(
            f"variable VisionZip kept {int(keep_rel.numel())} tokens != target {int(total_visual)}"
        )
    return keep_rel, merges, frame_ids


def apply_visionzip_merges(
    prepared: dict[str, Any],
    merges: list[tuple[int, torch.Tensor]],
) -> dict[str, Any]:
    if not merges:
        return prepared
    hidden = prepared["hidden"].clone()
    vid_pos = prepared["vid_pos"]
    deepstack = [feat.clone() for feat in prepared["deepstack"]] if prepared["deepstack"] is not None else None
    for target_rel, member_rels in merges:
        group_rel = torch.cat([member_rels, member_rels.new_tensor([target_rel])])
        hidden[0, vid_pos[target_rel], :] = hidden[0, vid_pos[group_rel], :].mean(dim=0)
        if deepstack is not None:
            for feat in deepstack:
                feat[target_rel, :] = feat[group_rel, :].mean(dim=0)
    return dict(prepared, hidden=hidden, deepstack=deepstack)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["qwen3_vl_8b", "qwen2_vl_7b", "llava_ov_7b"])
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--dataset", required=True, choices=["mvbench", "videomme", "longvideobench"])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--annotation-file", type=Path, default=None)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--keep-ratio", type=float, default=DEFAULT_KEEP_RATIO)
    parser.add_argument("--sharing-level", type=float, default=DEFAULT_SHARING_LEVEL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    items = load_dataset_items(
        args.dataset, args.data_root, annotation_file=args.annotation_file, video_dir=args.video_dir
    )
    if args.limit is not None:
        items = items[: args.limit]

    schedule = get_schedule(args.model, sharing_level=args.sharing_level)
    config = ShareConfig()
    backend = VideoLLMBackend(args.model, args.model_path, max_frames=args.frames)
    d, m, dkv, n_layers = backend.dimensions()

    prefetch = FramePrefetch(n_frames=args.frames, longer=DEFAULT_LONGER_EDGE)
    records: list[dict[str, Any]] = []
    try:
        for idx, item in enumerate(items):
            prefetch.prime(items, idx)
            frames = prefetch.get(item)
            prepared = backend.prepare(frames, item)
            score_tok, key_tok = capture_visionzip_signals(backend, prepared["gpu_inputs"])

            t, h, w = prepared["t"], prepared["h"], prepared["w"]
            per_frame = h * w
            orig_n = int(prepared["hidden"].shape[1])
            orig_v = int(prepared["vid_pos"].numel())
            n_text = orig_n - orig_v
            dense_macs = float(n_layers) * dense_layer_macs(orig_n, d, m, dkv)

            base_target = max(1, min(per_frame, int(round(args.keep_ratio * per_frame))))
            keep_rel, merges, frame_ids = make_visionzip_plan(score_tok, key_tok, t, h, w, base_target)
            merged = apply_visionzip_merges(prepared, merges)
            vz_state = backend.subset_prepared(merged, keep_rel, frame_ids=frame_ids)

            base_logits, _ = backend.execute_prefill(vz_state, variant="dense")
            plus_logits, _ = backend.execute_prefill(
                vz_state, schedule, config=config, variant="both", frame_ids=vz_state["frame_ids"]
            )
            plus_flops = compute_prefill_flops(
                int(vz_state["hidden"].shape[1]),
                int(vz_state["vid_pos"].numel()),
                d, m, dkv,
                schedule.attention_ratios, schedule.ffn_ratios,
            )
            base_total = int(vz_state["vid_pos"].numel())
            matched_total, matched_macs = solve_visual_total(
                n_text, t, base_total, n_layers, plus_flops["share_macs"], d, m, dkv
            )
            m_keep, m_merges, m_fids = make_variable_visionzip_plan(
                score_tok, key_tok, t, h, w, matched_total
            )
            m_state = backend.subset_prepared(
                apply_visionzip_merges(prepared, m_merges), m_keep, frame_ids=m_fids
            )
            matched_logits, _ = backend.execute_prefill(m_state, variant="dense")

            records.append({
                "qid": item["qid"],
                "original_visual": orig_v,
                "parent_visual": base_total,
                "matched_visual": matched_total,
                "tokens_retained_ratio": float(base_total) / float(orig_v),
                "plus_share_flops_ratio": plus_flops["share_macs"] / dense_macs,
                "matched_pure_flops_ratio": matched_macs / dense_macs,
                "base": backend.score_mc(base_logits, item),
                "plus_share": backend.score_mc(plus_logits, item),
                "token_only": backend.score_mc(matched_logits, item),
            })

            if (idx + 1) % 25 == 0 or idx + 1 == len(items):
                b_acc = 100.0 * statistics.fmean(r["base"]["correct"] for r in records)
                p_acc = 100.0 * statistics.fmean(r["plus_share"]["correct"] for r in records)
                t_acc = 100.0 * statistics.fmean(r["token_only"]["correct"] for r in records)
                print(
                    f"[{idx + 1}/{len(items)}] Base={b_acc:.2f}% +Share={p_acc:.2f}% "
                    f"Token-only={t_acc:.2f}% (delta={p_acc - t_acc:+.2f} pp)"
                )
            del prepared, vz_state, m_state
            if (idx + 1) % 20 == 0:
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        prefetch.close()

    summary = {
        "method": "visionzip",
        "model": args.model,
        "dataset": args.dataset,
        "frames": args.frames,
        "keep_ratio": args.keep_ratio,
        "schedule": schedule.name,
        "sharing_level": schedule.sharing_level,
        "n_items": len(records),
        "tokens_retained_pct": 100.0 * statistics.fmean(r["tokens_retained_ratio"] for r in records),
        "base_acc_pct": 100.0 * statistics.fmean(r["base"]["correct"] for r in records),
        "plus_share_acc_pct": 100.0 * statistics.fmean(r["plus_share"]["correct"] for r in records),
        "token_only_acc_pct": 100.0 * statistics.fmean(r["token_only"]["correct"] for r in records),
        "plus_share_flops_pct": 100.0 * statistics.fmean(r["plus_share_flops_ratio"] for r in records),
        "token_only_flops_pct": 100.0 * statistics.fmean(r["matched_pure_flops_ratio"] for r in records),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output / "records.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

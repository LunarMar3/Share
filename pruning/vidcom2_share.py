#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

from eval.backend import VideoLLMBackend
from eval.datasets import DEFAULT_FRAMES, DEFAULT_LONGER_EDGE, FramePrefetch, load_dataset_items
from share import (
    DEFAULT_SHARING_LEVEL,
    ShareConfig,
    compute_prefill_flops,
    dense_layer_macs,
    get_schedule,
)

from .matched_flops import solve_vidcom2_scale

THIRD_PARTY_VIDCOM2 = Path(__file__).resolve().parent / "third_party" / "vidcom2"


def _import_vidcom2():
    if str(THIRD_PARTY_VIDCOM2) not in sys.path:
        sys.path.insert(0, str(THIRD_PARTY_VIDCOM2))
    from token_compressor.vidcom2 import (
        _map_linear_offset,
        compute_gaussian_scores,
        compute_scales,
        select_low_var_channels,
        select_outlier_indices,
    )
    return (
        select_low_var_channels,
        compute_gaussian_scores,
        compute_scales,
        select_outlier_indices,
        _map_linear_offset,
    )


def make_vidcom2_plan(prepared: dict[str, Any]) -> dict[str, Any]:
    select_low_var_channels, compute_gaussian_scores, _, _, _ = _import_vidcom2()
    vis_embeds = prepared["hidden"][0, prepared["vid_pos"], :]
    per_frame = prepared["h"] * prepared["w"]
    selected = select_low_var_channels(vis_embeds)
    video_score, frame_score = compute_gaussian_scores(selected, per_frame)
    return {
        "score": video_score + frame_score,
        "importance": -video_score.mean(dim=-1),
        "per_frame": per_frame,
        "frames": prepared["t"],
    }


def vidcom2_keep_for_scale(plan: dict[str, Any], scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, compute_scales, select_outlier_indices, _map_linear_offset = _import_vidcom2()
    scales = compute_scales(plan["importance"], float(scale))
    indices = select_outlier_indices(plan["score"], scales, plan["per_frame"])
    keep_rel = _map_linear_offset(indices, plan["per_frame"])
    frame_ids = torch.div(keep_rel, plan["per_frame"], rounding_mode="floor")
    return keep_rel, frame_ids


def _per_frame_counts(frame_ids: torch.Tensor) -> list[int]:
    _, counts = torch.unique_consecutive(frame_ids.sort().values, return_counts=True)
    return [int(c) for c in counts.tolist()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3_vl_8b", choices=["qwen3_vl_8b", "qwen3_vl_32b"])
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--dataset", required=True, choices=["mvbench", "videomme", "longvideobench"])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--annotation-file", type=Path, default=None)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--base-scale", type=float, default=0.25)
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

            orig_n = int(prepared["hidden"].shape[1])
            orig_v = int(prepared["vid_pos"].numel())
            n_text = orig_n - orig_v
            dense_macs = float(n_layers) * dense_layer_macs(orig_n, d, m, dkv)

            plan = make_vidcom2_plan(prepared)
            keep_rel, frame_ids = vidcom2_keep_for_scale(plan, args.base_scale)
            vc_state = backend.subset_prepared(prepared, keep_rel, frame_ids=frame_ids)

            # 1) Base VidCom2 & 2) VidCom2 + Share (identical ragged visual tokens)
            base_logits, _ = backend.execute_prefill(vc_state, variant="dense")
            plus_logits, _ = backend.execute_prefill(
                vc_state, schedule, config=config, variant="both", frame_ids=vc_state["frame_ids"]
            )
            plus_flops = compute_prefill_flops(
                int(vc_state["hidden"].shape[1]),
                int(vc_state["vid_pos"].numel()),
                d, m, dkv,
                schedule.attention_ratios, schedule.ffn_ratios,
                per_frame_counts=_per_frame_counts(vc_state["frame_ids"]),
            )

            # 3) Equal-FLOPs Token-only VidCom2 control
            matched_scale, _, matched_macs = solve_vidcom2_scale(
                n_text,
                n_layers,
                plus_flops["share_macs"],
                lambda s: int(vidcom2_keep_for_scale(plan, s)[0].numel()),
                d, m, dkv,
                hi=args.base_scale,
            )
            m_keep, m_fids = vidcom2_keep_for_scale(plan, matched_scale)
            m_state = backend.subset_prepared(prepared, m_keep, frame_ids=m_fids)
            matched_logits, _ = backend.execute_prefill(m_state, variant="dense")

            records.append({
                "qid": item["qid"],
                "tokens_retained_ratio": float(vc_state["vid_pos"].numel()) / float(orig_v),
                "matched_scale": float(matched_scale),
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
            del prepared, vc_state, m_state
            if (idx + 1) % 20 == 0:
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        prefetch.close()

    summary = {
        "method": "vidcom2",
        "model": args.model,
        "dataset": args.dataset,
        "frames": args.frames,
        "base_scale": args.base_scale,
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

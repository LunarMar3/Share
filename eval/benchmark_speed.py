#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import torch

from share import DEFAULT_SHARING_LEVEL, ShareConfig, get_schedule

from .backend import VideoLLMBackend
from .datasets import DEFAULT_LONGER_EDGE, FramePrefetch, load_dataset_items


def _parse_frames(spec: str) -> list[int]:
    frames = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not frames or any(f <= 0 for f in frames):
        raise ValueError(f"Invalid --frames specification: {spec!r}")
    return frames


def _summarize(values: list[float]) -> dict[str, float]:
    s = sorted(values)
    n = len(s)
    return {
        "n": n,
        "median": float(statistics.median(s)),
        "p25": float(s[max(0, min(n - 1, int(0.25 * (n - 1))))]),
        "p75": float(s[max(0, min(n - 1, int(0.75 * (n - 1))))]),
        "mean": float(statistics.fmean(s)),
    }


def _timed_call(fn: Callable[[], torch.Tensor]) -> tuple[float, float, int]:
    torch.cuda.synchronize()
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    start_evt.record()
    logits = fn()
    token_id = int(torch.argmax(logits).item())
    end_evt.record()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    cuda_ms = float(start_evt.elapsed_time(end_evt))
    return wall_ms, cuda_ms, token_id


def _vision_module(backend: VideoLLMBackend):
    outer = backend.model.model
    if hasattr(outer, "visual"):
        return outer.visual
    if hasattr(outer, "vision_tower"):
        return outer.vision_tower
    return None


def _prepare_pruned_state(
    mode: str,
    backend: VideoLLMBackend,
    prepared: dict[str, Any],
    *,
    keep_ratio: float,
    base_scale: float,
) -> dict[str, Any]:
    if mode == "standalone":
        return prepared
    if mode == "visionzip":
        from pruning.visionzip_share import (
            apply_visionzip_merges,
            capture_visionzip_signals,
            make_visionzip_plan,
        )
        score_tok, key_tok = capture_visionzip_signals(backend, prepared["gpu_inputs"])
        t, h, w = prepared["t"], prepared["h"], prepared["w"]
        per_frame = h * w
        target = max(1, min(per_frame, int(round(keep_ratio * per_frame))))
        keep_rel, merges, frame_ids = make_visionzip_plan(score_tok, key_tok, t, h, w, target)
        merged = apply_visionzip_merges(prepared, merges)
        return backend.subset_prepared(merged, keep_rel, frame_ids=frame_ids)

    if mode == "vidcom2":
        from pruning.vidcom2_share import make_vidcom2_plan, vidcom2_keep_for_scale

        plan = make_vidcom2_plan(prepared)
        keep_rel, frame_ids = vidcom2_keep_for_scale(plan, base_scale)
        return backend.subset_prepared(prepared, keep_rel, frame_ids=frame_ids)

    raise ValueError(f"Unsupported mode: {mode!r}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        required=True,
        choices=["qwen3_vl_8b", "qwen2_vl_7b", "llava_ov_7b"],
    )
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["mvbench", "videomme", "longvideobench"],
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--annotation-file", type=Path, default=None)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=["standalone", "visionzip", "vidcom2"],
        default="standalone",
    )
    parser.add_argument("--frames", type=str, default="32")
    parser.add_argument("--longer-edge", type=int, default=DEFAULT_LONGER_EDGE)
    parser.add_argument("--sharing-level", type=float, default=DEFAULT_SHARING_LEVEL)
    parser.add_argument("--keep-ratio", type=float, default=0.10)
    parser.add_argument("--base-scale", type=float, default=0.25)
    parser.add_argument("--engine", choices=["triton", "sdpa"])
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--vision-offload",
        action="store_true",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frame_counts = _parse_frames(args.frames)
    items = load_dataset_items(
        args.dataset,
        args.data_root,
        annotation_file=args.annotation_file,
        video_dir=args.video_dir,
    )[: args.limit]

    schedule = get_schedule(args.model, sharing_level=args.sharing_level)
    config = ShareConfig(engine=args.engine)
    backend = VideoLLMBackend(
        args.model,
        args.model_path,
        max_frames=max(frame_counts),
        attn_implementation="sdpa",
    )
    vision_mod = _vision_module(backend)

    args.output.mkdir(parents=True, exist_ok=True)
    all_summaries: dict[str, Any] = {}

    for f_count in frame_counts:
        frame_dir = args.output / f"frames_{f_count}"
        frame_dir.mkdir(parents=True, exist_ok=True)
        prefetch = FramePrefetch(n_frames=f_count, longer=args.longer_edge)
        rows: list[dict[str, Any]] = []
        primed_shapes: set[int] = set()

        try:
            for idx, item in enumerate(items):
                prefetch.prime(items, idx)
                frames = prefetch.get(item)

                if args.vision_offload and vision_mod is not None:
                    vision_mod.to(backend.device)
                prepared = backend.prepare(frames, item)
                state = _prepare_pruned_state(
                    args.mode,
                    backend,
                    prepared,
                    keep_ratio=args.keep_ratio,
                    base_scale=args.base_scale,
                )
                if state is not prepared:
                    del prepared
                if args.vision_offload and vision_mod is not None:
                    vision_mod.to("cpu")
                    torch.cuda.empty_cache()

                seq_len = int(state["hidden"].shape[1])
                n_vis = int(state["vid_pos"].numel())
                fids = state.get("frame_ids")

                def run_base() -> torch.Tensor:
                    logits, _ = backend.execute_prefill(
                        state, variant="dense", full_lm_head=True
                    )
                    return logits

                def run_share() -> torch.Tensor:
                    logits, _ = backend.execute_prefill(
                        state,
                        schedule,
                        config=config,
                        variant="both",
                        frame_ids=fids,
                        full_lm_head=True,
                    )
                    return logits

                if seq_len not in primed_shapes:
                    for _ in range(max(1, args.warmup)):
                        _ = run_base()
                        _ = run_share()
                    torch.cuda.synchronize()
                    primed_shapes.add(seq_len)

                order = ("base", "share") if (idx % 2 == 0) else ("share", "base")
                wall_by_arm: dict[str, list[float]] = {"base": [], "share": []}
                cuda_by_arm: dict[str, list[float]] = {"base": [], "share": []}
                for _ in range(max(1, args.repeats)):
                    for arm in order:
                        w_ms, c_ms, _ = _timed_call(run_base if arm == "base" else run_share)
                        wall_by_arm[arm].append(w_ms)
                        cuda_by_arm[arm].append(c_ms)

                row = {
                    "qid": item["qid"],
                    "frames": f_count,
                    "n_visual": n_vis,
                    "n_tokens": seq_len,
                    "order": list(order),
                    "base_wall_ms": float(statistics.median(wall_by_arm["base"])),
                    "share_wall_ms": float(statistics.median(wall_by_arm["share"])),
                    "base_cuda_ms": float(statistics.median(cuda_by_arm["base"])),
                    "share_cuda_ms": float(statistics.median(cuda_by_arm["share"])),
                }
                rows.append(row)
                del state
                if (idx + 1) % 20 == 0 or idx + 1 == len(items):
                    b_med = statistics.median(r["base_wall_ms"] for r in rows)
                    s_med = statistics.median(r["share_wall_ms"] for r in rows)
                    print(
                        f"[f={f_count} {idx + 1}/{len(items)}] "
                        f"base={b_med:.2f}ms share={s_med:.2f}ms speedup={b_med / s_med:.3f}x"
                    )
                    gc.collect()
                    torch.cuda.empty_cache()
        finally:
            prefetch.close()

        base_stats = _summarize([r["base_wall_ms"] for r in rows])
        share_stats = _summarize([r["share_wall_ms"] for r in rows])
        frame_summary = {
            "model": args.model,
            "mode": args.mode,
            "dataset": args.dataset,
            "frames": f_count,
            "schedule": schedule.name,
            "sharing_level": schedule.sharing_level,
            "attn_implementation": "sdpa",
            "lm_head_scope": "all_input_positions",
            "engine": args.engine,
            "gpu": torch.cuda.get_device_name(backend.device),
            "n_items": len(rows),
            "visual_tokens_median": float(statistics.median(r["n_visual"] for r in rows)),
            "sequence_tokens_median": float(statistics.median(r["n_tokens"] for r in rows)),
            "base_wall_ms": base_stats,
            "share_wall_ms": share_stats,
            "speedup_ratio_of_medians": base_stats["median"] / share_stats["median"],
        }
        (frame_dir / "samples.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        (frame_dir / "summary.json").write_text(
            json.dumps(frame_summary, indent=2) + "\n", encoding="utf-8"
        )
        all_summaries[f"frames_{f_count}"] = frame_summary

    (args.output / "summary.json").write_text(
        json.dumps(all_summaries, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(all_summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

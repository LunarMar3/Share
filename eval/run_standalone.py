#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import statistics
from pathlib import Path
from typing import Any

import torch

from share import (
    DEFAULT_SHARING_LEVEL,
    ShareConfig,
    compute_prefill_flops,
    get_schedule,
)

from .backend import VideoLLMBackend
from .datasets import DEFAULT_FRAMES, DEFAULT_LONGER_EDGE, FramePrefetch, load_dataset_items


def _atomic_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _safe_name(text: str) -> str:
    return text.replace("/", "__").replace(":", "__")


def main() -> int:
    parser = argparse.ArgumentParser(description="1")
    parser.add_argument(
        "--model",
        required=True,
        choices=["qwen3_vl_8b", "qwen3_vl_32b", "qwen2_vl_7b", "llava_ov_7b"],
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
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--longer-edge", type=int, default=DEFAULT_LONGER_EDGE)
    parser.add_argument("--sharing-level", type=float, default=DEFAULT_SHARING_LEVEL)
    parser.add_argument("--engine", choices=["triton", "sdpa"], default="triton")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    items = load_dataset_items(
        args.dataset,
        args.data_root,
        annotation_file=args.annotation_file,
        video_dir=args.video_dir,
    )
    if args.limit is not None:
        items = items[: args.limit]

    schedule = get_schedule(args.model, sharing_level=args.sharing_level)
    config = ShareConfig(engine=args.engine)
    backend = VideoLLMBackend(args.model, args.model_path, max_frames=args.frames)
    d, m, dkv, _ = backend.dimensions()

    items_dir = args.output / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    prefetch = FramePrefetch(n_frames=args.frames, longer=args.longer_edge)

    results: list[dict[str, Any]] = []
    try:
        for idx, item in enumerate(items):
            out_file = items_dir / f"{_safe_name(item['qid'])}.json"
            if out_file.is_file():
                results.append(json.loads(out_file.read_text(encoding="utf-8")))
                continue
            prefetch.prime(items, idx)
            frames = prefetch.get(item)
            prepared = backend.prepare(frames, item)

            dense_logits, _ = backend.execute_prefill(prepared, variant="dense")
            share_logits, _ = backend.execute_prefill(
                prepared, schedule, config=config, variant="both"
            )

            n_tokens = int(prepared["hidden"].shape[1])
            n_visual = int(prepared["vid_pos"].numel())
            per_frame = [prepared["h"] * prepared["w"]] * prepared["t"]
            flops = compute_prefill_flops(
                n_tokens,
                n_visual,
                d,
                m,
                dkv,
                schedule.attention_ratios,
                schedule.ffn_ratios,
                per_frame_counts=per_frame,
            )

            row = {
                "qid": item["qid"],
                "n_tokens": n_tokens,
                "n_visual": n_visual,
                "dense": backend.score_mc(dense_logits, item),
                "share": backend.score_mc(share_logits, item),
                "flops": flops,
            }
            _atomic_write(out_file, row)
            results.append(row)

            if (idx + 1) % 25 == 0 or idx + 1 == len(items):
                dense_acc = 100.0 * statistics.fmean(r["dense"]["correct"] for r in results)
                share_acc = 100.0 * statistics.fmean(r["share"]["correct"] for r in results)
                retained = 100.0 * statistics.fmean(r["flops"]["retained_flops_ratio"] for r in results)
                print(
                    f"[{idx + 1}/{len(items)}] dense={dense_acc:.2f}% "
                    f"share={share_acc:.2f}% retained_flops={retained:.2f}%"
                )

            del prepared, dense_logits, share_logits
            if (idx + 1) % 20 == 0:
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        prefetch.close()

    summary = {
        "model": args.model,
        "dataset": args.dataset,
        "frames": args.frames,
        "schedule": schedule.name,
        "sharing_level": schedule.sharing_level,
        "n_items": len(results),
        "dense_accuracy_pct": 100.0 * statistics.fmean(r["dense"]["correct"] for r in results),
        "share_accuracy_pct": 100.0 * statistics.fmean(r["share"]["correct"] for r in results),
        "mean_retained_flops_pct": 100.0 * statistics.fmean(
            r["flops"]["retained_flops_ratio"] for r in results
        ),
        "mean_dense_tflops": statistics.fmean(r["flops"]["dense_tflops"] for r in results),
        "mean_share_tflops": statistics.fmean(r["flops"]["share_tflops"] for r in results),
    }
    _atomic_write(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

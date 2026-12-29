#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor

from eval.datasets import DEFAULT_FRAMES, DEFAULT_LONGER_EDGE, LETTERS, FramePrefetch, build_mc_prompt, load_dataset_items
from share import (
    DEFAULT_SHARING_LEVEL,
    ShareConfig,
    dense_layer_macs,
    extract_decoder_dims,
    get_schedule,
)

from .illava_share import _combo_macs, _run_forward, load_patched_qwen3_vl, make_share_runtime
from .matched_flops import solve_earlytom_retention

THIRD_PARTY_EARLYTOM = Path(__file__).resolve().parent / "third_party" / "earlytom"
DEFAULT_RETENTION: float = 0.20


def earlytom_preset(dataset: str, retention: float) -> dict[str, Any]:
    return {
        "enable_illava_vit": True,
        "illava_vit_k": [],
        "illava_vit_r": 1.0,
        "illava_vit_mode": 1,
        "enable_illava_llm": True,
        "illava_llm_k": [],
        "illava_llm_r": 1.0,
        "illava_llm_mode": 1,
        "enable_earlytom": True,
        "earlytom_retain_ratio": float(retention),
        "earlytom_tau": 0.5 if dataset == "videomme" else 0.8,
        "earlytom_ema": 0.9,
        "earlytom_max_window": 6,
        "earlytom_vision_layers": [8, 21, 23] if dataset == "videomme" else [6, 14, 20],
    }


def _load_earlytom_port():
    port_file = THIRD_PARTY_EARLYTOM / "earlytom_q3_port.py"
    spec = importlib.util.spec_from_file_location("earlytom_q3_port", port_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load EarlyTom port {port_file}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["earlytom_q3_port"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    parser = argparse.ArgumentParser(description="EarlyTom-Q3 + Share vs Matched-FLOPs EarlyTom-Q3.")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--dataset", required=True, choices=["mvbench", "videomme", "longvideobench"])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--annotation-file", type=Path, default=None)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--retention", type=float, default=DEFAULT_RETENTION)
    parser.add_argument("--sharing-level", type=float, default=DEFAULT_SHARING_LEVEL)
    parser.add_argument("--attn-implementation", type=str, default="flash_attention_2")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    items = load_dataset_items(
        args.dataset, args.data_root, annotation_file=args.annotation_file, video_dir=args.video_dir
    )
    if args.limit is not None:
        items = items[: args.limit]

    schedule = get_schedule("qwen3_vl_8b", sharing_level=args.sharing_level)
    config = ShareConfig()
    base_preset = earlytom_preset(args.dataset, args.retention)

    processor = AutoProcessor.from_pretrained(args.model_path)
    model = load_patched_qwen3_vl(
        args.model_path,
        base_preset,
        THIRD_PARTY_EARLYTOM / "modeling_qwen3_vl_earlytom_q3.py",
        attn_implementation=args.attn_implementation,
    )
    et_port = _load_earlytom_port()
    et_port.install_earlytom_q3(model)
    d, m, dkv, n_layers = extract_decoder_dims(model)

    prefetch = FramePrefetch(n_frames=args.frames, longer=DEFAULT_LONGER_EDGE)
    records: list[dict[str, Any]] = []
    try:
        for idx, item in enumerate(items):
            prefetch.prime(items, idx)
            frames = prefetch.get(item)
            prompt = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": build_mc_prompt(item)}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            cpu = processor(
                text=[prompt],
                videos=[frames],
                video_metadata=[{"total_num_frames": int(frames.shape[0]), "fps": 2.0}],
                return_tensors="pt",
                padding=True,
            )
            gpu = {k: v.to("cuda:0") if torch.is_tensor(v) else v for k, v in cpu.items()}
            opt_ids = [
                int(processor.tokenizer.encode(ch, add_special_tokens=False)[-1])
                for ch in LETTERS[: len(item["options"])]
            ]
            orig_n = int(gpu["input_ids"].shape[1])
            orig_v = int((gpu["input_ids"][0] == model.config.video_token_id).sum().item())
            dense_macs = float(n_layers) * dense_layer_macs(orig_n, d, m, dkv)

            # 1) Base EarlyTom-Q3
            base_pred, _, _ = _run_forward(model, gpu, opt_ids, dict(base_preset))

            # 2) EarlyTom-Q3 + Share
            runtime = make_share_runtime(schedule, skip_layers=set(), config=config)
            combo_cfg = dict(base_preset, _share_runtime=runtime)
            plus_pred, _, _ = _run_forward(model, gpu, opt_ids, combo_cfg)
            combo_macs = _combo_macs(runtime["token_trace"], schedule, set(), d, m, dkv)

            # 3) Equal-FLOPs Token-only EarlyTom-Q3 control
            matched_ret, _ = solve_earlytom_retention(
                orig_n, orig_v, combo_macs, d, m, dkv, n_layers=n_layers
            )
            matched_cfg = earlytom_preset(args.dataset, matched_ret)
            matched_pred, _, matched_seq = _run_forward(model, gpu, opt_ids, matched_cfg)
            matched_macs = sum(dense_layer_macs(n, d, m, dkv) for n in matched_seq)

            ans = item["answer_letter"]
            records.append({
                "qid": item["qid"],
                "tokens_retained_ratio": float(runtime["token_trace"][-1]["visual_tokens"]) / max(1, orig_v),
                "plus_share_flops_ratio": combo_macs / dense_macs,
                "matched_pure_flops_ratio": matched_macs / dense_macs,
                "base": {"prediction_letter": base_pred, "correct": base_pred == ans},
                "plus_share": {"prediction_letter": plus_pred, "correct": plus_pred == ans},
                "token_only": {"prediction_letter": matched_pred, "correct": matched_pred == ans},
            })

            if (idx + 1) % 25 == 0 or idx + 1 == len(items):
                b_acc = 100.0 * statistics.fmean(r["base"]["correct"] for r in records)
                p_acc = 100.0 * statistics.fmean(r["plus_share"]["correct"] for r in records)
                t_acc = 100.0 * statistics.fmean(r["token_only"]["correct"] for r in records)
                print(
                    f"[{idx + 1}/{len(items)}] Base={b_acc:.2f}% +Share={p_acc:.2f}% "
                    f"Token-only={t_acc:.2f}% (delta={p_acc - t_acc:+.2f} pp)"
                )
            if (idx + 1) % 20 == 0:
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        prefetch.close()

    summary = {
        "method": "earlytom_q3",
        "model": "qwen3_vl_8b",
        "dataset": args.dataset,
        "frames": args.frames,
        "retention": args.retention,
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

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from eval.backend import VideoLLMBackend
from eval.datasets import extract_frames
from share import (
    CALIBRATION_GRID_Q,
    CALIBRATION_PROBED_K,
    DEFAULT_BAND_SIZES,
    ShareConfig,
    ShareSchedule,
    share_context,
)

AXES: tuple[str, ...] = ("attention", "ffn", "joint")
DEFAULT_FRAMES: int = 32
DEFAULT_LONGER_EDGE: int = 448


def band_indices(band_sizes: tuple[int, ...]) -> list[list[int]]:
    bands: list[list[int]] = []
    cursor = 0
    for size in band_sizes:
        bands.append(list(range(cursor, cursor + int(size))))
        cursor += int(size)
    return bands


def _build_answer_token_ids(tokenizer, answer_text: str) -> list[int]:
    ids = tokenizer.encode(answer_text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Empty tokenization for target text {answer_text!r}")
    return [int(x) for x in ids]


def _append_answer_tokens(
    backend: VideoLLMBackend,
    prepared: dict[str, Any],
    answer_ids: list[int],
) -> tuple[dict[str, Any], torch.Tensor, int]:
    hidden = prepared["hidden"]
    device = hidden.device
    n_prompt = int(hidden.shape[1])
    if len(answer_ids) <= 1:
        targets = torch.tensor(answer_ids, dtype=torch.long, device=device)
        return prepared, targets, n_prompt - 1

    prefix_ids = torch.tensor([answer_ids[:-1]], dtype=torch.long, device=device)
    embed_fn = backend.model.model.get_input_embeddings()
    ans_embeds = embed_fn(prefix_ids).to(device=device, dtype=hidden.dtype)
    ext_hidden = torch.cat([hidden, ans_embeds], dim=1)
    n_add = int(prefix_ids.shape[1])

    pos = prepared["position_ids"]
    last_pos = pos[..., -1:]
    delta = torch.arange(1, n_add + 1, device=device, dtype=pos.dtype)
    if pos.ndim == 3:
        ext_pos = torch.cat([pos, last_pos + delta[None, None, :]], dim=-1)
    else:
        ext_pos = torch.cat([pos, last_pos + delta[None, :]], dim=-1)

    ext_mask = torch.cat(
        [prepared["visual_mask"], torch.zeros((1, n_add), dtype=torch.bool, device=device)],
        dim=1,
    )
    ext_prepared = dict(
        prepared,
        hidden=ext_hidden,
        position_ids=ext_pos,
        visual_mask=ext_mask,
    )
    targets = torch.tensor(answer_ids, dtype=torch.long, device=device)
    return ext_prepared, targets, n_prompt - 1


def _perturbation_metrics(
    dense_logits: torch.Tensor,
    share_logits: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, float]:
    dense_logp = F.log_softmax(dense_logits.float(), dim=-1)
    share_logp = F.log_softmax(share_logits.float(), dim=-1)
    dense_p = dense_logp.exp()
    kl = (dense_p * (dense_logp - share_logp)).sum(dim=-1).clamp_min(0.0)
    idx = torch.arange(int(targets.numel()), device=targets.device)
    dense_nll = -dense_logp[idx, targets]
    share_nll = -share_logp[idx, targets]

    return {
        "kl_full_vocab_mean": float(kl.mean().item()),
        "dense_label_nll_mean": float(dense_nll.mean().item()),
        "label_nll_mean": float(share_nll.mean().item()),
        "label_nll_increment_mean": float((share_nll - dense_nll).mean().item()),
        "label_token_count": int(targets.numel()),
    }


@torch.inference_mode()
def probe_record(
    backend: VideoLLMBackend,
    record: dict[str, Any],
    video_root: Path,
    bands: list[list[int]],
    config: ShareConfig,
    n_frames: int = DEFAULT_FRAMES,
    longer: int = DEFAULT_LONGER_EDGE,
    target_mode: str = "choice_letter",
) -> dict[str, Any]:
    video_path = video_root / record["video_relpath"]
    frames = extract_frames({"video_path": str(video_path)}, n_frames=n_frames, longer=longer)

    prompt_text = record["question"]
    if record.get("instruction"):
        prompt_text = f"{record['instruction']}\n{prompt_text}"
    if target_mode == "choice_letter":
        prompt_text = f"{prompt_text}\nAnswer: ("
        answer_text = record["correct_letter"]
    else:
        answer_text = record["answer"]

    prepared = backend.prepare_from_prompt(frames, prompt_text)
    answer_ids = _build_answer_token_ids(backend.processor.tokenizer, answer_text)
    ext_prepared, targets, start_idx = _append_answer_tokens(backend, prepared, answer_ids)

    seq_len = int(ext_prepared["hidden"].shape[1])
    vid_pos = ext_prepared["vid_pos"]
    geometry = {"T": ext_prepared["t"], "H": ext_prepared["h"], "W": ext_prepared["w"]}
    n_layers = len(backend.layers)

    dense_hidden = backend.decode_sequence(ext_prepared)[:, start_idx : start_idx + len(answer_ids), :]
    dense_logits = backend.lm_head(dense_hidden)[0]

    probes: dict[str, dict[str, float]] = {}
    for band_idx, layer_ids in enumerate(bands):
        for axis in AXES:
            for k_val in CALIBRATION_PROBED_K:
                ratio = 1.0 - float(k_val) / float(CALIBRATION_GRID_Q)
                attn_r = [1.0] * n_layers
                ffn_r = [1.0] * n_layers
                for l_idx in layer_ids:
                    if axis in ("attention", "joint"):
                        attn_r[l_idx] = ratio
                    if axis in ("ffn", "joint"):
                        ffn_r[l_idx] = ratio
                sched = ShareSchedule(
                    name=f"probe_b{band_idx:02d}_{axis}_r{ratio:.3f}",
                    model=backend.model_name,
                    attention_ratios=tuple(attn_r),
                    ffn_ratios=tuple(ffn_r),
                )
                with share_context(
                    backend.layers,
                    backend.model_family,
                    sched,
                    vid_pos,
                    seq_len,
                    geometry=geometry,
                    config=config,
                    variant="both",
                ):
                    share_hidden = backend.decode_sequence(ext_prepared)[
                        :, start_idx : start_idx + len(answer_ids), :
                    ]
                    share_logits = backend.lm_head(share_hidden)[0]
                key = f"b{band_idx:02d}_{axis}_r{ratio:.3f}"
                probes[key] = _perturbation_metrics(dense_logits, share_logits, targets)

    return {
        "qid": record["qid"],
        "video_id": record["video_id"],
        "subtype": record["subtype"],
        "supertype": record["supertype"],
        "probes": probes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="1")
    parser.add_argument(
        "--model",
        required=True,
        choices=["qwen3_vl_8b", "qwen3_vl_32b", "qwen2_vl_7b", "llava_ov_7b"],
    )
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--split", type=str, default="candidate")
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument(
        "--target-mode",
        choices=["choice_letter", "answer"],
        default="answer",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = [r for r in manifest["records"] if r.get("split", args.split) == args.split]
    bands = band_indices(DEFAULT_BAND_SIZES[args.model])
    config = ShareConfig()

    backend = VideoLLMBackend(args.model, args.model_path)
    out_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(records, 1):
        row = probe_record(
            backend,
            rec,
            args.video_root,
            bands,
            config,
            n_frames=args.frames,
            target_mode=args.target_mode,
        )
        out_rows.append(row)
        print(f"[{idx}/{len(records)}] probed qid={rec['qid']} ({rec['supertype']})")
        gc.collect()
        torch.cuda.empty_cache()

    payload = {
        "protocol": {
            "model": args.model,
            "split": args.split,
            "frames": args.frames,
            "target_mode": args.target_mode,
            "metrics": ["kl_full_vocab_mean", "label_nll_increment_mean"],
            "bands": bands,
            "grid_q": CALIBRATION_GRID_Q,
            "probed_k": list(CALIBRATION_PROBED_K),
        },
        "records": out_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved probe results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

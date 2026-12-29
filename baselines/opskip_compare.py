#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from eval.backend import VideoLLMBackend
from eval.datasets import (
    DEFAULT_FRAMES,
    DEFAULT_LONGER_EDGE,
    FramePrefetch,
    extract_frames,
    load_dataset_items,
)
from share import (
    DEFAULT_SHARING_LEVEL,
    ShareConfig,
    compute_prefill_flops,
    dense_layer_macs,
    get_schedule,
    share_layer_macs,
)

THIRD_PARTY_OPSKIP = Path(__file__).resolve().parent / "third_party" / "opskip"

OPSKIP_ACTIONS: tuple[str, ...] = ("full", "skip_attention", "skip_ffn", "freeze")


CANONICAL_OPSKIP_POLICIES: dict[str, tuple[str, ...]] = {
    "qwen3_vl_8b": (
        "full", "skip_ffn", "skip_ffn", "skip_attention", "skip_attention", "skip_attention",
        "skip_attention", "skip_ffn", "full", "skip_attention", "full", "full",
        "full", "full", "full", "full", "full", "full",
        "skip_ffn", "skip_ffn", "skip_ffn", "freeze", "freeze", "skip_ffn",
        "skip_attention", "freeze", "freeze", "freeze", "skip_attention", "skip_attention",
        "skip_attention", "freeze", "freeze", "freeze", "freeze", "freeze",
    ),
    "qwen2_vl_7b": (
        "skip_attention", "full", "skip_attention", "skip_attention", "skip_ffn",
        "skip_attention", "skip_ffn", "skip_attention", "full", "full",
        "full", "full", "full", "full", "skip_ffn",
        "skip_ffn", "freeze", "skip_attention", "skip_attention", "freeze",
        "skip_attention", "freeze", "freeze", "freeze", "freeze",
        "freeze", "skip_attention", "freeze",
    ),
}


def _import_official_opskip():
    if str(THIRD_PARTY_OPSKIP) not in sys.path:
        sys.path.insert(0, str(THIRD_PARTY_OPSKIP))
    from opskip.patch import _patch_layer, _restore
    from opskip.policy import Policy
    from opskip.runtime import PrefillState

    return Policy, PrefillState, _patch_layer, _restore


def actions_to_carrier_ratios(actions: Sequence[str]) -> tuple[list[float], list[float]]:
    attn_ratios = [0.0 if a in ("skip_attention", "freeze") else 1.0 for a in actions]
    ffn_ratios = [0.0 if a in ("skip_ffn", "freeze") else 1.0 for a in actions]
    return attn_ratios, ffn_ratios


def opskip_prefill_flops(
    n_tokens: int,
    n_visual: int,
    hidden_size: int,
    intermediate_size: int,
    kv_dim: int,
    actions: Sequence[str],
) -> dict[str, float]:
    attn_r, ffn_r = actions_to_carrier_ratios(actions)
    dense_macs = len(actions) * dense_layer_macs(n_tokens, hidden_size, intermediate_size, kv_dim)
    method_macs = sum(
        share_layer_macs(n_tokens, n_visual, hidden_size, intermediate_size, kv_dim, ra, rf)
        for ra, rf in zip(attn_r, ffn_r)
    )
    return {
        "dense_macs": dense_macs,
        "opskip_macs": method_macs,
        "dense_tflops": 2.0 * dense_macs / 1e12,
        "opskip_tflops": 2.0 * method_macs / 1e12,
        "retained_flops_ratio": method_macs / max(dense_macs, 1.0),
    }


@contextlib.contextmanager
def opskip_context(
    layers,
    model_name: str,
    visual_mask: torch.Tensor,
    actions: Sequence[str],
):
    Policy, PrefillState, patch_layer, restore_layers = _import_official_opskip()
    opskip_family = "qwen3_vl" if model_name == "qwen3_vl_8b" else "qwen2_5_vl"

    state = PrefillState(optimized=True, use_triton=False)
    state.reset(visual_mask)
    policy = Policy(
        model_family=opskip_family,
        num_layers=len(layers),
        attention_only=tuple(i for i, a in enumerate(actions) if a == "skip_ffn"),
        ffn_only=tuple(i for i, a in enumerate(actions) if a == "skip_attention"),
        freeze=tuple(i for i, a in enumerate(actions) if a == "freeze"),
        mlp_chunk_size=512 if model_name == "qwen3_vl_8b" else 0,
    )
    changes: list[Any] = []
    try:
        for i, action in enumerate(actions):
            if action != "full":
                patch_layer(layers[i], policy.action(i), state, policy, changes)
        yield
    finally:
        restore_layers(changes)
        state.reset()


def _full_vocab_kl(dense_logits: torch.Tensor, other_logits: torch.Tensor) -> float:
    log_p = torch.log_softmax(dense_logits.float(), dim=-1)
    log_q = torch.log_softmax(other_logits.float(), dim=-1)
    return max(0.0, float((log_p.exp() * (log_p - log_q)).sum().item()))


@torch.inference_mode()
def probe_opskip_layers(
    backend: VideoLLMBackend,
    records: Sequence[dict[str, Any]],
    video_root: Path,
    *,
    n_frames: int = DEFAULT_FRAMES,
    longer: int = DEFAULT_LONGER_EDGE,
) -> list[dict[str, Any]]:
    n_layers = len(backend.layers)
    probed: list[dict[str, Any]] = []

    for idx, rec in enumerate(records, 1):
        frames = extract_frames(
            {"video_path": str(video_root / rec["video_relpath"])},
            n_frames=n_frames,
            longer=longer,
        )
        prompt = rec.get("model_prompt") or rec["question"]
        prepared = backend.prepare_from_prompt(frames, prompt)

        cache: dict[int, tuple[torch.Tensor, dict[str, Any]]] = {}
        handles = []
        for i, layer in enumerate(backend.layers):
            def _capture(module, args, kwargs, layer_id=i):
                kw = dict(kwargs)
                h = args[0] if args else kw.pop("hidden_states")
                cache[layer_id] = (h.clone(), kw)

            handles.append(layer.register_forward_pre_hook(_capture, with_kwargs=True))
        try:
            dense_logits = backend.lm_head(backend.decode_last(prepared))[0].float()
        finally:
            for handle in handles:
                handle.remove()

        def _replay_suffix(start_layer: int) -> torch.Tensor:
            hidden = cache[start_layer][0]
            lm = backend.model.model.language_model
            for j in range(start_layer, n_layers):
                out = backend.layers[j](hidden, **cache[j][1])
                hidden = out[0] if isinstance(out, tuple) else out
                if (
                    backend.model_family == "qwen3_vl"
                    and prepared["deepstack"] is not None
                    and j < len(prepared["deepstack"])
                ):
                    hidden = lm._deepstack_process(
                        hidden, prepared["visual_mask"], prepared["deepstack"][j]
                    )
            return backend.lm_head(lm.norm(hidden)[:, -1, :])[0].float()

        risks: dict[str, float] = {}
        for layer_idx in range(n_layers):
            for action in OPSKIP_ACTIONS[1:]:
                actions = ["full"] * n_layers
                actions[layer_idx] = action
                with opskip_context(
                    backend.layers, backend.model_name, prepared["visual_mask"], actions
                ):
                    other_logits = _replay_suffix(layer_idx)
                risks[f"{layer_idx}:{action}"] = _full_vocab_kl(dense_logits, other_logits)

        probed.append({
            "qid": rec.get("qid") or rec.get("sample_id"),
            "n_tokens": int(prepared["hidden"].shape[1]),
            "n_visual": int(prepared["vid_pos"].numel()),
            "per_frame": [prepared["h"] * prepared["w"]] * prepared["t"],
            "risks": risks,
        })
        print(f"[opskip probe {idx}/{len(records)}] qid={probed[-1]['qid']}")
        del prepared, cache
        gc.collect()
        torch.cuda.empty_cache()

    return probed


def select_opskip_policy(
    probed_rows: Sequence[dict[str, Any]],
    dims: tuple[int, int, int, int],
    share_attention_ratios: Sequence[float],
    share_ffn_ratios: Sequence[float],
) -> tuple[list[dict[str, Any]], float]:
    d, m, dkv, n_layers = dims
    risks = {
        action: np.mean(
            [[row["risks"][f"{i}:{action}"] for i in range(n_layers)] for row in probed_rows],
            axis=0,
        )
        for action in OPSKIP_ACTIONS[1:]
    }
    rank = np.argsort(risks["skip_attention"] + risks["skip_ffn"], kind="stable").tolist()

    share_den = 0.0
    share_num = 0.0
    for row in probed_rows:
        fl = compute_prefill_flops(
            row["n_tokens"],
            row["n_visual"],
            d,
            m,
            dkv,
            share_attention_ratios,
            share_ffn_ratios,
            per_frame_counts=row.get("per_frame"),
        )
        share_num += fl["share_macs"]
        share_den += fl["dense_macs"]
    target_retained = share_num / max(share_den, 1.0)

    candidates: dict[tuple[str, ...], dict[str, Any]] = {}
    thresholds = [-1.0, *sorted(set(risks["freeze"].tolist()))]
    for b_count in range(1, n_layers + 1):
        for tau in thresholds:
            actions = ["full"] * n_layers
            for layer_idx in rank[:b_count]:
                if risks["freeze"][layer_idx] <= tau:
                    actions[layer_idx] = "freeze"
                elif risks["skip_attention"][layer_idx] < risks["skip_ffn"][layer_idx]:
                    actions[layer_idx] = "skip_attention"
                else:
                    actions[layer_idx] = "skip_ffn"
            key = tuple(actions)
            if key in candidates:
                continue
            num = 0.0
            den = 0.0
            for row in probed_rows:
                fl = opskip_prefill_flops(row["n_tokens"], row["n_visual"], d, m, dkv, actions)
                num += fl["opskip_macs"]
                den += fl["dense_macs"]
            retained = num / max(den, 1.0)
            candidates[key] = {
                "actions": actions,
                "selected_layers": b_count,
                "freeze_threshold": float(tau),
                "retained_flops_ratio": retained,
                "budget_gap": abs(retained - target_retained),
                "additive_kl": float(
                    sum(risks[a][i] for i, a in enumerate(actions) if a != "full")
                ),
            }

    all_cands = list(candidates.values())
    eligible = [c for c in all_cands if c["budget_gap"] <= 0.0025]
    if not eligible:
        min_gap = min(c["budget_gap"] for c in all_cands)
        eligible = [c for c in all_cands if c["budget_gap"] <= min_gap + 1e-12]
    finalists = sorted(eligible, key=lambda c: (c["additive_kl"], c["budget_gap"]))[:4]
    return finalists, target_retained


def main() -> int:
    parser = argparse.ArgumentParser(description="1")
    parser.add_argument("--model", required=True, choices=["qwen3_vl_8b", "qwen2_vl_7b"])
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--dataset", required=True, choices=["mvbench", "videomme"])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--annotation-file", type=Path, default=None)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--sharing-level", type=float, default=DEFAULT_SHARING_LEVEL)
    parser.add_argument(
        "--calibrate-manifest",
        type=Path,
        default=None
    )
    parser.add_argument("--calibration-video-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    schedule = get_schedule(args.model, sharing_level=args.sharing_level)
    config = ShareConfig()
    backend = VideoLLMBackend(args.model, args.model_path, max_frames=args.frames)
    dims = backend.dimensions()
    d, m, dkv, _ = dims

    if args.calibrate_manifest is not None:
        if args.calibration_video_root is None:
            raise ValueError("wrong")
        manifest = json.loads(args.calibrate_manifest.read_text(encoding="utf-8"))
        cal_records = [r for r in manifest["records"] if r.get("split", "candidate") == "candidate"]
        probed = probe_opskip_layers(
            backend, cal_records, args.calibration_video_root, n_frames=args.frames
        )
        finalists, target_retained = select_opskip_policy(
            probed, dims, schedule.attention_ratios, schedule.ffn_ratios
        )

        for f in finalists:
            f["full_policy_kls"] = []
        for rec in cal_records:
            frames = extract_frames(
                {"video_path": str(args.calibration_video_root / rec["video_relpath"])},
                n_frames=args.frames,
                longer=DEFAULT_LONGER_EDGE,
            )
            prepared = backend.prepare_from_prompt(frames, rec.get("model_prompt") or rec["question"])
            dense_logits = backend.lm_head(backend.decode_last(prepared))[0].float()
            for f in finalists:
                with opskip_context(
                    backend.layers, backend.model_name, prepared["visual_mask"], f["actions"]
                ):
                    other_logits = backend.lm_head(backend.decode_last(prepared))[0].float()
                f["full_policy_kls"].append(_full_vocab_kl(dense_logits, other_logits))
            del prepared
            gc.collect()
            torch.cuda.empty_cache()
        for f in finalists:
            f["mean_full_policy_kl"] = float(statistics.fmean(f["full_policy_kls"]))
        chosen = min(finalists, key=lambda c: (c["mean_full_policy_kl"], c["budget_gap"]))
        actions = list(chosen["actions"])
    else:
        actions = list(CANONICAL_OPSKIP_POLICIES[args.model])

    items = load_dataset_items(
        args.dataset,
        args.data_root,
        annotation_file=args.annotation_file,
        video_dir=args.video_dir,
    )
    if args.limit is not None:
        items = items[: args.limit]

    args.output.mkdir(parents=True, exist_ok=True)
    prefetch = FramePrefetch(n_frames=args.frames, longer=DEFAULT_LONGER_EDGE)
    records: list[dict[str, Any]] = []
    try:
        for idx, item in enumerate(items):
            prefetch.prime(items, idx)
            frames = prefetch.get(item)
            prepared = backend.prepare(frames, item)

            n_tokens = int(prepared["hidden"].shape[1])
            n_visual = int(prepared["vid_pos"].numel())
            per_frame = [prepared["h"] * prepared["w"]] * prepared["t"]

            dense_logits, _ = backend.execute_prefill(prepared, variant="dense")
            share_logits, _ = backend.execute_prefill(
                prepared, schedule, config=config, variant="both"
            )
            with opskip_context(
                backend.layers, backend.model_name, prepared["visual_mask"], actions
            ):
                opskip_logits = backend.lm_head(backend.decode_last(prepared))[0]

            share_fl = compute_prefill_flops(
                n_tokens,
                n_visual,
                d,
                m,
                dkv,
                schedule.attention_ratios,
                schedule.ffn_ratios,
                per_frame_counts=per_frame,
            )
            opskip_fl = opskip_prefill_flops(n_tokens, n_visual, d, m, dkv, actions)

            records.append({
                "qid": item["qid"],
                "n_tokens": n_tokens,
                "n_visual": n_visual,
                "dense": backend.score_mc(dense_logits, item),
                "share": {
                    **backend.score_mc(share_logits, item),
                    "retained_flops_ratio": share_fl["retained_flops_ratio"],
                },
                "opskip": {
                    **backend.score_mc(opskip_logits, item),
                    "retained_flops_ratio": opskip_fl["retained_flops_ratio"],
                },
            })
            if (idx + 1) % 25 == 0 or idx + 1 == len(items):
                print(
                    f"[{idx + 1}/{len(items)}] "
                    f"dense={100 * statistics.fmean(r['dense']['correct'] for r in records):.2f}% "
                    f"share={100 * statistics.fmean(r['share']['correct'] for r in records):.2f}% "
                    f"opskip={100 * statistics.fmean(r['opskip']['correct'] for r in records):.2f}%"
                )
            del prepared, dense_logits, share_logits, opskip_logits
            if (idx + 1) % 20 == 0:
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        prefetch.close()

    summary = {
        "model": args.model,
        "dataset": args.dataset,
        "frames": args.frames,
        "n_items": len(records),
        "opskip_actions": actions,
        "dense_accuracy_pct": 100.0 * statistics.fmean(r["dense"]["correct"] for r in records),
        "share_accuracy_pct": 100.0 * statistics.fmean(r["share"]["correct"] for r in records),
        "opskip_accuracy_pct": 100.0 * statistics.fmean(r["opskip"]["correct"] for r in records),
        "share_retained_flops_pct": 100.0 * statistics.fmean(
            r["share"]["retained_flops_ratio"] for r in records
        ),
        "opskip_retained_flops_pct": 100.0 * statistics.fmean(
            r["opskip"]["retained_flops_ratio"] for r in records
        ),
    }
    (args.output / "items.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

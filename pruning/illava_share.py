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
    ShareSchedule,
    dense_layer_macs,
    effective_ratio,
    extract_decoder_dims,
    get_schedule,
    share_layer_macs,
)
from share.patchers import _make_attn_forward, _make_ffn_forward

from .matched_flops import solve_illava_retention

THIRD_PARTY_ILLAVA = Path(__file__).resolve().parent / "third_party" / "illava"

OFFICIAL_ILLAVA_PRESET: dict[str, Any] = {
    "enable_illava_vit": True,
    "illava_vit_k": [2, 3, 4, 5, 6, 7, 8],
    "illava_vit_r": 0.85,
    "illava_vit_mode": 3,
    "enable_illava_llm": True,
    "illava_llm_k": [21, 23, 25],
    "illava_llm_r": 0.7,
    "illava_llm_mode": 3,
}
MATCHED_LLM_LAYERS: list[int] = [3, 5, 7]


def _install_illava_flash_attn_hook() -> None:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    orig_fn = ALL_ATTENTION_FUNCTIONS.get("flash_attention_2")
    if orig_fn is None or getattr(orig_fn, "_illava_lse_wrapped", False):
        return

    from flash_attn import flash_attn_func, flash_attn_varlen_func

    def _wrapped_flash_attention_forward(
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask,
        dropout: float = 0.0,
        scaling: float | None = None,
        sliding_window: int | None = None,
        softcap: float | None = None,
        return_attn_weights: bool = False,
        **kwargs,
    ):
        if not return_attn_weights:
            return orig_fn(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout=dropout,
                scaling=scaling,
                sliding_window=sliding_window,
                softcap=softcap,
                **kwargs,
            )

        is_causal = kwargs.pop("is_causal", getattr(module, "is_causal", False))
        cu_q = kwargs.pop("cu_seq_lens_q", None)
        cu_k = kwargs.pop("cu_seq_lens_k", None)
        max_q = kwargs.pop("max_length_q", None)
        max_k = kwargs.pop("max_length_k", None)

        q = query.transpose(1, 2).contiguous()
        k = key.transpose(1, 2).contiguous()
        v = value.transpose(1, 2).contiguous()
        fa_kwargs: dict[str, Any] = {
            "dropout_p": dropout,
            "softmax_scale": scaling,
            "causal": bool(is_causal),
            "return_attn_probs": True,
        }
        if sliding_window is not None:
            fa_kwargs["window_size"] = (sliding_window, sliding_window)
        if softcap is not None:
            fa_kwargs["softcap"] = softcap

        if cu_q is not None and cu_k is not None:
            q_flat = q.reshape(-1, q.size(-2), q.size(-1))
            k_flat = k.reshape(-1, k.size(-2), k.size(-1))
            v_flat = v.reshape(-1, v.size(-2), v.size(-1))
            out, lse, _ = flash_attn_varlen_func(
                q_flat,
                k_flat,
                v_flat,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=int(max_q),
                max_seqlen_k=int(max_k),
                **fa_kwargs,
            )
            out = out.view(q.size(0), -1, out.size(-2), out.size(-1))
            return out, lse

        out, lse, _ = flash_attn_func(q, k, v, **fa_kwargs)
        return out, lse

    _wrapped_flash_attention_forward._illava_lse_wrapped = True
    ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = _wrapped_flash_attention_forward


def load_patched_qwen3_vl_module(patch_file: Path):
    import inspect
    import transformers.models.qwen3_vl  
    import transformers.utils.generic as hf_generic

    _install_illava_flash_attn_hook()

    module_name = f"transformers.models.qwen3_vl._{patch_file.stem}"
    mod = sys.modules.get(module_name)
    if mod is not None:
        return mod

    spec = importlib.util.spec_from_file_location(module_name, patch_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load patched modeling file {patch_file}")
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "transformers.models.qwen3_vl"
    sys.modules[module_name] = mod

    orig_cmi = getattr(hf_generic, "check_model_inputs", None)
    needs_shim = (
        orig_cmi is not None
        and "func" not in inspect.signature(orig_cmi).parameters
    )
    if needs_shim:
        def _compat_check_model_inputs(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return orig_cmi()(args[0])
            return orig_cmi(*args, **kwargs)
        hf_generic.check_model_inputs = _compat_check_model_inputs

    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    finally:
        if needs_shim:
            hf_generic.check_model_inputs = orig_cmi
    return mod


def load_patched_qwen3_vl(
    model_path: str,
    preset: dict[str, Any],
    patch_file: Path,
    *,
    attn_implementation: str = "flash_attention_2",
    device: str = "cuda:0",
):
    mod = load_patched_qwen3_vl_module(patch_file)
    model = mod.Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
        illava_config=dict(preset),
    ).to(device)
    model.eval()
    model.config.use_cache = False
    return model


def make_share_runtime(
    schedule: ShareSchedule,
    skip_layers: set[int],
    config: ShareConfig = ShareConfig(),
) -> dict[str, Any]:

    attn_caches: dict[int, dict[float, tuple]] = {}
    ffn_caches: dict[int, dict[float, tuple]] = {}
    attn_audit: dict[int, dict[str, Any]] = {}
    ffn_audit: dict[int, dict[str, Any]] = {}
    token_trace: list[dict[str, Any]] = []

    def attention_factory(module, orig, vid_pos, frame_ids, seq_len, ratio, layer_idx, audit_store):
        cache = attn_caches.setdefault(int(seq_len), {})
        return _make_attn_forward(
            module,
            orig,
            "qwen3_vl",
            vid_pos,
            int(seq_len),
            int(layer_idx),
            float(ratio),
            cache,
            audit_store,
            config,
            frame_ids=frame_ids,
        )

    def ffn_factory(orig, vid_pos, text_idx, ratio, seq_len, layer_idx, audit_store):
        cache = ffn_caches.setdefault(int(seq_len), {})
        return _make_ffn_forward(
            orig,
            vid_pos,
            text_idx,
            float(ratio),
            int(seq_len),
            int(layer_idx),
            cache,
            audit_store,
            config,
        )

    return {
        "attention_ratios": list(schedule.attention_ratios),
        "ffn_ratios": list(schedule.ffn_ratios),
        "attention_skip_layers": set(skip_layers),
        "attention_factory": attention_factory,
        "ffn_factory": ffn_factory,
        "attention_audit": attn_audit,
        "ffn_audit": ffn_audit,
        "token_trace": token_trace,
    }


def _combo_macs(
    token_trace: list[dict[str, Any]],
    schedule: ShareSchedule,
    skip_layers: set[int],
    d: int,
    m: int,
    dkv: int,
) -> float:
    total = 0.0
    for rec in sorted(token_trace, key=lambda r: r["layer"]):
        layer = int(rec["layer"])
        n = int(rec["sequence_tokens"])
        v = int(rec["visual_tokens"])
        ar = 1.0 if layer in skip_layers else float(schedule.attention_ratios[layer])
        fr = float(schedule.ffn_ratios[layer])
        ae = effective_ratio(ar, v)
        fe = effective_ratio(fr, v)
        if ae < 1.0 - 1e-12 or fe < 1.0 - 1e-12:
            total += share_layer_macs(n, v, d, m, dkv, ae, fe)
        else:
            total += dense_layer_macs(n, d, m, dkv)
    return total


@torch.inference_mode()
def _run_forward(model, gpu_inputs: dict[str, Any], option_ids: list[int], illava_cfg: dict[str, Any]):
    prev_cfg = getattr(model, "illava_config", None)
    layers = model.model.language_model.layers
    seq_trace: list[tuple[int, int]] = []
    hooks = []
    for idx, layer in enumerate(layers):
        def _capture(_mod, args, kwargs, layer_idx=idx):
            hidden = kwargs.get("hidden_states")
            if hidden is None:
                hidden = args[0]
            seq_trace.append((layer_idx, int(hidden.shape[1])))

        hooks.append(layer.register_forward_pre_hook(_capture, with_kwargs=True))
    try:
        # Qwen3VLForConditionalGeneration.forward passes self.illava_config down to self.model.
        model.illava_config = illava_cfg
        output = model(**gpu_inputs, use_cache=False, return_dict=True, logits_to_keep=1)
        logits = output.logits[0, -1, :]
    finally:
        model.illava_config = prev_cfg
        for h in hooks:
            h.remove()
    seq_lens = [length for _, length in sorted(seq_trace)]
    if len(seq_lens) != len(layers):
        raise RuntimeError(f"Incomplete layer trace: captured {len(seq_lens)} / {len(layers)} layers")
    vals = logits[option_ids].float().cpu().tolist()
    pred_idx = max(range(len(vals)), key=lambda i: vals[i])
    return LETTERS[pred_idx], vals, seq_lens


def main() -> int:
    parser = argparse.ArgumentParser(description="iLLaVA + Share vs Matched-FLOPs iLLaVA (Qwen3-VL).")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--dataset", required=True, choices=["mvbench", "videomme", "longvideobench"])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--annotation-file", type=Path, default=None)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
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
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = load_patched_qwen3_vl(
        args.model_path,
        OFFICIAL_ILLAVA_PRESET,
        THIRD_PARTY_ILLAVA / "modeling_qwen3_vl_sharepatch.py",
        attn_implementation=args.attn_implementation,
    )
    d, m, dkv, n_layers = extract_decoder_dims(model)
    skip_layers = {layer - 1 for layer in OFFICIAL_ILLAVA_PRESET["illava_llm_k"]}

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

            base_pred, _, base_seq = _run_forward(model, gpu, opt_ids, dict(OFFICIAL_ILLAVA_PRESET))

            runtime = make_share_runtime(schedule, skip_layers, config=config)
            combo_cfg = dict(OFFICIAL_ILLAVA_PRESET, _share_runtime=runtime)
            plus_pred, _, _ = _run_forward(model, gpu, opt_ids, combo_cfg)
            combo_macs = _combo_macs(runtime["token_trace"], schedule, skip_layers, d, m, dkv)

            init_segments = runtime["token_trace"][0]["visual_segment_tokens"]
            matched_ret, _, _ = solve_illava_retention(
                base_seq[0], init_segments, combo_macs, MATCHED_LLM_LAYERS, d, m, dkv, n_layers=n_layers
            )
            matched_cfg = dict(
                OFFICIAL_ILLAVA_PRESET, illava_llm_k=list(MATCHED_LLM_LAYERS), illava_llm_r=matched_ret
            )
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
        "method": "illava",
        "model": "qwen3_vl_8b",
        "dataset": args.dataset,
        "frames": args.frames,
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

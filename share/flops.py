from __future__ import annotations

from typing import Sequence


def effective_ratio(ratio: float, n_visual: int) -> float:
    if ratio >= 1.0 - 1e-12 or n_visual <= 0:
        return 1.0
    return max(1, min(n_visual, int(round(n_visual * float(ratio))))) / n_visual


def effective_frame_stratified_ratio(
    ratio: float,
    n_visual: int,
    per_frame_counts: Sequence[int] | None = None,
) -> float:
    if ratio >= 1.0 - 1e-12 or n_visual <= 0:
        return 1.0
    if per_frame_counts is None:
        return effective_ratio(ratio, n_visual)
    total_carriers = sum(
        max(1, min(int(c), int(round(int(c) * float(ratio)))))
        for c in per_frame_counts
        if int(c) > 0
    )
    return total_carriers / max(1, n_visual)


def dense_layer_macs(
    n_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    kv_dim: int,
) -> float:
    n = float(n_tokens)
    d = float(hidden_size)
    m = float(intermediate_size)
    dkv = float(kv_dim)
    return 2.0 * n * d * d + 2.0 * n * d * dkv + 2.0 * n * n * d + 3.0 * n * d * m


def share_layer_macs(
    n_tokens: int,
    n_visual: int,
    hidden_size: int,
    intermediate_size: int,
    kv_dim: int,
    attn_carrier_ratio: float,
    ffn_carrier_ratio: float,
) -> float:
    n = float(n_tokens)
    v = float(n_visual)
    n_text = n - v
    n_a = n_text + float(attn_carrier_ratio) * v
    n_f = n_text + float(ffn_carrier_ratio) * v
    d = float(hidden_size)
    m = float(intermediate_size)
    dkv = float(kv_dim)
    return 2.0 * n_a * d * d + 2.0 * n * d * dkv + 2.0 * n_a * n * d + 3.0 * n_f * d * m


def compute_prefill_flops(
    n_tokens: int,
    n_visual: int,
    hidden_size: int,
    intermediate_size: int,
    kv_dim: int,
    attention_ratios: Sequence[float],
    ffn_ratios: Sequence[float],
    per_frame_counts: Sequence[int] | None = None,
) -> dict[str, float]:
    if len(attention_ratios) != len(ffn_ratios):
        raise ValueError("")

    dense_macs = len(attention_ratios) * dense_layer_macs(
        n_tokens, hidden_size, intermediate_size, kv_dim
    )
    shared_macs = 0.0
    for ra, rf in zip(attention_ratios, ffn_ratios):
        eff_a = effective_frame_stratified_ratio(float(ra), n_visual, per_frame_counts)
        eff_f = effective_ratio(float(rf), n_visual)
        shared_macs += share_layer_macs(
            n_tokens, n_visual, hidden_size, intermediate_size, kv_dim, eff_a, eff_f
        )

    return {
        "dense_macs": dense_macs,
        "share_macs": shared_macs,
        "dense_tflops": 2.0 * dense_macs / 1e12,
        "share_tflops": 2.0 * shared_macs / 1e12,
        "retained_flops_ratio": shared_macs / max(dense_macs, 1.0),
    }


def extract_decoder_dims(model) -> tuple[int, int, int, int]:
    cfg = getattr(model.config, "text_config", model.config)
    d = int(cfg.hidden_size)
    m = int(cfg.intermediate_size)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
    head_dim = int(getattr(cfg, "head_dim", d // n_heads))
    kv_dim = n_kv * head_dim
    n_layers = int(cfg.num_hidden_layers)
    return d, m, kv_dim, n_layers

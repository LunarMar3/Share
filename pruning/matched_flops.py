
from __future__ import annotations

from typing import Callable, Sequence

from share import dense_layer_macs


def solve_visual_total(
    n_text: int,
    min_visual: int,
    max_visual: int,
    n_layers: int,
    target_macs: float,
    hidden_size: int,
    intermediate_size: int,
    kv_dim: int,
) -> tuple[int, float]:
    if min_visual > max_visual:
        raise ValueError(f"min_visual ({min_visual}) > max_visual ({max_visual})")
    best_key = (float("inf"), True)
    best_v = int(min_visual)
    best_macs = float("inf")
    for v in range(int(min_visual), int(max_visual) + 1):
        macs = float(n_layers) * dense_layer_macs(
            int(n_text) + v, hidden_size, intermediate_size, kv_dim
        )
        key = (abs(macs - target_macs), macs > target_macs)
        if key < best_key:
            best_key = key
            best_v = v
            best_macs = macs
    return best_v, best_macs


def balanced_frame_targets(total: int, n_frames: int) -> list[int]:
    total = int(total)
    n_frames = int(n_frames)
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")
    if total < n_frames:
        raise ValueError(f"total ({total}) < n_frames ({n_frames}) would drop a temporal unit")
    q, rem = divmod(total, n_frames)
    extra: set[int] = set()
    if rem:
        extra = {min(n_frames - 1, int((j + 0.5) * n_frames / rem)) for j in range(rem)}
        if len(extra) != rem:
            extra = set(range(rem))
    return [q + int(f in extra) for f in range(n_frames)]


def solve_vidcom2_scale(
    n_text: int,
    n_layers: int,
    target_macs: float,
    count_for_scale_fn: Callable[[float], int],
    hidden_size: int,
    intermediate_size: int,
    kv_dim: int,
    lo: float = 0.005,
    hi: float = 1.0,
    steps: int = 40,
) -> tuple[float, int, float]:
    def eval_scale(s: float) -> tuple[int, float]:
        v = int(count_for_scale_fn(s))
        macs = float(n_layers) * dense_layer_macs(
            int(n_text) + v, hidden_size, intermediate_size, kv_dim
        )
        return v, macs

    low, high = float(lo), float(hi)
    for _ in range(steps):
        mid = 0.5 * (low + high)
        _, mid_macs = eval_scale(mid)
        if mid_macs < target_macs:
            low = mid
        else:
            high = mid

    candidates = [low, high]
    best_s = min(candidates, key=lambda s: abs(eval_scale(s)[1] - target_macs))
    v_count, macs = eval_scale(best_s)
    return best_s, v_count, macs


def simulate_illava_sequence(
    first_n: int,
    segment_tokens: Sequence[int],
    retention: float,
    llm_layers: Sequence[int],
    n_layers: int = 36,
) -> list[int]:
    segments = [int(x) for x in segment_tokens]
    immutable = int(first_n) - sum(segments)
    llm_set = set(int(l) for l in llm_layers)
    seq: list[int] = []
    for layer in range(n_layers):
        if layer in llm_set:
            segments = [
                length - min(round(length * (1.0 - float(retention))), length - 1)
                for length in segments
            ]
        seq.append(immutable + sum(segments))
    return seq


def solve_illava_retention(
    first_n: int,
    segment_tokens: Sequence[int],
    target_macs: float,
    llm_layers: Sequence[int],
    hidden_size: int,
    intermediate_size: int,
    kv_dim: int,
    n_layers: int = 36,
) -> tuple[float, float, list[int]]:
    def score(ret: float) -> tuple[float, list[int]]:
        seq = simulate_illava_sequence(first_n, segment_tokens, ret, llm_layers, n_layers)
        macs = sum(dense_layer_macs(n, hidden_size, intermediate_size, kv_dim) for n in seq)
        return macs, seq

    lo, hi = 1e-6, 1.0 - 1e-6
    lo_mac, _ = score(lo)
    hi_mac, _ = score(hi)
    if target_macs <= lo_mac:
        candidates = [lo]
    elif target_macs >= hi_mac:
        candidates = [hi]
    else:
        for _ in range(56):
            mid = 0.5 * (lo + hi)
            if score(mid)[0] < target_macs:
                lo = mid
            else:
                hi = mid
        candidates = [
            lo, hi,
            max(1e-6, lo - 1e-7), min(1.0 - 1e-6, lo + 1e-7),
            max(1e-6, hi - 1e-7), min(1.0 - 1e-6, hi + 1e-7),
        ]

    best_ret = min(candidates, key=lambda r: abs(score(r)[0] - target_macs))
    pred_macs, pred_seq = score(best_ret)
    return best_ret, pred_macs, pred_seq


def solve_earlytom_retention(
    original_n: int,
    original_v: int,
    target_macs: float,
    hidden_size: int,
    intermediate_size: int,
    kv_dim: int,
    n_layers: int = 36,
) -> tuple[float, float]:
    n_text = int(original_n) - int(original_v)

    def macs_for(ret: float) -> float:
        kept_v = max(1, min(int(original_v), int(round(float(ret) * int(original_v)))))
        return float(n_layers) * dense_layer_macs(
            n_text + kept_v, hidden_size, intermediate_size, kv_dim
        )

    lo, hi = 0.01, 1.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if macs_for(mid) < target_macs:
            lo = mid
        else:
            hi = mid
    best_ret = min((lo, hi), key=lambda r: abs(macs_for(r) - target_macs))
    return best_ret, macs_for(best_ret)

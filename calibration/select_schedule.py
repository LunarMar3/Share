#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from share import (
    CALIBRATION_GRID_Q,
    CALIBRATION_PROBED_K,
    CALIBRATION_SUPERTYPES,
    DEFAULT_SHARING_LEVEL,
    ShareSchedule,
)

AXES: tuple[str, ...] = ("attention", "ffn", "joint")
DEFAULT_METRIC: str = "label_nll_increment_mean"
SUPPORTED_METRICS: tuple[str, ...] = ("kl_full_vocab_mean", "label_nll_increment_mean")


def _winsorized_mean_plus_se(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    lo, hi = np.quantile(arr, (0.10, 0.90))
    clipped = np.clip(arr, lo, hi)
    se = float(clipped.std(ddof=1)) / math.sqrt(len(clipped)) if len(clipped) > 1 else 0.0
    return float(clipped.mean() + se)


def macro_supertype_risk(
    records: Sequence[dict],
    probe_key: str,
    metric: str = DEFAULT_METRIC,
    supertypes: Sequence[str] = CALIBRATION_SUPERTYPES,
) -> float:
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"Unsupported metric={metric!r}; expected one of {SUPPORTED_METRICS}")
    per_type: list[float] = []
    for st in supertypes:
        vals = [float(r["probes"][probe_key][metric]) for r in records if r["supertype"] == st]
        if not vals:
            raise ValueError(f"Empty calibration supertype {st!r}")
        per_type.append(_winsorized_mean_plus_se(vals))
    return float(np.mean(per_type))


def _monotone_curve(points: dict[int, float], grid_q: int = CALIBRATION_GRID_Q) -> list[float]:
    anchors = (0, *CALIBRATION_PROBED_K)
    values = (0.0, *(points[k] for k in CALIBRATION_PROBED_K))
    curve: list[float] = []
    for k in range(grid_q):
        if k in points:
            v = float(points[k])
        elif k == 0:
            v = 0.0
        else:
            right = next(i for i, a in enumerate(anchors) if a >= k)
            left = right - 1
            a0, a1 = anchors[left], anchors[right]
            v0, v1 = values[left], values[right]
            v = v0 + (v1 - v0) * (k - a0) / float(a1 - a0)
        prev = curve[-1] if curve else 0.0
        curve.append(max(0.0, prev, float(v)))
    return curve


def build_monotone_curves(
    records: Sequence[dict],
    bands: Sequence[Sequence[int]],
    metric: str = DEFAULT_METRIC,
    grid_q: int = CALIBRATION_GRID_Q,
) -> dict[str, list[list[float]]]:
    curves: dict[str, list[list[float]]] = {axis: [] for axis in AXES}
    for axis in AXES:
        for b_idx in range(len(bands)):
            pts = {}
            for k in CALIBRATION_PROBED_K:
                ratio = 1.0 - k / float(grid_q)
                key = f"b{b_idx:02d}_{axis}_r{ratio:.3f}"
                pts[k] = macro_supertype_risk(records, key, metric=metric)
            curves[axis].append(_monotone_curve(pts, grid_q=grid_q))
    return curves


def compute_joint_cost(
    attn_curve: Sequence[float],
    ffn_curve: Sequence[float],
    joint_curve: Sequence[float],
    ka: int,
    kf: int,
) -> float:
    shared = min(ka, kf)
    val = joint_curve[shared]
    if ka > shared:
        val += attn_curve[ka] - attn_curve[shared]
    if kf > shared:
        val += ffn_curve[kf] - ffn_curve[shared]
    return max(0.0, float(val))


def select_schedule_dp(
    records: Sequence[dict],
    bands: Sequence[Sequence[int]],
    model: str,
    sharing_level: float = DEFAULT_SHARING_LEVEL,
    metric: str = DEFAULT_METRIC,
    grid_q: int = CALIBRATION_GRID_Q,
) -> tuple[ShareSchedule, float, list[tuple[int, int]]]:
    n_layers = sum(len(b) for b in bands)
    goal_units = int(round(2 * n_layers * float(sharing_level) * grid_q))
    curves = build_monotone_curves(records, bands, metric=metric, grid_q=grid_q)

    dp: dict[int, tuple[float, list[tuple[int, int]]]] = {0: (0.0, [])}
    for b_idx, band in enumerate(bands):
        band_len = len(band)
        next_dp: dict[int, tuple[float, list[tuple[int, int]]]] = {}
        for saved_so_far, (cost_so_far, path) in dp.items():
            for ka in range(grid_q):
                for kf in range(grid_q):
                    new_saved = saved_so_far + band_len * (ka + kf)
                    if new_saved > goal_units:
                        continue
                    c = cost_so_far + compute_joint_cost(
                        curves["attention"][b_idx],
                        curves["ffn"][b_idx],
                        curves["joint"][b_idx],
                        ka,
                        kf,
                    )
                    prev = next_dp.get(new_saved)
                    if prev is None or c < prev[0] - 1e-12:
                        next_dp[new_saved] = (c, [*path, (ka, kf)])
        dp = next_dp

    if goal_units not in dp:
        raise RuntimeError(f"Target saving budget S={sharing_level} is infeasible for bands={bands}")

    best_obj, choices = dp[goal_units]
    attn_ratios: list[float] = []
    ffn_ratios: list[float] = []
    for band, (ka, kf) in zip(bands, choices):
        ra = 1.0 - ka / float(grid_q)
        rf = 1.0 - kf / float(grid_q)
        attn_ratios.extend([ra] * len(band))
        ffn_ratios.extend([rf] * len(band))

    schedule = ShareSchedule(
        name=f"{model}_calibrated_s{int(round(sharing_level * 1000)):03d}",
        model=model,
        attention_ratios=tuple(attn_ratios),
        ffn_ratios=tuple(ffn_ratios),
    )
    return schedule, best_obj, choices


def main() -> int:
    parser = argparse.ArgumentParser(description="1")
    parser.add_argument("--probe-file", type=Path, required=True)
    parser.add_argument("--sharing-level", type=float, default=DEFAULT_SHARING_LEVEL)
    parser.add_argument(
        "--metric",
        type=str,
        default=DEFAULT_METRIC,
        choices=list(SUPPORTED_METRICS),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    payload = json.loads(args.probe_file.read_text(encoding="utf-8"))
    proto = payload["protocol"]
    bands = proto["bands"]
    model = proto["model"]
    grid_q = int(proto.get("grid_q", CALIBRATION_GRID_Q))

    schedule, objective, choices = select_schedule_dp(
        payload["records"],
        bands,
        model=model,
        sharing_level=args.sharing_level,
        metric=args.metric,
        grid_q=grid_q,
    )
    attn_bands = [1.0 - ka / float(grid_q) for ka, _ in choices]
    ffn_bands = [1.0 - kf / float(grid_q) for _, kf in choices]

    summary = {
        "name": schedule.name,
        "model": schedule.model,
        "sharing_level": schedule.sharing_level,
        "metric": args.metric,
        "objective": objective,
        "attention_band_ratios": attn_bands,
        "ffn_band_ratios": ffn_bands,
        "attention_ratios": list(schedule.attention_ratios),
        "ffn_ratios": list(schedule.ffn_ratios),
    }
    print(json.dumps(summary, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

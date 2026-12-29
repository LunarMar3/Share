
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

SKETCH_WIDTH: int = 32              
KMEANS_ITERATIONS: int = 1          
ATTENTION_WINDOW: int = 16         
POSITION_WEIGHT: float = 1.0       
DEFAULT_SHARING_LEVEL: float = 0.5  
DEFAULT_ENGINE: str = "triton"     

CALIBRATION_GRID_Q: int = 8
CALIBRATION_PROBED_K: tuple[int, ...] = (1, 4, 7) 
CALIBRATION_SUPERTYPES: tuple[str, ...] = ("causal", "temporal", "descriptive")

MODEL_FAMILIES: dict[str, str] = {
    "qwen3_vl_8b": "qwen3_vl",
    "qwen3_vl_32b": "qwen3_vl",
    "qwen2_vl_7b": "qwen2_vl",
    "llava_ov_7b": "llava_ov",
}

MODEL_LAYER_COUNTS: dict[str, int] = {
    "qwen3_vl_8b": 36,
    "qwen3_vl_32b": 64,
    "qwen2_vl_7b": 28,
    "llava_ov_7b": 28,
}

DEFAULT_BAND_SIZES: dict[str, tuple[int, ...]] = {
    "qwen3_vl_8b": (6, 6, 6, 6, 6, 6),
    "qwen3_vl_32b": (8, 8, 8, 8, 8, 8, 8, 8),
    "qwen2_vl_7b": (5, 4, 5, 5, 5, 4),
    "llava_ov_7b": (5, 4, 5, 5, 5, 4),
}


@dataclass(frozen=True)
class ShareConfig:

    sketch_width: int = SKETCH_WIDTH
    kmeans_iterations: int = KMEANS_ITERATIONS
    attention_window: int = ATTENTION_WINDOW
    position_weight: float = POSITION_WEIGHT
    engine: str = DEFAULT_ENGINE


@dataclass(frozen=True)
class ShareSchedule:

    name: str
    model: str
    attention_ratios: tuple[float, ...]
    ffn_ratios: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.attention_ratios) != len(self.ffn_ratios):
            raise ValueError(
                f"attention_ratios ({len(self.attention_ratios)}) and "
                f"ffn_ratios ({len(self.ffn_ratios)}) must have equal length"
            )

    @property
    def num_layers(self) -> int:
        return len(self.attention_ratios)

    @property
    def sharing_level(self) -> float:
        total_retained = sum(self.attention_ratios) + sum(self.ffn_ratios)
        return 1.0 - total_retained / (2.0 * self.num_layers)


def expand_band_ratios(
    band_sizes: Sequence[int],
    band_ratios: Sequence[float],
) -> tuple[float, ...]:
    if len(band_sizes) != len(band_ratios):
        raise ValueError("band_sizes and band_ratios must have equal length")
    expanded: list[float] = []
    for size, ratio in zip(band_sizes, band_ratios):
        expanded.extend([float(ratio)] * int(size))
    return tuple(expanded)


def make_schedule_from_bands(
    name: str,
    model: str,
    band_sizes: Sequence[int],
    attention_band_ratios: Sequence[float],
    ffn_band_ratios: Sequence[float],
) -> ShareSchedule:
    return ShareSchedule(
        name=name,
        model=model,
        attention_ratios=expand_band_ratios(band_sizes, attention_band_ratios),
        ffn_ratios=expand_band_ratios(band_sizes, ffn_band_ratios),
    )

CANONICAL_BAND_SCHEDULES: dict[str, dict[str, tuple[float, ...]]] = {
    "qwen3_vl_8b": {
        "attention": (0.125, 1.0, 1.0, 0.5, 0.125, 0.125),
        "ffn": (0.875, 0.875, 1.0, 0.125, 0.125, 0.125),
    },
    "qwen2_vl_7b": {
        "attention": (0.125, 0.75, 1.0, 0.5, 0.125, 0.125),
        "ffn": (0.125, 1.0, 1.0, 1.0, 0.125, 0.125),
    },
    "llava_ov_7b": {
        "attention": (0.125, 0.75, 1.0, 1.0, 0.125, 0.125),
        "ffn": (0.125, 1.0, 1.0, 0.5, 0.125, 0.125),
    },
    "qwen3_vl_32b": {
        "attention": (0.125, 0.125, 0.875, 0.5, 1.0, 1.0, 0.125, 0.125),
        "ffn": (0.125, 0.5, 0.375, 0.875, 1.0, 1.0, 0.125, 0.125),
    },
}

CANONICAL_SCHEDULES: dict[str, ShareSchedule] = {
    model: make_schedule_from_bands(
        name=f"{model}_s050",
        model=model,
        band_sizes=DEFAULT_BAND_SIZES[model],
        attention_band_ratios=bands["attention"],
        ffn_band_ratios=bands["ffn"],
    )
    for model, bands in CANONICAL_BAND_SCHEDULES.items()
}

QWEN3_VL_8B_MULTIBUDGET_BANDS: dict[float, dict[str, tuple[float, ...]]] = {
    0.250: {
        "attention": (1.0, 1.0, 1.0, 1.0, 0.5, 0.125),
        "ffn": (1.0, 1.0, 1.0, 1.0, 0.25, 0.125),
    },
    0.375: {
        "attention": (1.0, 1.0, 1.0, 0.5, 0.125, 0.125),
        "ffn": (1.0, 1.0, 1.0, 0.5, 0.125, 0.125),
    },
    0.500: CANONICAL_BAND_SCHEDULES["qwen3_vl_8b"],
    0.625: {
        "attention": (0.125, 1.0, 0.875, 0.125, 0.125, 0.125),
        "ffn": (0.5, 0.75, 0.5, 0.125, 0.125, 0.125),
    },
}

QWEN3_VL_8B_MULTIBUDGET_SCHEDULES: dict[float, ShareSchedule] = {
    budget: make_schedule_from_bands(
        name=f"qwen3_vl_8b_s{int(round(budget * 1000)):03d}",
        model="qwen3_vl_8b",
        band_sizes=DEFAULT_BAND_SIZES["qwen3_vl_8b"],
        attention_band_ratios=bands["attention"],
        ffn_band_ratios=bands["ffn"],
    )
    for budget, bands in QWEN3_VL_8B_MULTIBUDGET_BANDS.items()
}


def get_schedule(
    model: str,
    sharing_level: float = DEFAULT_SHARING_LEVEL,
) -> ShareSchedule:
    if abs(sharing_level - 0.5) < 1e-6:
        if model not in CANONICAL_SCHEDULES:
            raise KeyError(f"No schedule")
        return CANONICAL_SCHEDULES[model]
    if model == "qwen3_vl_8b":
        for budget, sched in QWEN3_VL_8B_MULTIBUDGET_SCHEDULES.items():
            if abs(sharing_level - budget) < 1e-6:
                return sched
    raise KeyError(
        f"No built-in schedule for model={model!r}, sharing_level={sharing_level}"
    )

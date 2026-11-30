"""Torch-free configuration for opt-in length-head comparisons."""

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

LENGTH_HEAD_TYPES = ("sum_mean_duration", "gated_rate_integral")


@dataclass(frozen=True)
class RateIntegralConfig:
    """Physical units and bounded local rate correction for the integral head."""

    poly_stride: int = 6
    rate_beta: float = 0.25
    init_alpha: float = 0.83
    use_exit_bias: bool = False
    b_exit_max: float = 10.0
    s_local_clamp: tuple[float, float] = (4.0, 60.0)

    def __post_init__(self) -> None:
        if type(self.poly_stride) is not int or self.poly_stride < 1:
            raise ValueError("poly_stride must be a positive integer samples/frame")
        for name in ("rate_beta", "init_alpha", "b_exit_max"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.rate_beta < 1:
            raise ValueError("rate_beta must satisfy 0 <= beta < 1")
        if self.init_alpha <= 0 or self.b_exit_max <= 0:
            raise ValueError("init_alpha and b_exit_max must be positive")
        if type(self.use_exit_bias) is not bool:
            raise ValueError("use_exit_bias must be boolean")
        bounds = self.s_local_clamp
        if (
            not isinstance(bounds, (tuple, list))
            or len(bounds) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in bounds
            )
            or not 0 < bounds[0] < bounds[1]
        ):
            raise ValueError("s_local_clamp must contain finite 0 < min < max")
        object.__setattr__(self, "s_local_clamp", tuple(float(v) for v in bounds))


def validate_length_head_type(value: object) -> str:
    """Keep the historical MLP as the default and require an explicit new head."""
    if not isinstance(value, str) or value not in LENGTH_HEAD_TYPES:
        raise ValueError(f"length_head_type must be one of {LENGTH_HEAD_TYPES}")
    return value


def integral_head_options(values: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize checkpoint/YAML/CLI integral options without importing Torch."""
    defaults = asdict(RateIntegralConfig())
    return asdict(
        RateIntegralConfig(
            **{key: values.get(key, value) for key, value in defaults.items()}
        )
    )


def add_integral_head_arguments(parser: Any) -> None:
    """Add opt-in CLI settings; None lets YAML supply each individual default."""
    parser.add_argument("--length-head-type", choices=LENGTH_HEAD_TYPES)
    parser.add_argument("--poly-stride", type=int)
    parser.add_argument("--rate-beta", type=float)
    parser.add_argument("--init-alpha", type=float)
    parser.add_argument("--use-exit-bias", action="store_true", default=None)
    parser.add_argument(
        "--no-use-exit-bias", dest="use_exit_bias", action="store_false"
    )
    parser.add_argument("--b-exit-max", type=float)
    parser.add_argument("--s-local-clamp", nargs=2, type=float, metavar=("MIN", "MAX"))


def resolve_integral_options(args: Any, defaults: Any = None) -> dict[str, Any]:
    """Apply explicit command-line values over saved application defaults."""
    values = {"length_head_type": "sum_mean_duration", **asdict(RateIntegralConfig())}
    for name, value in values.items():
        requested = getattr(args, name, None)
        values[name] = (
            requested if requested is not None else getattr(defaults, name, value)
        )
    return {
        "length_head_type": validate_length_head_type(values["length_head_type"]),
        **integral_head_options(values),
    }


LENGTH_HEAD_MODES = ("mean", "sum", "duration_only", "mean_duration")
HEAD_TYPES = ("legacy", "tcn")
DEFAULT_TCN_LENGTH_SUM_SCALE = 0.001
TCN_LENGTH_FEATURES = ("sum", "sum_mean_duration")
DEFAULT_TCN_LENGTH_FEATURES = "sum_mean_duration"


def validate_tcn_length_features(value: object) -> str:
    """Select the TCN regression inputs while retaining historical sum mode."""
    if not isinstance(value, str) or value not in TCN_LENGTH_FEATURES:
        raise ValueError(f"tcn_length_features must be one of {TCN_LENGTH_FEATURES}")
    return value


def validate_tcn_length_sum_scale(value: object) -> float:
    """Require a fixed, finite, positive multiplier before the TCN length MLP."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("tcn_length_sum_scale must be finite and positive")
    return float(value)


def validate_head_type(value: object) -> str:
    """Select a head architecture; checkpoints without this setting remain legacy."""
    if not isinstance(value, str) or value not in HEAD_TYPES:
        raise ValueError(f"head_type must be one of {HEAD_TYPES}")
    return value


def validate_length_head_mode(value: object) -> str:
    """Validate the mode without changing the legacy mean-head default."""
    if not isinstance(value, str) or value not in LENGTH_HEAD_MODES:
        raise ValueError(f"length_head_mode must be one of {LENGTH_HEAD_MODES}")
    return value

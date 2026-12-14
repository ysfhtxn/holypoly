"""Validation MAE plateau handling for joint training."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

_OPTION_NAMES = (
    "early_stopping_patience",
    "lr_plateau_patience",
    "lr_plateau_factor",
    "lr_plateau_min_scale",
    "validation_min_delta_nt",
)


@dataclass
class ValidationControl:
    """Measure progress in nt and apply one scale to both optimizer groups."""

    early_stopping_patience: int = 0
    lr_plateau_patience: int = 0
    lr_plateau_factor: float = 0.5
    lr_plateau_min_scale: float = 0.01
    validation_min_delta_nt: float = 0.0
    best_mae_nt: float | None = None
    epochs_without_improvement: int = 0
    learning_rate_scale: float = 1.0

    def __post_init__(self) -> None:
        """Validate the policy and its serializable progress state."""
        if self.early_stopping_patience < 0 or self.lr_plateau_patience < 0:
            raise ValueError("validation patience values must be nonnegative")
        if not 0 < self.lr_plateau_factor < 1:
            raise ValueError("lr-plateau-factor must be between 0 and 1 (exclusive)")
        if not 0 < self.lr_plateau_min_scale <= 1:
            raise ValueError("lr-plateau-min-scale must be in (0, 1]")
        if (
            not math.isfinite(self.validation_min_delta_nt)
            or self.validation_min_delta_nt < 0
        ):
            raise ValueError("validation-min-delta-nt must be finite and nonnegative")
        if self.epochs_without_improvement < 0 or not 0 < self.learning_rate_scale <= 1:
            raise ValueError("invalid validation control checkpoint state")
        if self.best_mae_nt is not None and (
            not math.isfinite(self.best_mae_nt) or self.best_mae_nt < 0
        ):
            raise ValueError("invalid best MAE in validation control checkpoint")

    @classmethod
    def from_options(
        cls,
        options: Mapping[str, Any],
        *,
        saved: Mapping[str, Any] | None = None,
        reset_rates: bool = False,
    ) -> ValidationControl | None:
        """Inherit omitted settings and start a fresh streak on explicit changes."""
        previous = cls(**saved) if saved is not None else cls()
        overrides = {
            name: options[name]
            for name in _OPTION_NAMES
            if options.get(name) is not None
        }
        control = replace(previous, **overrides)
        if (
            saved is None
            and not control.early_stopping_patience
            and not control.lr_plateau_patience
        ):
            return None
        if reset_rates or control != previous:
            control.best_mae_nt = None
            control.epochs_without_improvement = 0
        if reset_rates:
            control.learning_rate_scale = 1.0
        return control

    def observe(self, mae_nt: float) -> bool:
        """Advance one completed validation epoch and return the stop decision."""
        if not (self.early_stopping_patience or self.lr_plateau_patience):
            return False
        if not math.isfinite(mae_nt) or mae_nt < 0:
            raise ValueError("validation length MAE must be finite and nonnegative")
        if (
            self.best_mae_nt is None
            or self.best_mae_nt - mae_nt > self.validation_min_delta_nt
        ):
            self.best_mae_nt = mae_nt
            self.epochs_without_improvement = 0
            return False

        self.epochs_without_improvement += 1
        waited = self.epochs_without_improvement
        if self.early_stopping_patience and waited >= self.early_stopping_patience:
            return True
        if self.lr_plateau_patience and waited % self.lr_plateau_patience == 0:
            self.learning_rate_scale = min(
                self.learning_rate_scale,
                max(
                    self.lr_plateau_min_scale,
                    self.learning_rate_scale * self.lr_plateau_factor,
                ),
            )
        return False

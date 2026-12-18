"""Small CPU estimator reused from the prior timing diagnostic.

Kept locally so this experiment remains runnable if the old directory is deleted.
The estimator family, Huber delta and ridge are unchanged; feature indices differ.
"""

from __future__ import annotations

import numpy as np

INPUT_NAMES = (
    "log_candidate_duration",
    "window_valid_count",
    "window_mean_q",
    "window_attempt_count",
    "reference_available",
    "log_generic_rate",
    "reference_log_rate_sd",
    "log_duration_ratio",
)


class RobustSpline:
    """Train-only additive linear splines with Huber IRLS and ridge regularization.

    Nine quantile knots per continuous log feature; quality/count/dispersion are linear.
    Parameters are fixed before validation, not tuned to select a winning model.
    This is a small tabular diagnostic, not the production neural length head.
    """

    def __init__(
        self, columns: tuple[int, ...], delta: float = 10, ridge: float = 0.01
    ):
        self.columns, self.delta, self.ridge = columns, delta, ridge

    def _expand(self, values: np.ndarray) -> np.ndarray:
        parts = []
        for index, knots in enumerate(self.knots):
            column = values[:, index]
            missing = ~np.isfinite(column)
            column = np.where(missing, self.medians[index], column)
            parts.extend([column[:, None], missing[:, None].astype(float)])
            if len(knots):
                parts.append(np.maximum(0, column[:, None] - knots[None, :]))
        return np.column_stack(parts)

    def fit(self, inputs: np.ndarray, targets: np.ndarray) -> RobustSpline:
        """Learn imputation, knots, scaling and coefficients from train rows."""
        values = inputs[:, self.columns]
        medians = []
        self.knots = []
        for index, feature in enumerate(self.columns):
            finite = values[np.isfinite(values[:, index]), index]
            if not len(finite):
                raise ValueError("no train observations for predictor")
            medians.append(float(np.median(finite)))
            self.knots.append(
                np.unique(np.quantile(finite, np.linspace(0.1, 0.9, 9)))
                if feature in (0, 5, 7)
                else np.array([])
            )
        self.medians = np.asarray(medians)
        expanded = self._expand(values)
        self.center, self.scale = expanded.mean(axis=0), expanded.std(axis=0)
        self.keep = self.scale > 1e-10
        self.scale = np.where(self.keep, self.scale, 1)
        design = np.column_stack(
            (
                np.ones(len(values)),
                ((expanded - self.center) / self.scale)[:, self.keep],
            )
        )
        coefficient = np.zeros(design.shape[1])
        coefficient[0] = np.median(targets)
        penalty = np.eye(design.shape[1]) * self.ridge * len(values)
        penalty[0, 0] = 0
        self.converged = False
        for self.iterations in range(1, 201):
            residual = design @ coefficient - targets
            weight = np.minimum(1, self.delta / np.maximum(np.abs(residual), 1e-12))
            updated = np.linalg.solve(
                design.T @ (design * weight[:, None]) + penalty,
                design.T @ (weight * targets),
            )
            change = np.max(np.abs(design @ (updated - coefficient)))
            coefficient = updated
            if change < 1e-5:
                self.converged = True
                break
        self.coefficient = coefficient
        return self

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """Use frozen train preprocessing; clamp only the lower bound at zero nt."""
        expanded = self._expand(inputs[:, self.columns])
        design = np.column_stack(
            (
                np.ones(len(inputs)),
                ((expanded - self.center) / self.scale)[:, self.keep],
            )
        )
        return np.maximum(0, design @ self.coefficient)

    def state(self) -> dict:
        """Return all small model/preprocessing parameters for reproducibility."""
        return {
            "features": [INPUT_NAMES[c] for c in self.columns],
            "columns": self.columns,
            "huber_delta_nt": self.delta,
            "ridge": self.ridge,
            "iterations": self.iterations,
            "converged": self.converged,
            "medians": self.medians.tolist(),
            "knots": [v.tolist() for v in self.knots],
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "keep": self.keep.tolist(),
            "coefficient": self.coefficient.tolist(),
        }


def metrics(prediction: np.ndarray, nominal: np.ndarray) -> dict:
    """Describe agreement to nominal weak labels; never claim read-level accuracy."""
    error = prediction - nominal
    absolute = np.abs(error)
    return {
        "n": len(nominal),
        "mean_absolute_nominal_deviation_nt": float(absolute.mean()),
        "median_absolute_nominal_deviation_nt": float(np.median(absolute)),
        "rmse_to_nominal_nt": float(np.sqrt(np.mean(error**2))),
        "bias_to_nominal_nt": float(error.mean()),
        "within_5nt_nominal_fraction": float(np.mean(absolute <= 5)),
        "within_10nt_nominal_fraction": float(np.mean(absolute <= 10)),
        "mean_prediction_nt": float(prediction.mean()),
    }

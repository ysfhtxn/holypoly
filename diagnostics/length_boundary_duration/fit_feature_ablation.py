"""Fit small robust spline regressions on train only; diagnose on validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from probe_head_windows import save_table, table

ROOT = Path(__file__).resolve().parent
INPUT_NAMES = (
    "log_candidate_duration",
    "log_adaptive_head_rate",
    "log_multi32_head_rate",
    "multi32_log_rate_sd",
    "multi32_count",
    "log_adaptive_duration_ratio",
    "log_multi32_duration_ratio",
)
MODEL_COLUMNS = {
    "A_duration": (0,),
    "B_duration_head": (0, 1, 2, 3, 4),
    "C_duration_head_ratio": (0, 1, 2, 3, 4, 5, 6),
    "control_head_only": (1, 2, 3, 4),
}
HEAD_FIELDS = (
    "adaptive_head_samples_per_base",
    "head32_median_samples_per_base",
    "head32_log_rate_sd",
    "head32_count",
)


def number(value) -> float:
    """Preserve missingness; do not assign construct-specific replacement rates."""
    return float(value) if value not in ("", None) else float("nan")


def input_matrix(rows: list[dict]) -> np.ndarray:
    """Build label/reference-blind predictors; recompute ratios from paired inputs."""
    output = []
    for row in rows:
        duration = number(row["candidate_samples"])
        adaptive = number(row["adaptive_head_samples_per_base"])
        multi = number(row["head32_median_samples_per_base"])
        if duration <= 0 or adaptive <= 0 or (np.isfinite(multi) and multi <= 0):
            raise ValueError("nonpositive timing predictor")
        output.append(
            [
                np.log1p(duration),
                np.log(adaptive),
                np.log(multi),
                number(row["head32_log_rate_sd"]),
                number(row["head32_count"]),
                np.log1p(duration / adaptive),
                np.log1p(duration / multi),
            ]
        )
    return np.asarray(output, dtype=float)


class RobustSpline:
    """Train-only additive linear splines with Huber IRLS and ridge regularization.

    Nine quantile knots per continuous log feature; count/dispersion are linear.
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
                if feature not in (3, 4)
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


def shuffle_heads_within_nominal(
    rows: list[dict], rng: np.random.Generator
) -> list[dict]:
    """Artificial control: keep group cues but break within-group read/head pairing.

    Nominal labels are used only for the control's strata, never for normal
    inference or imputation. Ratios must be recomputed after the joint shuffle.
    """
    result = [dict(row) for row in rows]
    for nominal in sorted({number(r["nominal_length_nt"]) for r in rows}):
        indices = [
            i for i, r in enumerate(rows) if number(r["nominal_length_nt"]) == nominal
        ]
        donors = rng.permutation(indices)
        for destination, donor in zip(indices, donors, strict=True):
            for field in HEAD_FIELDS:
                result[destination][field] = rows[donor][field]
    return result


def bootstrap_summary(
    predictions: dict[str, np.ndarray], nominal: np.ndarray, seed: int, replicates: int
) -> dict:
    """Pair models on the same stratified read resamples, not biological replicates."""
    names = list(predictions)
    errors = np.asarray([np.abs(predictions[name] - nominal) for name in names])
    strata = [np.flatnonzero(nominal == length) for length in sorted(set(nominal))]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(replicates):
        indices = np.concatenate(
            [rng.choice(group, size=len(group)) for group in strata]
        )
        samples.append(errors[:, indices].mean(axis=1))
    samples = np.asarray(samples)
    return {
        name: {
            "deviation_read_bootstrap_95ci_nt": np.quantile(
                samples[:, i], [0.025, 0.975]
            ).tolist(),
            "improvement_over_A_read_bootstrap_95ci_nt": np.quantile(
                samples[:, 0] - samples[:, i], [0.025, 0.975]
            ).tolist(),
        }
        for i, name in enumerate(names)
    }


def main() -> None:
    """Run three prespecified fits plus explicit confounding controls on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260923)
    args = parser.parse_args()
    output = args.audit_dir.resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        raise ValueError("outputs must remain inside diagnostics")
    rows = table(output / "features.tsv")
    if len({r["read_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate or cross-split read ID")
    if any(r["split"] not in ("train", "validation") for r in rows):
        raise ValueError("test is prohibited in this diagnostic")
    train = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]
    train_x, valid_x = input_matrix(train), input_matrix(validation)
    train_y = np.asarray([number(r["nominal_length_nt"]) for r in train])
    valid_y = np.asarray([number(r["nominal_length_nt"]) for r in validation])
    models, states, predictions, train_metrics, grouped = {}, {}, {}, {}, []
    for name, columns in MODEL_COLUMNS.items():
        model = RobustSpline(columns).fit(train_x, train_y)
        models[name], states[name] = model, model.state()
        predictions[name] = model.predict(valid_x)
        train_metrics[name] = metrics(model.predict(train_x), train_y)
        for length in sorted(set(valid_y)):
            mask = valid_y == length
            grouped.append(
                {
                    "model": name,
                    "nominal_length_nt": float(length),
                    **metrics(predictions[name][mask], valid_y[mask]),
                }
            )
    uncertainty = bootstrap_summary(predictions, valid_y, args.seed, 1000)
    rng = np.random.default_rng(args.seed + 1)
    permutation = []
    for repeat in range(50):
        shuffled = input_matrix(shuffle_heads_within_nominal(validation, rng))
        for name in ("B_duration_head", "C_duration_head_ratio"):
            prediction = models[name].predict(shuffled)
            permutation.append(
                {
                    "repeat": repeat,
                    "model": name,
                    "nominal_length_nt": "all",
                    **metrics(prediction, valid_y),
                }
            )
            for length in (0, 60, 80, 150):
                mask = valid_y == length
                permutation.append(
                    {
                        "repeat": repeat,
                        "model": name,
                        "nominal_length_nt": length,
                        **metrics(prediction[mask], valid_y[mask]),
                    }
                )
    prediction_rows = []
    for index, source in enumerate(validation):
        prediction_rows.append(
            {
                "read_id": source["read_id"],
                "split": "validation",
                "nominal_length_nt": float(valid_y[index]),
                **{name: float(values[index]) for name, values in predictions.items()},
            }
        )
    summary = {
        "schema": "timing-feature-ablation-v1",
        "seed": args.seed,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_used": False,
        "parameters_selected_on_validation": False,
        "estimator": "additive linear splines, train quantile knots, Huber IRLS, ridge",
        "huber_delta_nt": 10,
        "ridge": 0.01,
        "bootstrap_replicates": 1000,
        "within_nominal_shuffle_replicates": 50,
        "train_metrics": train_metrics,
        "validation_metrics": {
            name: {**metrics(value, valid_y), **uncertainty[name]}
            for name, value in predictions.items()
        },
        "model_states": states,
        "limitations": [
            "Nominal construct weak labels, not independently verified per-read truth.",
            "Validation already informed this diagnostic; not an untouched final test.",
            "Reference identity is excluded; timing/missingness may proxy construct.",
            "Within-group shuffle uses nominal strata only for an artificial control.",
            "Read bootstrap does not account for shared run or batch dependence.",
            "Known head extraction does not directly apply to arbitrary cDNA.",
            "Small tabular fits are not a production neural model comparison.",
        ],
    }
    save_table(output / "ablation_predictions.tsv", prediction_rows)
    save_table(output / "ablation_by_length.tsv", grouped)
    save_table(output / "within_nominal_shuffle.tsv", permutation)
    with (output / "ablation_summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "train_rows": len(train),
                "validation_rows": len(validation),
                "validation_metrics": summary["validation_metrics"],
            }
        )
    )


if __name__ == "__main__":
    main()

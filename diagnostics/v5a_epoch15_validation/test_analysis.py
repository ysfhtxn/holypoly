"""Synthetic tests. No real signals, model, manifest or GPU are used."""

import numpy as np
import pandas as pd
import pytest
from analysis import OUTCOMES, adjust, bins, fisher, fit, rho, wilson
from cohort import (
    EXTRA,
    FILE,
    FLAGS,
    ID,
    LABEL,
    NT,
    NUMERIC,
    PRED,
    TIER,
    frame_metrics,
    join,
    selected,
)


def test_proportions():
    """Check published toy 2x2 example and exact endpoints."""
    assert fisher(1, 10, 11, 14) == pytest.approx(0.00275945618522)
    assert fisher(0, 5, 0, 80) == 1
    assert wilson(0, 10) == pytest.approx([0, 0.2775328])
    assert wilson(10, 10) == pytest.approx([0.7224672, 1])
    p = [0.05, 0.12, 0.01, 0.045]
    np.testing.assert_allclose(adjust(p, "bh"), [1 / 15, 0.12, 0.04, 1 / 15])
    np.testing.assert_allclose(adjust(p, "holm"), [0.135, 0.135, 0.04, 0.135])


def test_bins_and_rank():
    """Do not split ties, mix zeros with positives or force undefined ranks."""
    x = pd.Series([0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    codes = bins(x)
    assert codes[0] == codes[1] < codes[2] == codes[4]
    assert rho(x, -x) == pytest.approx(-1.0)
    assert np.isnan(rho(x, x * 0))


def test_absorption():
    """Compare against a full dummy design including leverage in HC3."""
    rng = np.random.default_rng(834)
    n = 72
    df = pd.DataFrame(
        {NT: np.repeat([20, 80], n // 2), FILE: np.tile([0, 1, 2], n // 3)}
    )
    df["flag"] = rng.binomial(1, 0.3, n).astype(float)
    df.loc[::8, "flag"] = np.nan
    df["second"] = rng.random(n)
    df.loc[::8, "second"] = np.nan
    for name in OUTCOMES:
        df[name] = rng.normal(size=n) + 0.1 * df[NT] - 0.2 * df["flag"].fillna(0)
    cells = pd.get_dummies(pd.MultiIndex.from_frame(df[[NT, FILE]]).to_flat_index())
    x = np.column_stack(
        [df[["flag", "second"]].fillna(0), df.flag.isna(), cells]
    ).astype(float)
    y = df[list(OUTCOMES)].to_numpy()
    proj = np.linalg.inv(x.T @ x) @ x.T
    beta = proj @ y
    resid = (y - x @ beta) / (1 - np.diag(x @ proj))[:, None]
    errors = np.sqrt((proj**2) @ (resid**2))
    results = fit(df, ["flag", "second"])
    assert len(results) == 9
    for i, row in enumerate(results):
        assert row["coef"] == pytest.approx(beta[i // 3, i % 3])
        assert row["se_hc3"] == pytest.approx(errors[i // 3, i % 3])
    df["copy"] = df["flag"]
    with pytest.raises(ValueError, match="rank deficient"):
        fit(df, ["flag", "copy"])


def test_frames(tmp_path):
    """A split across the short final frame uses its actual width."""
    archive = tmp_path / "frames.npz"
    np.savez(archive, gate=[0.5, 1.0], rate=[1.0, 2.0], offsets=[0, 2])
    pred = pd.DataFrame(
        [
            dict(
                valid_frames=2,
                s_local=2,
                chunk_start_sample=100,
                chunk_end_sample=106,
                matching_spans="[[102,105]]",
                platform_coverage=0.5,
                regression_length_nt=5.0,
            )
        ]
    )
    model = {"head": {"poly_stride": 4, "s_local_clamp": [1, 3]}}
    frame = frame_metrics(pred, archive, model)
    assert frame.outside_nt.item() == pytest.approx(2.5)
    assert frame.weighted_rate.item() == pytest.approx(5 / 3)
    pred["matching_spans"] = "[[101,104],[103,105]]"
    with pytest.raises(ValueError, match="overlapping"):
        frame_metrics(pred, archive, model)


def test_cohort(tmp_path):
    """Keep failed predictions separate, preserve unknown risks, reject duplicates."""
    source = tmp_path / "audit.tsv"
    source.write_text("read_id\tsplit\na\tvalidation\nb\tvalidation\nc\ttrain\n")
    audit, sha = selected(source)
    assert list(audit.index) == ["a", "b"] and len(sha) == 64
    audit[NT] = ["0", "20"]
    audit[FILE] = "f"
    audit["label_source"] = LABEL
    audit["label_status"] = ["zero_nt", "poly_present"]
    audit["zero_control"] = ["hard_negative", ""]
    audit[TIER] = ["tier_2", "tier_3"]
    audit["status"] = "ok"
    audit["timing_failure_reason"] = ["", "no_window"]
    audit["level_supported"] = "True"
    for name in ["failure_reason", "risk_flags", "tier_reasons", "evidence_reason"]:
        audit[name] = ""
    quality = audit.copy()
    for key in [*NUMERIC, *FLAGS[:-1], *EXTRA]:
        quality[key] = ""
    quality["start_sample"] = "10"
    quality["end_sample"] = "20"
    quality["s_local"] = ["2", ""]
    quality["speed_reliability"] = ["stable", "missing"]
    quality["platform_count"] = ["1", "2"]
    fields = ["split", FILE, "label_source", "label_status"]
    pred = audit.loc[["a"], fields].assign(
        nominal_length_nt=0,
        training_length_nt=0,
        chunk_start_sample=10,
        chunk_end_sample=20,
        raw_signal_length=20,
        s_local=2.0,
        prediction_status="ok",
        shared_status="zero_nt",
        regression_length_nt=10.0,
    )
    result = join(audit, quality.iloc[::-1], pred)
    assert result.index.name == ID and result.move_anomaly.isna().all()
    assert result.loc["a", "within10"] == 1 and result.loc["a", PRED] == 10.0
    assert np.isnan(result.loc["b", "within10"]) and np.isnan(result.loc["b", PRED])
    assert result.loc["b", "prediction_failure_reason"] == "no_window"
    assert result.loc["b", "multiple_matches"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        join(audit, quality, pd.concat([pred, pred]))
    with pytest.raises(ValueError, match="prediction disagreement"):
        join(audit, quality, pred.assign(split="test"))


def test_resampling(monkeypatch):
    """Keep outcomes paired and reproduce the last partial bootstrap batch."""
    import analysis

    monkeypatch.setattr(analysis, "DRAWS", 107)
    x = pd.DataFrame(dict(abs_nt=[0, 15], within10=[1, 0], signed_nt=[0, -15]))
    first, second = [
        analysis.bootstrap_means(x, np.random.default_rng(218)) for _ in range(2)
    ]
    assert first.shape == (107, 3)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first[:, 0] + first[:, 2], 0)
    np.testing.assert_allclose(first[:, 0] / 15 + first[:, 1], 1)


def test_zero_controls():
    """Use strict cutoffs, keep missing predictions, count the actual intersection."""
    from analysis import FRAME, zeros

    x = pd.DataFrame(
        {
            NT: [0] * 6,
            "zero_control": ["hard_negative"] * 3
            + ["no_level_support"] * 2
            + ["review"],
            PRED: [5.0, 10.0, 11.0, 0.0, 20.0, np.nan],
            "wrong_status": [0.0, 1.0, 0.0, 0.0, 1.0, np.nan],
            "shared_status": [
                "zero_nt",
                "poly_present",
                "zero_nt",
                "zero_nt",
                "poly_present",
                None,
            ],
        }
    )
    for name in FRAME:
        x[name] = np.nan
    for limit in [1, 5, 10]:
        x[f"within{limit}"] = x[PRED] <= limit
    x["abs_nt"] = x["signed_nt"] = x[PRED]
    rows = {r["group"]: r for r in zeros(x)["zero"]}
    hard = rows["hard_negative"]
    assert (hard["above5"], hard["above10"], hard["wrong"]) == (2, 1, 1)
    assert hard["above10_and_wrong"] == 0
    assert rows["without_support"]["above10_and_wrong"] == 1
    assert rows["without_support"]["n"] == 2
    assert rows["all"]["missing"] == 1

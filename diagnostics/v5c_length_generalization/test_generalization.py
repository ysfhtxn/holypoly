"""Synthetic CPU checks for X, including upstream archive and CLI contracts."""

import json
import sys
from types import SimpleNamespace

import alpha_audit as alpha
import calibration_folds as folds
import ceiling_metrics as metrics
import ceiling_study as ix
import generalization_study as cli
import length_checks as checks
import numpy as np
import pandas as pd
import pytest
from cohort import FILE, LABEL, NT
from test_ceiling import CONFIG, CONTROLS, LOSS, fixture
from window_metrics import ID


def panel():
    """Construct a nontrivial reliability correction and a clean zero feature."""
    raw = fixture().query("model=='c2'").copy()
    raw["s_reliability"] = np.where(raw[NT].eq(150), 7.0, 5.5)
    df = alpha.derivatives(metrics.decompose(raw, CONFIG), LOSS)
    df["reliable_nt"] = df.predicted_nt * df.s_used / df.s_reliability
    df["train_median_max_nt"] = df.maximum_nt
    return df.set_index(ID)


def vectors(df):
    """Return one direction that perfectly separates both synthetic classes."""
    return np.column_stack((df[NT].eq(0).astype(float), np.ones(len(df))))


def test_options_and_paths(tmp_path, monkeypatch):
    """Require early inputs only for P0 and refuse invalid write targets."""
    base = ["study", "all", "--name", "demo", "--source", "previous"]
    for stage in (*cli.PRIORITIES, "all"):
        args = [base[0], stage, *base[2:]]
        if stage in ("p0", "all"):
            args += ["--early-source", "early"]
        monkeypatch.setattr(sys, "argv", args)
        assert not cli.options().run
    for bad in (
        [],
        ["--early-source", ".."],
        ["--name", "/bad"],
        ["--run", "--dry-run"],
        ["--ridge", "nan"],
        ["--ridge", "0"],
    ):
        extra = [] if not bad else ["--early-source", "early"]
        monkeypatch.setattr(sys, "argv", base + extra + bad)
        with pytest.raises(SystemExit):
            cli.options()
    with pytest.raises(ValueError, match="unsafe"):
        cli.destination(tmp_path, tmp_path, [tmp_path], "run")
    dest = cli.destination(tmp_path, tmp_path, [], "demo")
    dest.mkdir(parents=True)
    with pytest.raises(ValueError, match="existing"):
        cli.destination(tmp_path, tmp_path, [], "demo")


def test_disjoint_fits():
    """Perturb observations excluded by file or length without altering the fit."""
    df = panel()
    before, audit = folds.fit_predictions(df, ("p1", "p2", "p3"), 1, 10)
    for row in audit.itertuples():
        assert row.held_file not in json.loads(row.fit_files)
        if row.protocol == folds.STRICT:
            assert row.held_length_nt not in json.loads(row.fit_lengths)
    strict = before.query("protocol==@folds.STRICT")
    assert set(strict.index) == set(df.index[df[NT].gt(0)])
    changed = df.copy()
    held = df[FILE].eq("f1")
    same_length = df[NT].eq(150)
    changed.loc[held & ~same_length, NT] = 60
    changed.loc[~held & same_length, ["predicted_nt", "reliable_nt", "s_used"]] *= 7
    after, _ = folds.fit_predictions(changed, ("p3",), 1, 10)
    selected = df.index[held & same_length]
    assert strict.loc[selected].equals(
        after.query("protocol==@folds.STRICT").loc[selected]
    )
    assert (
        not before.query("protocol==@folds.LOFO")
        .loc[selected]
        .equals(after.query("protocol==@folds.LOFO").loc[selected])
    )
    calls = folds.early_zero(df, vectors(df))
    other = df.copy()
    other.loc[held, NT] = 20
    new = folds.early_zero(other, vectors(df))
    assert calls.loc[held, "score"].equals(new.loc[held, "score"])
    assert calls.loc[held, "threshold"].equals(new.loc[held, "threshold"])


def test_joint_calibration_refits_ratios():
    """A constant change in denominator is absorbed by the residual calibration."""
    df = panel()
    df["reliable_nt"] = 2 * df.predicted_nt
    pred, _ = folds.fit_predictions(df, ("p2", "p3"), 999, 10)
    for method in (*folds.BINS, *folds.RIDGE):
        assert np.allclose(pred["local_" + method], pred["reliable_" + method])
    assert np.allclose(pred.local_bin_signal, pred.local_bin_duration)


def test_gradient_and_long_arms(tmp_path):
    """Check absolute weights, original derivatives and each signed error term."""
    df = panel()
    df.loc[df[NT].eq(0), "d_loss_d_log_alpha"] *= 0.5
    checks.weight_scan(df, dict(zero_nt_length_weight=0.5), tmp_path)
    scan = pd.read_csv(tmp_path / "p4_summary.tsv", sep="\t").set_index("zero_weight")
    assert scan.loc[0.5, "net_sum"] == pytest.approx(df.d_loss_d_log_alpha.sum())
    assert scan.loc[0.0, "zero_sum"] == 0
    assert scan.loc[1, "zero_sum"] == 2 * scan.loc[0.5, "zero_sum"]
    long = df.index[df[NT].eq(150)]
    df.loc[long[0], "status"] = "failure"
    df.loc[long[1:3], ["ceiling_short", "gate_under"]] = [True, False]
    df.loc[long[1:3], "maximum_nt"] = 130
    df.loc[long[2], "train_median_max_nt"] = 135
    result = checks.breakdown(df)
    assert result.mechanism.iloc[:4].tolist() == [
        "failure",
        "speed_sensitive",
        "short_at_both_speeds",
        "gate_under",
    ]
    assert pd.isna(result.residual_nt.iloc[0])
    assert result.iloc[1].speed_nt == -40
    assert result.iloc[1].gate_nt == -28
    assert result.iloc[1].duration_nt == 20


def test_archive_pipeline(tmp_path):
    """Use IX's real writer, an interrupted early archive and a complete X receipt."""
    frame = alpha.derivatives(metrics.decompose(fixture(), CONFIG), LOSS)
    plan = dict(
        model_config=dict(CONFIG, use_exit_bias=False),
        loss=LOSS,
        coordinates="raw sample [start,end)",
        test_evaluated=False,
        label_source=LABEL,
        selected=frame[ID].nunique(),
        order=cli.fingerprint(frame[ID].unique()),
    )
    args = SimpleNamespace(
        smoke=False, min_cell=2, ridge=10, config=cli.HERE / "run.sh"
    )
    prev = SimpleNamespace(
        rows=frame,
        plan=plan,
        out=tmp_path / "ix",
        root=tmp_path,
        seed=42,
        controls={key: dict(cfg, rate_beta=0.0) for key, cfg in CONTROLS.items()},
        stages=cli.PRIORITIES,
        audit=pd.DataFrame({"abs_delta": [0.0]}),
        sources={cli.EARLY: "parent", "v5c_gate_readout": "same"},
    )
    ix.execute(prev, args)
    rc = cli.read_json(prev.out / "complete.json")
    meta = cli.read_json(prev.out / "plan.json")
    df = cli.source_rows(prev.out, rc, meta)
    early_root = tmp_path / "early"
    early_root.mkdir()
    cli.write_json(
        early_root / "plan.json",
        dict(
            stages=["p1", "p5"],
            options=dict(full_validation=True),
            smoke=False,
            training=False,
            test_evaluated=False,
            source_sha256="same",
            input_plan=plan,
            controls={key: dict(cfg, rate_beta=0.0) for key, cfg in CONTROLS.items()},
            natural_n=len(df),
            validation_n=len(df),
            natural_order=plan["order"],
        ),
    )
    np.savez(
        early_root / "early_features.npz",
        read_ids=df.index.to_numpy(dtype=str),
        transformer_1=vectors(df),
    )
    calls = folds.early_zero(df, vectors(df))
    path = early_root / "p1_reads.tsv"
    old = calls.rename(columns={"early_status": "status"}).assign(
        feature="transformer_1", quality_tier=df.quality_tier
    )
    old.to_csv(path, sep="\t")
    calls, _, early = cli.early_inputs(early_root, meta, df)
    assert not early["completed"]
    old["threshold"] += 1
    old.to_csv(path, sep="\t")
    with pytest.raises(ValueError, match="projection"):
        cli.early_inputs(early_root, meta, df)
    out = tmp_path / "new"
    job = SimpleNamespace(
        out=out,
        root=prev.out,
        receipt=cli.sha(prev.out / "complete.json"),
        early=early,
        rows=df,
        calls=calls,
        meta=meta,
        stages=cli.PRIORITIES,
    )
    cli.execute(job, args)
    receipt = cli.read_json(out / "complete.json")
    for name, digest in receipt["sha256"].items():
        assert cli.sha(out / name) == digest

    def read(name):
        """Load one synthetic result table."""
        return pd.read_csv(out / (name + ".tsv"), sep="\t")

    result = read("p0_reads").set_index(ID)
    assert len(result) == len(df)
    assert np.isnan(result.loc["toy0", "local_native"])
    assert result.loc["toy1", "local_native"] == 20
    assert result.loc["toy4", "local_native"] == 0
    assert read("p0_summary").query("cohort=='all'").failures.eq(1).all()
    for stage in ("p1", "p2", "p3"):
        pred = read(stage + "_reads")
        assert len(pred) == 2 * df[NT].gt(0).sum()
        assert not pred.duplicated([ID, "protocol"]).any()
        assert pred[NT].gt(0).all()
    assert read("p5_summary").n.sum() == df[NT].eq(150).sum()
    with pytest.raises(FileExistsError):
        cli.execute(job, args)
    (prev.out / "p2_reads.tsv").write_text("bad")
    with pytest.raises(ValueError, match="changed result"):
        cli.source_rows(prev.out, rc, meta)

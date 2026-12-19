"""Synthetic validation of gating, status, sampling and external output guards."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from cohort import (
    FILE,
    FLAGS,
    LABEL,
    NT,
    cases,
    local_files,
    local_roots,
    output_path,
    relocated,
    sha,
    shortlist,
)
from measures import check_prediction, measure, outputs, reference_frames
from run import DIRECTORIES

from holypoly.core.config import ConfigError

HEAD = dict(use_exit_bias=False, rate_beta=0.25, poly_stride=6, s_local_clamp=[4, 60])


def sample():
    """Two reads, partial last frame, speed clamp and a failure state."""
    df = pd.DataFrame(
        {
            NT: [0, 20],
            FILE: ["f", "f"],
            "label_source": LABEL,
            "split": "validation",
            "label_status": ["zero_nt", "poly_present"],
            "s_local": [2.0, 12.0],
            "valid_frames": [2, 1],
            "chunk_start_sample": [0, 10],
            "chunk_end_sample": [8, 16],
            "matching_spans": ["[]", "[[10,15]]"],
            "A3": [1.875, 0.1875],
            "A3_status": ["zero_nt", "failure"],
            **{k: [1.0, np.nan] for k in FLAGS},
        },
        index=pd.Index(["left", "right"], name="read_id"),
    )
    arrays = dict(
        gate=np.array([0.0, 1.0, 0.5]),
        rate=np.array([1.0, 1.25, 0.75]),
        offsets=np.array([0, 2, 3]),
        location_logits=np.array([[1.0, 3.0, 0.0], [0.0, 1.0, 3.0]]),
        length_logits=np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 4.0]]),
        estimate=df.A3.to_numpy(),
        read_id=df.index.to_numpy(),
    )
    return df, arrays


def test_independent_forward_tolerance():
    """A small floating-point difference must not change any threshold assignment."""
    nominal = np.array([40.0])
    check_prediction(np.array([25.0]), np.array([25.002]), nominal, 10.0)
    for old, new in [(25, 25.011), (30, 29.999), (10, 10.001), (50, 50.001)]:
        with pytest.raises(ValueError):
            check_prediction(np.array([old]), np.array([new]), nominal, 10.0)


def test_integral_and_status():
    """D+G+R is exact, status is determined by the average of two logit vectors."""
    df, arrays = sample()
    rows = measure(df, "A3", arrays, HEAD, 1.0, 10, 0.01)
    np.testing.assert_allclose(rows.D_nt, [3, 0.5])
    np.testing.assert_allclose(rows.G_nt, [-1.5, -0.25])
    np.testing.assert_allclose(rows.R_nt, [0.375, -0.0625])
    assert rows.gate_middle.tolist() == [0.0, 1.0]
    assert rows.gate_low.tolist() == rows.gate_high.tolist() == [0.5, 0]
    assert rows.rate_high.tolist() == [0.5, 0.0]
    assert rows.rate_low.tolist() == [0.0, 1.0]
    assert rows.heads_disagree.tolist() == [True, False]
    assert rows.status_failure.tolist() == [False, True]
    np.testing.assert_allclose(rows.filter(regex="^prob_").sum(axis=1), 1.0)


@pytest.mark.parametrize(
    "key,wrong",
    [
        ("rate", [1.0, np.nan, 1.0]),
        ("gate", [0.0, 1.0, 2.0]),
        ("estimate", [1.0, 1.0]),
        ("offsets", [0, 1, 3]),
        ("read_id", ["right", "left"]),
    ],
)
def test_corruption(key, wrong):
    """Bad masks, invalid values, ID drift or wrong length must stop replay."""
    df, arrays = sample()
    arrays[key] = np.asarray(wrong)
    with pytest.raises(ValueError):
        measure(df, "A3", arrays, HEAD, 1.0, 10, 0.01)


def test_cases():
    """Strict >10 threshold, stable matching and unique pages across overlaps."""
    df = pd.DataFrame(
        {
            NT: [0, 0, 40, 40, 40, 40, 100],
            FILE: ["a"] * 5 + ["b", "a"],
            "A3": [11, 10, 40, 40, 40, 40, 100],
            "A3_status": "zero_nt",
            "C2": [11, 11, 40, 40, 40, 40, 60],
            "C3": [10, 10, 10, 42, 41, 41, 60],
            "s_local": [12, 12, 12, 14, 12.2, 12, 11],
        },
        index=list("abcdefg"),
    )
    masks = cases(df, 10)
    assert masks.sum().tolist() == [1, 2, 1, 3, 1]
    review = shortlist(df, masks, 7, unit=1)
    assert review.index.is_unique and review.loc["c", "paired_id"] == "e"
    assert review.loc["e", "paired_id"] == "c"
    pd.testing.assert_frame_equal(review, shortlist(df, masks, 7, unit=1))


def test_tables_and_archive(tmp_path):
    """Missing logits stay unknown and every risk column retains both reads."""
    df, arrays = sample()
    for k in ["C2", "C3", "E15"]:
        df[k] = df.A3
        df[k + "_status"] = df.A3_status
    path = tmp_path / "old.npz"
    np.savez(path, **{k: arrays[k] for k in ["gate", "rate", "offsets"]})
    subset = reference_frames(path, [1], df.iloc[1:], 1.0)
    assert subset["gate"].tolist() == [0.5]
    frames = {
        tag: measure(df, tag, arrays, HEAD, 1.0, 10, 0.01)
        for tag in ("A3", "C2", "C3", "E15")
    }
    for name in DIRECTORIES:
        (tmp_path / name).mkdir()
    masks = cases(df, 10)
    outputs(tmp_path, df, masks, df[[NT]].rename(columns={NT: "page"}), frames)
    risk = pd.read_csv(tmp_path / "06_quality_association/by_flag.tsv", sep="\t")
    assert risk.n.sum() == 8 * len(FLAGS) and "unknown" in risk.value.to_list()
    status = pd.read_csv(tmp_path / "05_status_conflict/counts.tsv", sep="\t")
    assert (
        status.n.sum() == 8
        and status[status.model == "E15"].heads_disagree.isna().all()
    )


def test_new_directory(tmp_path):
    """Reject path traversal, POD5 output, symlink redirects and overwrite."""
    work = tmp_path / "work"
    raw = tmp_path / "raw"
    raw.mkdir()
    results = work / "results"
    args = (work, tmp_path / "data", raw, results)
    path = output_path(*args, "new")
    path.mkdir(parents=True)
    for name in ["new", "../raw"]:
        with pytest.raises(ValueError):
            output_path(*args, name)
    (results / "link").symlink_to(raw, target_is_directory=True)
    with pytest.raises(ValueError):
        output_path(work, tmp_path / "data", raw, results / "link", "new")


def test_local_config_override(tmp_path, monkeypatch):
    """Show the missing setting and allow environment overrides on a new host."""
    config = tmp_path / "local.yaml"
    config.write_text(f"paths:\n  work_root: {tmp_path}/absent\n")
    monkeypatch.delenv("HOLYPOLY_WORK_ROOT", raising=False)
    monkeypatch.delenv("HOLYPOLY_DATA_ROOT", raising=False)
    with pytest.raises(ConfigError, match="HOLYPOLY_WORK_ROOT"):
        local_roots(config)
    for key in ("work", "data"):
        (tmp_path / key).mkdir()
        monkeypatch.setenv(f"HOLYPOLY_{key.upper()}_ROOT", str(tmp_path / key))
        if key == "work":
            with pytest.raises(ConfigError, match="HOLYPOLY_DATA_ROOT"):
                local_roots(config)
    assert local_roots(config)[1:] == (tmp_path / "work", tmp_path / "data")


def test_relocated_files(tmp_path):
    """Preserve relative layout, without rewriting provenance or following escapes."""
    previous, work = tmp_path / "absent", tmp_path / "current"
    summary = dict(result_dir=previous / "results/training_evaluation/A", run_id="A")
    files = dict(
        length_manifest="metadata/manifest.tsv",
        model_config="models/v5/config.toml",
        bonito_weights="models/v5/weights",
    )
    for name in files.values():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    meta = dict(
        files={key: str(previous / v) for key, v in files.items()},
        joint_config={"model_dir": str(previous / "models/v5")},
    )
    mapped = local_files(meta, summary, work, tmp_path / "data")
    for key, name in files.items():
        assert Path(mapped["files"][key]) == work / name
        assert Path(meta["files"][key]) == previous / name
    with pytest.raises(ValueError, match="outside"):
        relocated(previous / "../other", previous, work)
    with pytest.raises(ValueError, match="missing local input"):
        relocated(previous / "missing", previous, work)
    outside = tmp_path / "outside"
    outside.touch()
    (work / "escape").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        relocated(previous / "escape", previous, work)


def test_moved_pod5_manifest(tmp_path):
    """Only the in-memory POD5 path changes, keeping the original manifest hash."""
    from frames import records_for

    old, current = tmp_path / "old", tmp_path / "new"
    current.mkdir()
    (current / "file.pod5").touch()
    schema = "construct-nominal-head-poly-v4"
    row = dict(
        read_id="synthetic",
        pod5_path=str(old / "file.pod5"),
        pod5_file_id="file",
        split="validation",
        orientation="forward",
        raw_signal_length=24,
        chunk_start_sample=12,
        chunk_end_sample=24,
        head_excluded=True,
        model_input_samples=12,
        head_boundary_sample=12,
        poly_type="none",
        training_length_nt=0,
        nominal_length_nt=0,
        label_source=LABEL,
        label_status="zero_nt",
        manifest_version=schema,
        s_local=10,
        supervision_mode="length_only",
        flank_source="none",
        flank_status="none",
        selection_reason="synthetic",
    )
    manifest = tmp_path / "manifest.tsv"
    df = pd.DataFrame([row])
    df.to_csv(manifest, sep="\t", index=False)
    digest = sha(manifest)
    meta = dict(
        files={"length_manifest": manifest},
        sha256={"length_manifest": digest},
        manifest_schema=schema,
    )
    records = records_for(df.set_index("read_id"), meta, current, old)
    assert records[0].pod5_path == current / "file.pod5"
    assert sha(manifest) == digest

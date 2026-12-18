"""Synthetic checks for sampling, quality flags, evidence, and leakage safeguards."""

from array import array

import analyze
import audit
import numpy as np
import pysam
import pytest


def manifest_rows():
    """Create positive A/T and separate zero orientations, including unused test."""
    return [
        {
            "read_id": f"{length}-{orientation}-{split}-{i}",
            "split": split,
            "nominal_length_nt": str(length),
            "orientation": orientation,
            "poly_type": "none"
            if length == 0
            else ("polyA" if orientation == "forward" else "polyT"),
        }
        for length in (0, 20)
        for orientation in ("forward", "reverse")
        for split in ("train", "validation", "test")
        for i in range(30)
    ]


def test_sampling_separates_types_zero_orientations_and_preserves_splits():
    rows = manifest_rows()
    selected = audit.sample_rows(rows, 20, 17)
    assert len(selected) == 80
    assert {row["split"] for row in selected} == {"train", "validation"}
    assert len({row["read_id"] for row in selected}) == 80
    assert selected == audit.sample_rows(list(reversed(rows)), 20, 17)
    assert selected != audit.sample_rows(rows, 20, 18)
    assert {audit.stratum(row) for row in selected} == {
        "0:zero_nt:forward",
        "0:zero_nt:reverse",
        "20:polyA",
        "20:polyT",
    }
    with pytest.raises(ValueError, match="duplicate"):
        audit.sample_rows(rows + [rows[0]], 20, 17)
    with pytest.raises(ValueError, match="even"):
        audit.sample_rows(rows, 19, 17)


def test_low_variance_poly_is_not_rejected():
    adc = np.full(256, 100, dtype=np.int16)
    values, spans = audit.signal_metrics(adc, adc.astype(float), 0, 256, audit.DEFAULTS)
    assert values["signal_flags"] == ""
    assert values["low_variance_rejected"] is False
    assert spans == []


def test_jumps_drift_and_adc_numeric_limits_are_recorded():
    adc = np.zeros(200, dtype=np.int16)
    signal = np.zeros(200)
    signal[100] = 100
    values, spans = audit.signal_metrics(adc, signal, 0, 200, audit.DEFAULTS)
    assert values["adjacent_jump_count"] == 2
    assert "frequent_large_jumps" in values["signal_flags"]
    assert all(span["biological_identity"] == "unknown" for span in spans)
    adc[0] = np.iinfo(np.int16).max
    values, _ = audit.signal_metrics(
        adc, np.linspace(50, 150, 200), 0, 200, audit.DEFAULTS
    )
    assert "adc_numeric_limit_samples" in values["signal_flags"]
    assert "large_end_to_end_level_difference" in values["signal_flags"]


def test_invalid_and_nonfinite_signal_fail_explicitly():
    with pytest.raises(ValueError, match="coordinates"):
        audit.signal_metrics(
            np.zeros(10, dtype=np.int16), np.zeros(10), 1, 11, audit.DEFAULTS
        )
    with pytest.raises(ValueError, match="nonfinite"):
        audit.signal_metrics(
            np.zeros(10, dtype=np.int16), np.full(10, np.nan), 0, 10, audit.DEFAULTS
        )


@pytest.mark.parametrize(
    "reverse,primary_reverse,expected",
    [(False, False, (20, 70)), (True, False, (30, 80)), (True, True, (20, 70))],
)
def test_supplementary_hardclip_projection(reverse, primary_reverse, expected):
    assert (
        audit.supplementary_span(
            [(5, 20), (0, 50), (4, 30)], reverse, primary_reverse, 100
        )
        == expected
    )
    assert (
        audit.supplementary_span([(5, 20), (0, 50)], reverse, primary_reverse, 100)
        is None
    )


def synthetic_record(tail="AA"):
    head = "GCTCGTAGCCTGACTCGATCGTCC"
    header = pysam.AlignmentHeader.from_references(["1_150A"], [len(head)])
    record = pysam.AlignedSegment(header)
    record.query_name = "synthetic"
    record.query_sequence = head + tail
    record.reference_id = 0
    record.reference_start = 0
    record.cigar = [(0, len(head)), (4, len(tail))]
    record.mapping_quality = 60
    record.set_tag("mv", array("b", [6] + [1, 0] * record.query_length))
    record.set_tag("ts", 0)
    record.set_tag("ns", record.query_length * 12)
    source = {
        "reference_name": "1_150A",
        "orientation": "forward",
        "head_boundary_sample": str(len(head) * 12),
        "raw_signal_length": str(record.query_length * 12 + 2),
        "nominal_length_nt": "150",
    }
    return head, record, source


def test_called_lengths_never_become_independent_truth_or_modify_source():
    head, record, source = synthetic_record()
    before = source.copy()
    result = audit.bam_evidence(record, source, {"1_150A": head}, audit.DEFAULTS)
    assert result["observed_sequence_length_nt"] == 2
    assert result["called_nominal_discordance"] is True
    assert result["independent_length_status"] == "not_available"
    assert result["head_boundary_delta_samples"] == 0
    assert source == before


def test_non_poly_suffix_is_expected_for_zero_not_automatically_a_bad_label():
    head, record, source = synthetic_record("CGT" * 20)
    source["nominal_length_nt"] = "0"
    result = audit.bam_evidence(record, source, {"1_150A": head}, audit.DEFAULTS)
    assert "mostly_non_target" not in result["evidence_flags"]


def test_regression_never_fits_evaluation_targets():
    train = [{"x": str(i), "nominal_length_nt": str(i * 2)} for i in range(10)]
    evaluation = [
        {"x": "2", "nominal_length_nt": "4"},
        {"x": "7", "nominal_length_nt": "14"},
    ]
    first, configuration = analyze.regression(train, evaluation, ["x"])
    evaluation[0]["nominal_length_nt"] = "10000"
    second, _ = analyze.regression(train, evaluation, ["x"])
    np.testing.assert_array_equal(first, second)
    assert configuration["train_means"] == [4.5]


def test_baseline_cross_cohort_excludes_all_training_ids():
    rows = []
    for split in ("train", "validation"):
        for i in range(4):
            rows.append(
                {
                    "cohort": "main",
                    "read_id": f"{split}-{i}",
                    "split": split,
                    "nominal_length_nt": str(i * 20),
                    "chunk_start_sample": "0",
                    "chunk_end_sample": str(i * 10 + 100),
                    "pod5_file_id": "synthetic",
                }
            )
    rows.append({**rows[0], "cohort": "other", "split": "validation"})
    rows.append({**rows[-2], "cohort": "other", "split": "validation"})
    results, _, _ = analyze.baseline_comparison(rows, [], "main")
    other = [row for row in results if row["evaluation_cohort"] == "other"]
    assert all(row["n"] == 1 and row["excluded_train_overlap"] == 1 for row in other)


def test_review_requires_attribution_and_does_not_promote_clean_to_credible():
    row = {
        **manifest_rows()[0],
        "cohort": "synthetic",
        "audit_key": "r0001",
        "automatic_assessment": "无法判断",
    }
    annotation = {"audit_key": "r0001", "review_verdict": "", "reviewer": ""}
    result = analyze.review_counts([row], [annotation])[0]
    assert result["credible"] == 0 and result["undetermined"] == 1
    annotation["review_verdict"] = "可信"
    with pytest.raises(ValueError, match="reviewer"):
        analyze.review_counts([row], [annotation])


def test_synthetic_end_to_end_preflight_extraction_and_report(tmp_path, monkeypatch):
    """Exercise public entry points with tiny real BAM and synthetic signal only."""
    import json
    from types import SimpleNamespace

    import pod5

    data, work, experiment = (tmp_path / name for name in ("data", "work", "audit"))
    for path in (data, work, experiment):
        path.mkdir()
    monkeypatch.setattr(audit, "ROOT", experiment)
    monkeypatch.setattr(analyze, "ROOT", experiment)
    monkeypatch.setattr(
        audit,
        "load_config",
        lambda _: SimpleNamespace(
            paths=SimpleNamespace(data_root=data, work_root=work)
        ),
    )
    head, record, source = synthetic_record("A" * 20)
    (data / "heads.fa").write_text(">1_150A\n" + head + "\n")
    pod5_path = data / "synthetic.pod5"
    pod5_path.touch()
    bam_path = data / "synthetic.bam"
    rows = []
    with pysam.AlignmentFile(bam_path, "wb", header=record.header) as bam:
        for i in range(6):
            record.query_name = f"synthetic-{i}"
            bam.write(record)
            rows.append(
                {
                    **source,
                    "read_id": record.query_name,
                    "pod5_path": str(pod5_path),
                    "bam_path": str(bam_path),
                    "pod5_file_id": "synthetic",
                    "poly_type": "polyA",
                    "split": "train" if i < 3 else "validation",
                    "chunk_start_sample": source["head_boundary_sample"],
                    "chunk_end_sample": source["raw_signal_length"],
                }
            )
    manifest = work / "manifest.tsv"
    audit.write_table(manifest, rows)
    before = bam_path.read_bytes(), manifest.read_bytes()
    calls = []

    class Reader:
        """Synthetic in-memory counts and calibrated ADC, without real POD5."""

        def __init__(self, path):
            assert path == pod5_path

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def reads(self, *, selection, missing_ok):
            calls.extend(selection)
            return [
                SimpleNamespace(
                    signal=np.full(
                        int(source["raw_signal_length"]), 100, dtype=np.int16
                    ),
                    calibration=SimpleNamespace(offset=0, scale=1),
                    run_info=SimpleNamespace(
                        sample_rate=5000,
                        acquisition_id="synthetic",
                        protocol_run_id="synthetic",
                    ),
                    pore=SimpleNamespace(channel=1),
                )
            ]

    monkeypatch.setattr(pod5, "Reader", Reader)
    run_dir = experiment / "outputs/run"
    args = audit.parser().parse_args(
        [
            "--cohort",
            "synthetic",
            str(manifest),
            "--reference",
            "heads.fa",
            "--output-dir",
            str(run_dir),
        ]
    )
    plan = audit.run(args)
    assert not run_dir.exists() and calls == []
    assert plan["selected_rows"] == 6
    args.run = True
    summary = audit.run(args)
    assert summary["signal_status"] == {"ok": 6}
    assert len(calls) == 6
    monkeypatch.setattr(
        "sys.argv",
        [
            "analyze.py",
            "--run-dir",
            str(run_dir),
            "--primary-cohort",
            "synthetic",
            "--no-gallery",
        ],
    )
    analyze.main()
    assert (run_dir / "analysis/REPORT.md").is_file()
    assert (
        json.loads((run_dir / "analysis/summary.json").read_text())["manually_reviewed"]
        == 0
    )
    assert before == (bam_path.read_bytes(), manifest.read_bytes())
    args.output_dir = data / "forbidden"
    with pytest.raises(ValueError, match="new named"):
        audit.prepare_plan(args)

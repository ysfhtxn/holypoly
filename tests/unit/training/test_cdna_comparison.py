"""Synthetic unlabeled comparison tests: cohorts, missing states and plotting."""

import csv
import json
import sys
from pathlib import Path
from runpy import run_path

import pytest

from holypoly.evaluation.cdna import cohort_summary, read_holypoly
from holypoly.evaluation.fixed_len import normalize_dorado

PLOT_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/compare_cdna_tools.py"


def test_cohort_intersection_retains_native_zero_and_tool_only_reads():
    holo = {
        "shared-positive": normalize_dorado(20, None),
        "shared-zero": normalize_dorado(5, None),
        "holo-only": normalize_dorado(40, None),
    }
    dorado = {
        "shared-positive": normalize_dorado(22, None),
        "shared-zero": normalize_dorado(0, None),
        "dorado-only": normalize_dorado(30, None),
    }
    summary = cohort_summary(holo, dorado)
    assert summary["common_reads"] == 2
    assert summary["common_positive_reads"] == 1
    assert summary["holypoly_only_reads"] == summary["dorado_only_reads"] == 1
    assert summary["tools"]["Dorado"]["common_status_counts"] == {
        "positive_length": 1,
        "zero_output": 1,
    }
    assert summary["tools"]["Dorado"]["all_primary_reads"] == 3
    with pytest.raises(ValueError, match="no common"):
        cohort_summary({"a": holo["holo-only"]}, {"b": dorado["dorado-only"]})


def test_read_holypoly_rejects_duplicates_and_preserves_missing(tmp_path):
    source = tmp_path / "holo.tsv"
    source.write_text(
        "read_id\tstatus\tpoly_type\tpredicted_length_nt\n"
        "synthetic-a\tno_candidate\t\t\n"
        "synthetic-b\tcandidate_predicted\tpolyA\t20\n"
    )
    rows = read_holypoly(source)
    assert rows["synthetic-a"]["positive_length_nt"] is None
    assert rows["synthetic-b"]["positive_length_nt"] == 20
    with source.open("a") as stream:
        stream.write("synthetic-b\tno_candidate\t\t\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_holypoly(source)


@pytest.mark.parametrize("positive", [False, True])
def test_render_single_and_joint_distributions(tmp_path, positive):
    holo = {
        "one": normalize_dorado(20 if positive else 0, None),
        "two": normalize_dorado(None, None),
    }
    dorado = {
        "one": normalize_dorado(22 if positive else 0, None),
        "two": normalize_dorado(0, None),
    }
    summary = cohort_summary(holo, dorado)
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "holypoly_lengths.tsv").write_text(
        "read_id\tpositive_length_nt\n" + ("one\t20\n" if positive else "")
    )
    with (tmp_path / "common_read_comparison.tsv").open("w") as stream:
        fields = ["read_id", "Holypoly_positive_length_nt", "Dorado_positive_length_nt"]
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerow(
            {
                "read_id": "one",
                "Holypoly_positive_length_nt": 20 if positive else "",
                "Dorado_positive_length_nt": 22 if positive else "",
            }
        )
        writer.writerow({"read_id": "two"})
    render = run_path(str(PLOT_SCRIPT))["render"]
    render(tmp_path, "synthetic", 5)
    qa = json.loads((tmp_path / "plot_qa.json").read_text())
    assert qa["common_reads"] == 2
    assert not qa["zero_imputation"]
    assert not qa["accuracy_or_recall_computed"]
    for stem in ("holypoly_polya_distribution", "holypoly_dorado_polya_comparison"):
        for suffix in ("png", "pdf", "svg"):
            assert (tmp_path / f"{stem}.{suffix}").stat().st_size


def test_plot_reuses_dorado_results_tsv(tmp_path, monkeypatch):
    """The CPU plotting entry point accepts saved native lengths and statuses."""
    work, raw = tmp_path / "work", tmp_path / "raw"
    work.mkdir()
    raw.mkdir()
    config = tmp_path / "config.yaml"
    config.write_text(f"paths:\n  work_root: {work}\n  data_root: {raw}\n")
    holo = work / "predictions.tsv"
    holo.write_text(
        "read_id\tstatus\tpoly_type\tpredicted_length_nt\n"
        "positive\tcandidate_predicted\tpolyA\t20\n"
        "zero\tno_candidate\t\t\n"
        "no-estimate\tinput_failure\tpolyA\t\n"
        "holo-only\tno_candidate\t\t\n"
    )
    (work / "summary.json").write_text('{"selected_primary_bam_reads": 4}')
    dorado = work / "dorado_results.tsv"
    dorado.write_text(
        "read_id\tnative_status\tstatus_category\treported_length_nt\t"
        "positive_length_nt\tnative_pa_has_interval\tfailure_reason\n"
        "positive\tpt_positive\tpositive_length\t22\t22\tTrue\t\n"
        "zero\tpt_zero_without_interval\tzero_output\t0\t\tFalse\t\n"
        "no-estimate\tpt_negative\terror_or_missing\t-1\t\tFalse\tpt_negative\n"
        "dorado-only\tpt_positive\tpositive_length\t44\t44\tFalse\t\n"
    )
    output = work / "comparison"
    monkeypatch.delenv("HOLYPOLY_WORK_ROOT", raising=False)
    monkeypatch.delenv("HOLYPOLY_DATA_ROOT", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(PLOT_SCRIPT),
            "--config",
            str(config),
            "--holypoly",
            str(holo),
            "--dorado-tsv",
            str(dorado),
            "--output",
            str(output),
        ],
    )
    run_path(str(PLOT_SCRIPT), run_name="__main__")
    summary = json.loads((output / "summary.json").read_text())
    assert summary["common_reads"] == 3
    assert summary["common_positive_reads"] == 1
    assert summary["holypoly_only_reads"] == summary["dorado_only_reads"] == 1
    assert summary["tools"]["Dorado"]["common_status_counts"] == {
        "positive_length": 1,
        "zero_output": 1,
        "error_or_missing": 1,
    }
    with (output / "common_read_comparison.tsv").open() as stream:
        rows = {r["read_id"]: r for r in csv.DictReader(stream, delimiter="\t")}
    assert rows["zero"]["Dorado_reported_length_nt"] == "0"
    assert rows["zero"]["Dorado_positive_length_nt"] == ""
    assert rows["no-estimate"]["Dorado_reported_length_nt"] == "-1"
    for suffix in ("png", "pdf", "svg"):
        assert (output / f"holypoly_dorado_polya_comparison.{suffix}").stat().st_size

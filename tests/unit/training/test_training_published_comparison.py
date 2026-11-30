"""Synthetic audits for replacing Holypoly while preserving reference cohorts."""

import csv
from pathlib import Path
from runpy import run_path

import pytest

_script = Path(__file__).resolve().parents[3] / "scripts/compare_training_published.py"
_functions = run_path(str(_script))


def write_predictions(path: Path, rows: list[dict]) -> None:
    """Write small synthetic predictions with the evaluation column meanings."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def predictions() -> list[dict]:
    """Include a valid negative, a status zero, a positive and an input failure."""
    return [
        {
            "read_id": name,
            "split": "test",
            "nominal_length_nt": nominal,
            "poly_type": "polyA" if nominal else "none",
            "label_status": "poly_present" if nominal else "zero_nt",
            "label_source": "synthetic_construct_nominal",
            "regression_length_nt": raw,
            "decoded_length_nt": decoded,
            "prediction_status": status,
            "length_head_status": head_status,
        }
        for name, nominal, raw, decoded, status, head_status in (
            ("zero", 0, "0", "0", "ok", "zero_nt"),
            ("status-zero", 20, "17", "0", "ok", "zero_nt"),
            ("positive", 20, "22", "22", "ok", "poly_present"),
            ("input-failure", 20, "", "", "input_failure", ""),
            ("status-failure", 20, "18", "", "ok", "failure"),
        )
    ]


def test_raw_and_decoded_views_keep_full_denominator_and_distinct_zeros(tmp_path):
    path = tmp_path / "predictions.tsv"
    write_predictions(path, predictions())
    normalize = _functions["normalize_predictions"]
    raw, raw_counts = normalize(path, "regression_length_nt")
    decoded, decoded_counts = normalize(path, "decoded_length_nt")
    assert len(raw) == len(decoded) == 5
    assert raw_counts[0]["zero_output"] == decoded_counts[0]["zero_output"] == 1
    assert raw_counts[1]["total_reads"] == decoded_counts[1]["total_reads"] == 4
    assert raw_counts[1]["positive_length"] == 3
    assert decoded_counts[1]["positive_length"] == 1
    assert decoded_counts[1]["zero_output"] == 1
    assert decoded_counts[1]["status_failure"] == 1
    assert decoded_counts[1]["prediction_failure"] == 1
    assert decoded[-2]["reported_length_nt"] is None
    assert decoded[-1]["reported_length_nt"] is None
    assert decoded[1]["reported_length_nt"] == 0
    assert decoded[1]["positive_length_nt"] is None


@pytest.mark.parametrize(
    "mutation,message",
    [
        ({"split": "train"}, "only test"),
        ({"read_id": "positive"}, "duplicate"),
        ({"regression_length_nt": "-1"}, "negative"),
        ({"poly_type": "polyT"}, "expected polyA"),
        ({"label_source": ""}, "label_source"),
    ],
)
def test_invalid_predictions_cannot_silently_change_the_cohort(
    tmp_path, mutation, message
):
    rows = predictions()
    rows[1].update(mutation)
    path = tmp_path / "predictions.tsv"
    write_predictions(path, rows)
    with pytest.raises(ValueError, match=message):
        _functions["normalize_predictions"](path, "regression_length_nt")


def test_dna_reuses_selection_flags_and_keeps_directions_separate(tmp_path):
    path = tmp_path / "dna.tsv"
    path.write_text(
        "read_id\treplicate\tnominal_length_nt\tread_type\tbarcode_read_type\t"
        "tail_is_valid\ttail_length\tselection_status\n"
        "a\t1\t60\tpolyA\tpolyA\tTRUE\t61\tpositive_length\n"
        "b\t2\t60\tpolyA\tpolyA\tTRUE\t63\tpositive_length\n"
        "c\t1\t60\tpolyT\tpolyT\tTRUE\t59\tpositive_length\n"
        "d\t1\t60\tpolyA\tpolyA\tFALSE\t\tnative_invalid\n"
        "e\t1\t60\tpolyT\tpolyA\tTRUE\t42\tdirection_disagreement\n"
    )
    groups = _functions["read_joined_dna"](path)
    assert groups["DNA 60nt polyA rep1+rep2"]["values"] == [61, 63]
    assert groups["DNA 60nt polyT rep1+rep2"]["values"] == [59]
    assert groups["DNA 60nt polyA rep1+rep2"]["status_counts"] == {
        "positive_length": 2,
        "native_invalid": 1,
    }


def test_reference_statistics_must_match_even_when_holypoly_changes(tmp_path):
    path = tmp_path / "original.csv"
    fields = [
        "cohort",
        "tool",
        "group",
        "reported_rows",
        "zero_rows",
        "positive_rows",
        "mean_nt",
        "q25_nt",
        "median_nt",
        "q75_nt",
    ]
    reference = dict(
        zip(
            fields,
            ["published", "Nano3P-seq", "cDNA_60", 4, 1, 3, 60, 59, 60, 61],
            strict=True,
        )
    )
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(reference)
    verify = _functions["verify_reference_groups"]
    records = [dict(reference), {**reference, "tool": "Holypoly", "mean_nt": 100}]
    assert verify(records, path) == 1
    records[0]["median_nt"] = 61
    with pytest.raises(ValueError, match="reference statistic changed"):
        verify(records, path)


def test_safe_output_rejects_raw_data_and_existing_results(tmp_path):
    work, data = tmp_path / "work", tmp_path / "data"
    work.mkdir()
    data.mkdir()
    safe = _functions["safe_output"]
    assert safe(work, "new-comparison", work, data) == work / "new-comparison"
    with pytest.raises(ValueError, match="work-root"):
        safe(data, "new-comparison", work, data)
    with pytest.raises(ValueError, match="work-root"):
        safe(work, "../new-comparison", work, data)
    (work / "existing").mkdir()
    with pytest.raises(ValueError, match="already exists"):
        safe(work, "existing", work, data)


def test_run_labels_and_unseen_length_annotations_preserve_numeric_positions(tmp_path):
    local = tmp_path / "local.tsv"
    local.write_text(
        "tool\tnominal_length_nt\tpositive_length_nt\n"
        "Holypoly\t0\t1\nHolypoly\t60\t58\nHolypoly\t150\t110\n"
        "Dorado\t0\t4\nDorado\t60\t65\nDorado\t150\t180\n"
    )
    published = tmp_path / "nano.csv"
    published.write_text("Group,Std_Type,tail_length\ncDNA_15,cDNA,14\nR1,RNA,30\n")
    script = _script.with_name("plot_nano3p_context.py")
    plot = run_path(str(script))["plot_context"]
    import matplotlib.pyplot as plt

    with plt.rc_context({"svg.fonttype": "none"}):
        records = plot(
            local,
            published,
            tmp_path,
            combined=True,
            focus_max_nt=220,
            local_tools=("Holypoly", "Dorado"),
            run_label="Synthetic test epoch",
            comparison_notes=("Raw regression; full source cohorts retained.",),
            training_lengths_nt=(0, 20, 40, 80, 100),
            output_stem="comparison",
        )
    holypoly = [row for row in records if row["tool"] == "Holypoly"]
    assert [row["nominal_length_nt"] for row in holypoly] == [0, 60, 150]
    svg = (tmp_path / "comparison_focus_0_220nt.svg").read_text()
    for text in (
        "Synthetic test epoch",
        "original holdout",
        "unseen",
        "Raw regression",
    ):
        assert text in svg
    for suffix in ("png", "pdf", "svg"):
        assert (tmp_path / f"comparison.{suffix}").stat().st_size > 0

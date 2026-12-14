"""Synthetic speed provenance, batch transport, evaluation and frozen ablation."""

import csv
import json
import math
from collections.abc import Sequence
from copy import copy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
import torch

from holypoly.datasets import prepare_sequence
from holypoly.datasets.prepare_sequence import sha256
from holypoly.inference.timing_reference import (
    TIMING_REFERENCE_SCHEMA,
    WHOLE_READ_TIMING_SCHEMA,
    TimingWindowConfig,
)
from holypoly.models.joint_model import JointHolypolyModel, create_joint_optimizer
from holypoly.models.model import HolypolyModel
from holypoly.training import engine, evaluate, joint_command, joint_engine
from holypoly.training.data import (
    PolyTrainingDataset,
    PolyTrainingRecord,
    collate_poly_training_examples,
    load_training_manifest,
)
from holypoly.training.engine import (
    CheckpointContext,
    _batch_to_device,
    _forward_batch,
    append_loss_log,
    load_checkpoint,
    save_checkpoint,
)
from holypoly.training.evaluate import predict_reads
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights
from holypoly.training.timing_reference import load_local_speeds
from tests.isolated.datasets.test_prepare_sequence import sequence_setup
from tests.isolated.helpers import tiny_v5_basecaller
from tests.isolated.training.test_data import FIELDNAMES, _row
from tests.isolated.training.test_reference_joint import (
    joint_basecaller,
    weak_status_examples,
)


def test_manifest_dataset_collate_and_model_receive_samples_per_nt(tmp_path) -> None:
    manifest = tmp_path / "synthetic.tsv"
    with manifest.open("w") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=[*FIELDNAMES, "s_local"], delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(
            [
                _row(read_id=f"synthetic-{index}", s_local=speed)
                for index, speed in enumerate((12.0, 24.0))
            ]
        )
    records = load_training_manifest(manifest)
    dataset = PolyTrainingDataset(records, lambda *_: torch.linspace(-1, 1, 240))
    batch = collate_poly_training_examples(
        [dataset[0], dataset[1]], require_s_local=True
    )
    assert batch.s_local.dtype == torch.float32
    assert batch.s_local.tolist() == [12.0, 24.0]
    transferred = _batch_to_device(batch, torch.device("cpu"))
    assert torch.equal(batch.s_local, transferred.s_local)
    model = HolypolyModel(
        tiny_v5_basecaller(),
        head_type="tcn",
        length_head_mode="sum",
        length_head_type="gated_rate_integral",
    ).eval()
    output = _forward_batch(model, transferred, poly_only=True)
    torch.testing.assert_close(
        output.length.length_nt[0], 2 * output.length.length_nt[1]
    )
    rows = predict_reads(model, dataset, device=torch.device("cpu"), batch_size=2)
    assert all(row["prediction_status"] == "ok" for row in rows)
    assert rows[0]["regression_length_nt"] == pytest.approx(
        2 * rows[1]["regression_length_nt"]
    )
    missing = PolyTrainingDataset(
        [replace(records[0], s_local=None)], lambda *_: torch.zeros(240)
    )
    with pytest.raises(ValueError, match="s_local"):
        predict_reads(model, missing, device=torch.device("cpu"), batch_size=1)


def test_evaluation_cli_restores_integral_head_and_exports_effective_bias(
    tmp_path,
    monkeypatch,
) -> None:
    """Exercise the actual evaluation command with a synthetic manifest/checkpoint."""
    for name in (
        "HOLYPOLY_DATA_ROOT",
        "HOLYPOLY_WORK_ROOT",
        "HOLYPOLY_M3_MANIFEST",
        "HOLYPOLY_BONITO_MODEL",
        "HOLYPOLY_M3_CHECKPOINT",
    ):
        monkeypatch.delenv(name, raising=False)
    data, work = tmp_path / "raw", tmp_path / "work"
    data.mkdir()
    model_dir = work / "model"
    model_dir.mkdir(parents=True)
    (model_dir / "config.toml").write_text("[standardisation]\nmean=0\nstdev=1\n")
    manifest = work / "synthetic.tsv"
    with manifest.open("w") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=[*FIELDNAMES, "s_local"], delimiter="\t"
        )
        writer.writeheader()
        writer.writerow(
            _row(pod5_path=str(data / "synthetic.pod5"), split="test", s_local=12)
        )
    model = HolypolyModel(
        tiny_v5_basecaller(),
        head_type="tcn",
        length_head_mode="sum",
        length_head_type="gated_rate_integral",
        use_exit_bias=True,
    )
    path = work / "synthetic.pt"
    torch.save(
        {
            "head_config": model.head_config,
            "model_state_dict": model.state_dict(),
            "random_seed": 17,
            "model_config": {"standardisation": {"mean": 0, "stdev": 1}},
            "manifest_schema_version": "milestone3-test-v1",
            "epoch": 2,
            "global_step": 3,
            "git_commit": "synthetic",
            "bonito_commit": "synthetic",
            "loss_config": {},
        },
        path,
    )
    monkeypatch.setattr(evaluate, "_evaluation_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        evaluate, "load_bonito_v5_model", lambda *a, **kw: tiny_v5_basecaller()
    )
    monkeypatch.setattr(
        evaluate, "Pod5SignalReader", lambda **kw: lambda *a: torch.zeros(240)
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "synthetic CPU")
    for name in (
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "CUDA_CACHE_PATH",
    ):
        monkeypatch.setenv(name, str(work / "cache" / name))
    arguments = [
        "--data-root",
        str(data),
        "--work-root",
        str(work),
        "--manifest",
        str(manifest),
        "--model-dir",
        str(model_dir),
        "--checkpoint",
        str(path),
        "--output-dir",
        "results/test",
    ]
    assert evaluate.main(arguments) == 0
    summary = json.loads((work / "results/test/summary.json").read_text())
    assert summary["alpha"] == pytest.approx(0.83)
    assert summary["b_exit"] == pytest.approx(6.0)
    arguments[-1] = "results/without-exit"
    assert evaluate.main([*arguments, "--force-zero-exit-bias"]) == 0
    summary = json.loads((work / "results/without-exit/summary.json").read_text())
    assert summary["b_exit"] == 0


def test_cdna_inference_extracts_ordinary_window_speeds_and_requires_them(
    tmp_path,
) -> None:
    """Gated checkpoints use 96-base windows even without the old residual flag."""
    from array import array

    import pysam

    from holypoly.inference.predict import (
        build_parser,
        candidate_rows,
        predict_candidates,
    )

    path = tmp_path / "synthetic.bam"
    sequence = "ACGT" * 96 + "A" * 20
    with pysam.AlignmentFile(
        str(path), "wb", header={"HD": {"VN": "1.6"}, "SQ": []}
    ) as writer:
        record = pysam.AlignedSegment(writer.header)
        record.query_name = "synthetic"
        record.query_sequence = sequence
        record.query_qualities = array("B", [40] * len(sequence))
        record.flag = 4
        record.set_tag("mv", array("b", [6] + [1] * len(sequence)))
        record.set_tag("ts", 0)
        record.set_tag("ns", 6 * len(sequence))
        writer.write(record)
    args = build_parser().parse_args(
        [
            "--pod5-dir",
            "unused",
            "--bam",
            str(path),
            "--checkpoint",
            "unused",
            "--output-dir",
            "unused",
        ]
    )
    rows = candidate_rows(path, args, local_speed=True)
    assert rows[0]["s_local"] == 6 and rows[0]["reference_available"] == 1
    model = HolypolyModel(
        tiny_v5_basecaller(),
        head_type="tcn",
        length_head_mode="sum",
        length_head_type="gated_rate_integral",
        use_exit_bias=True,
    )
    rows[0]["pod5_path"] = "synthetic.pod5"
    predict_candidates(
        model,
        rows,
        lambda *_: torch.ones(len(sequence) * 6),
        device=torch.device("cpu"),
        chunk_size_samples=120,
        force_zero_exit_bias=True,
    )
    assert rows[0]["status"] == "candidate_predicted"
    assert rows[0]["predicted_length_nt"] > 0
    rows[0].update(status="pending", s_local="")
    with pytest.raises(ValueError, match="s_local"):
        predict_candidates(
            model,
            rows,
            lambda *_: torch.ones(len(sequence) * 6),
            device=torch.device("cpu"),
            chunk_size_samples=120,
        )


@pytest.mark.parametrize("value", [None, math.nan, math.inf, 0.0, -1.0])
def test_collate_rejects_missing_or_invalid_speed_without_default(value) -> None:
    example = weak_status_examples()[0]
    bad = replace(example, record=replace(example.record, s_local=value))
    with pytest.raises(ValueError, match="s_local"):
        collate_poly_training_examples([bad], require_s_local=True)
    # Historical consumers do not require speed metadata.
    batch = collate_poly_training_examples([bad])
    assert batch.s_local is None if value is None else batch.s_local.numel() == 1


def write_window_speed_table(
    table: Path, manifest: Path, records: Sequence[PolyTrainingRecord]
) -> dict[str, Any]:
    """Write a matching synthetic 96-base speed table and its provenance summary."""
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(
        "read_id\tsplit\traw_signal_length\treference_available\t"
        "reference_status\treference_samples_per_base\treference_log_rate_sd\n"
        + "".join(
            f"{record.read_id}\t{record.split.value}\t{record.raw_signal_length}\t1\tok\t12\t0.1\n"
            for record in records
        )
    )
    metadata = {
        "schema": TIMING_REFERENCE_SCHEMA,
        "source_manifest_sha256": sha256(manifest),
        "timing_table_sha256": sha256(table),
        "window_config": asdict(TimingWindowConfig()),
    }
    (table.parent / "summary.json").write_text(json.dumps(metadata))
    return metadata


def test_audited_window_speeds_keep_provenance_and_reject_whole_read(tmp_path) -> None:
    records = [example.record for example in weak_status_examples()]
    manifest = tmp_path / "source.tsv"
    manifest.write_text("synthetic source bytes")
    table = tmp_path / "timing.tsv"
    metadata = write_window_speed_table(table, manifest, records)
    summary = tmp_path / "summary.json"
    speeds = load_local_speeds(table, records, source_manifest=manifest)
    assert list(speeds.values()) == pytest.approx([12.0, 12.0])
    batch = collate_poly_training_examples(
        weak_status_examples(), local_speeds=speeds, require_s_local=True
    )
    assert batch.s_local.tolist() == pytest.approx([12.0, 12.0])
    summary.write_text(json.dumps({**metadata, "schema": WHOLE_READ_TIMING_SCHEMA}))
    with pytest.raises(ValueError, match="provenance"):
        load_local_speeds(table, records, source_manifest=manifest)
    table.write_text(
        table.read_text().splitlines()[0]
        + "\n"
        + "".join(
            f"{record.read_id}\t{record.split.value}\t{record.raw_signal_length}\t0\tmissing_moves\t\t\n"
            for record in records
        )
    )
    metadata["timing_table_sha256"] = sha256(table)
    summary.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="s_local"):
        load_local_speeds(table, records, source_manifest=manifest)


@pytest.mark.parametrize("configured_table", [False, True])
def test_joint_dry_run_requires_speeds_and_defaults_to_gated(
    tmp_path, configured_table: bool
) -> None:
    """Use the gated defaults with either inline or matching audited speeds."""
    args, _, _, work, manifest = sequence_setup(tmp_path)
    model_dir = work / "model"
    model_dir.mkdir()
    (model_dir / "config.toml").write_text(
        "[model.seqdist]\nstate_len=1\n"
        "[model.encoder.transformer_encoder]\ndepth=18\n"
        "[standardisation]\nmean=0\nstdev=1\n"
    )
    arguments = joint_command.build_parser().parse_args(
        [
            "--config",
            str(args.config),
            "--manifest",
            str(manifest),
            "--sequence-manifest",
            str(work / args.output_dir / "sequence_manifest.tsv"),
            "--model-dir",
            str(model_dir),
            "--head-type",
            "tcn",
            "--length-head-type",
            "gated_rate_integral",
            "--lambda-basecall",
            "0",
            "--unfreeze-last-layers",
            "0",
            "--chunk-size-samples",
            "252",
            "--dry-run",
        ]
    )
    prepare_sequence.prepare(args)
    with pytest.raises(ValueError, match="s_local"):
        joint_command.run(arguments)
    if configured_table:
        table = work / "metadata/speed/timing_reference.tsv"
        write_window_speed_table(table, manifest, load_training_manifest(manifest))
        with args.config.open("a") as stream:
            stream.write(
                "\njoint_training:\n  s_local_manifests:\n"
                f"    {manifest.relative_to(work)}: {table.relative_to(work)}\n"
            )
    else:
        with manifest.open() as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            fields, rows = reader.fieldnames, list(reader)
        with manifest.open("w") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=[*fields, "s_local"], delimiter="\t"
            )
            writer.writeheader()
            writer.writerows({**row, "s_local": 12} for row in rows)
        # A new source hash requires a newly paired sequence manifest.
        args.output_dir = "metadata/sequence-with-speeds"
        prepare_sequence.prepare(args)
        arguments.sequence_manifest = work / args.output_dir / "sequence_manifest.tsv"

    arguments.head_type = None
    arguments.length_head_type = None
    baseline = copy(arguments)
    baseline.length_head_type = "sum_mean_duration"
    result = joint_command.run(arguments)
    joint = result["joint_config"]
    assert joint["head_type"] == "tcn"
    assert joint["length_head_type"] == "gated_rate_integral"
    assert joint["lambda_basecall"] == 0
    assert joint["s_local_source"] == (
        "audited_96_base_windows" if configured_table else "manifest_s_local"
    )
    assert joint["s_local_clamp"] == [4.0, 60.0]
    assert joint["poly_stride"] == 6 and joint["rate_beta"] == 0.25
    assert joint["init_alpha"] == 0.83 and not joint["use_exit_bias"]
    assert "s_local_source" not in joint_command.run(baseline)["joint_config"]
    assert not (work / "models").exists()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires an explicitly selected GPU"
)
def test_fully_frozen_eighteen_layers_zero_basecall_updates_integral_heads(
    tmp_path,
) -> None:
    """One tiny synthetic GPU update; sequence loading/backward must be skipped."""
    import os
    from copy import deepcopy

    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        pytest.skip("select one physical GPU with CUDA_VISIBLE_DEVICES")
    torch.manual_seed(17)
    basecaller = joint_basecaller()
    template = basecaller.encoder.transformer_encoder[-1]
    basecaller.encoder.transformer_encoder = torch.nn.Sequential(
        *(deepcopy(template) for _ in range(18))
    )
    model = JointHolypolyModel(
        basecaller,
        head_type="tcn",
        length_head_mode="sum",
        unfreeze_last_layers=0,
        length_head_type="gated_rate_integral",
        use_exit_bias=True,
    ).to("cuda:0")
    optimizer = create_joint_optimizer(
        model, head_learning_rate=1e-3, encoder_learning_rate=1e-5, weight_decay=0
    )
    examples = [
        replace(example, record=replace(example.record, s_local=12.0))
        for example in weak_status_examples()
    ]
    batch = collate_poly_training_examples(
        examples, require_s_local=True, supervise_status=True
    )
    before = {
        name: value.clone() for name, value in model.basecaller.state_dict().items()
    }

    class ForbiddenSequence:
        def __iter__(self):
            raise AssertionError("zero basecall loss must not read sequence batches")

    result, sequence = joint_engine.train_joint_epoch(
        model,
        [batch],
        ForbiddenSequence(),
        PolyAuxiliaryLoss(PolyLossWeights(lambda_location=0, length_loss="huber")),
        optimizer,
        lambda_basecall=0.0,
        device=torch.device("cuda:0"),
        gradient_clip_norm=2.0,
        global_step=0,
    )
    assert result.global_step == 1
    assert sequence["sequence_examples"] == 0
    assert sequence["sequence_metrics_source"] == "disabled_zero_weight"
    assert all(p.grad is None for p in model.basecaller.parameters())
    for name, value in model.basecaller.state_dict().items():
        assert torch.equal(value, before[name])
    for parameter in (
        model.length_head.gate_proj.weight,
        model.length_head.rate_proj.weight,
        model.length_head.log_alpha,
        model.length_head.raw_b_exit,
    ):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0
    append_loss_log(
        tmp_path / "epoch.jsonl",
        result,
        epoch=1,
        head_scalars=model.length_head_scalars(),
    )
    record = json.loads((tmp_path / "epoch.jsonl").read_text())
    assert record["alpha"] > 0 and 0 < record["b_exit"] < 10


def test_checkpoint_rejects_integral_config_change_before_loading(
    tmp_path, monkeypatch
) -> None:
    for name, function in (
        ("current_device", lambda: 0),
        ("get_device_name", lambda _: "synthetic"),
        ("get_rng_state_all", lambda: []),
        ("set_rng_state_all", lambda _: None),
    ):
        monkeypatch.setattr(torch.cuda, name, function)
    monkeypatch.setattr(engine, "require_single_cuda_device", lambda _: None)

    def make(**options):
        return HolypolyModel(
            tiny_v5_basecaller(),
            head_type="tcn",
            length_head_mode="sum",
            length_head_type="gated_rate_integral",
            **options,
        )

    model = make()
    weights = PolyLossWeights()
    path = tmp_path / "synthetic.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=torch.optim.AdamW(model.trainable_parameters()),
        epoch=1,
        global_step=1,
        context=CheckpointContext(
            1, "synthetic", {}, "synthetic", weights, "synthetic"
        ),
    )
    for changed in (
        make(rate_beta=0.0),
        make(s_local_clamp=(5.0, 50.0)),
        HolypolyModel(tiny_v5_basecaller(), head_type="tcn", length_head_mode="sum"),
    ):
        with pytest.raises(ValueError, match="length.head"):
            load_checkpoint(
                path,
                model=changed,
                optimizer=torch.optim.AdamW(changed.trainable_parameters()),
                device=torch.device("cpu"),
            )

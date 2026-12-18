"""Frozen forward on the independent acquisition's v4 test reads only."""

import argparse
import csv
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pod5
import torch
from locked import denominators, digest, fixed_config, load_rows, read

from holypoly.models.model import (
    HolypolyModel,
    head_config_from_checkpoint,
    load_bonito_v5_model,
)
from holypoly.training.data import (
    Pod5SignalReader,
    PolyTrainingDataset,
    _parse_manifest_row,
    collate_poly_training_examples,
)
from holypoly.training.engine import set_random_seed


def acquisition_ids(paths):
    """Check POD5 acquisition IDs from metadata headers without enumerating reads."""
    all_ids = set()
    for path in paths:
        with pod5.Reader(path) as handle:
            table = handle.run_info_table
            for idx in range(table.num_record_batches):
                all_ids.update(
                    table.get_batch(idx).column("acquisition_id").to_pylist()
                )
    return all_ids


@torch.inference_mode()
def run():
    """Infer paired predictions, checking both corrections against direct forwards."""
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    started = datetime.now(UTC).isoformat()
    prov, s0, clamp = fixed_config(args.archive)
    cfg = prov["joint_config"]
    root = Path(os.environ["HOLYPOLY_DATA_ROOT"]).resolve(strict=True)
    out = args.out.resolve(strict=True)
    assert out.parent == args.archive.resolve().parent and out != args.archive.resolve()
    assert not out.is_relative_to(root)
    assert not (out / "forward.tsv").exists()
    assert digest(args.manifest) == read(out / "timing.json")["source_sha"]
    timing = {x["read_id"]: x for x in load_rows(out / "timing.tsv")}
    raw = [r for r in load_rows(args.manifest) if r["split"] == "test"]
    assert {r["read_id"] for r in raw} == set(timing) and len(timing) == len(raw) == 700
    assert sum(int(r["raw_signal_length"]) for r in raw) == 11522027
    records = []
    results = {}
    for ix, r in enumerate(raw):
        uid = r["read_id"]
        t = timing[uid]
        result = {
            k: r[k]
            for k in [
                "read_id",
                "split",
                "pod5_file_id",
                "nominal_length_nt",
                "label_source",
                "label_status",
            ]
        }
        result.update(
            s_local=t["reference_samples_per_base"],
            log_sd=t["reference_log_rate_sd"],
            prediction_status="failure",
            failure_reason=t["reference_status"],
        )
        results[uid] = result
        if t["reference_status"] != "ok":
            continue
        rec = _parse_manifest_row(
            dict(r, s_local=result["s_local"]), ix + 2, args.manifest
        )
        assert rec.pod5_path.resolve(strict=True).is_relative_to(root)
        assert (
            rec.orientation == "forward" and rec.true_length_nt == rec.nominal_length_nt
        )
        assert rec.label_source == "construct_nominal_weak_supervision"
        assert (
            rec.chunk_start_sample == rec.head_boundary_sample
            and rec.chunk_end_sample == rec.raw_signal_length
        )
        records.append(rec)
    trained_paths = set()
    for name in ("length_manifest", "sequence_manifest"):
        path = Path(cfg[name])
        assert digest(path) == cfg[name + "_sha256"]
        for record in load_rows(path):
            assert record["read_id"] not in timing
            if name == "length_manifest":
                trained_paths.add(record["pod5_path"])
    old_acq = acquisition_ids(trained_paths)
    other_acq = acquisition_ids({r.pod5_path for r in records})
    assert old_acq and other_acq and old_acq.isdisjoint(other_acq)
    for key in ["checkpoint", "model_config", "bonito_weights"]:
        assert digest(prov["files"][key]) == prov["sha256"][key]
    ck = torch.load(prov["files"]["checkpoint"], map_location="cpu", weights_only=False)
    assert (
        ck["joint_config"] == cfg
        and ck["epoch"] == 15
        and ck["loss_config"] == prov["loss"]
    )
    assert ck["global_step"] == prov["global_step"] and prov["git"] == ck["git_commit"]
    assert torch.cuda.device_count() == 1
    device = torch.device("cuda:0")
    print(
        "Distinct acquisitions, no read overlap. GPU",
        torch.cuda.get_device_name(0),
        flush=True,
    )
    set_random_seed(ck["random_seed"])
    model = HolypolyModel(
        load_bonito_v5_model(Path(cfg["model_dir"]), device=str(device)),
        **head_config_from_checkpoint(ck),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.requires_grad_(False).eval()
    assert (
        model.parameter_counts()["trainable"] == 0
        and model.length_head_scalars() == prov["scalars"]
    )
    norm = ck["model_config"]["standardisation"]
    del ck
    batch_size = cfg["length_batch_size"]
    replay = []
    with Pod5SignalReader(
        signal_shift=norm["mean"], signal_scale=norm["stdev"], max_open_files=2
    ) as reader:
        dataset = PolyTrainingDataset(records, reader)
        for start in range(0, len(records), batch_size):
            examples = []
            for i in range(start, min(start + batch_size, len(records))):
                try:
                    examples.append(dataset[i])
                except (ValueError, OSError, KeyError) as exc:
                    results[records[i].read_id]["failure_reason"] = str(exc)
            if not examples:
                continue
            batch = collate_poly_training_examples(
                examples, supervise_status=True, require_s_local=True
            )
            den = np.stack(
                [
                    denominators(
                        float(results[uid]["s_local"]),
                        float(results[uid]["log_sd"]),
                        s0,
                        clamp,
                    )
                    for uid in batch.read_ids
                ]
            )
            x, mask = batch.signal.to(device), batch.raw_padding_mask.to(device)
            base = model.forward_poly(x, mask, s_local=batch.s_local.to(device))
            lengths = base.length.length_nt.cpu().numpy().astype(float)
            adjusted = []
            for j in (1, 2):
                speeds = torch.as_tensor(den[:, j], dtype=torch.float32, device=device)
                pred = model.forward_poly(x, mask, s_local=speeds)
                assert torch.equal(
                    pred.length.frame_poly_prob, base.length.frame_poly_prob
                )
                assert torch.equal(pred.length.frame_rate, base.length.frame_rate)
                assert torch.equal(pred.length.status_logits, base.length.status_logits)
                adjusted.append(pred.length.length_nt.cpu().numpy().astype(float))
            for i, uid in enumerate(batch.read_ids):
                predictions = [lengths[i], adjusted[0][i], adjusted[1][i]]
                if not np.isfinite(predictions).all():
                    results[uid]["failure_reason"] = "nonfinite"
                    continue
                replay.append(
                    float(
                        np.max(
                            np.abs(
                                np.array(predictions) - lengths[i] * den[i, 0] / den[i]
                            )
                        )
                    )
                )
                results[uid].update(
                    prediction_status="ok",
                    failure_reason="",
                    regression_length_nt=lengths[i],
                    direct_half=adjusted[0][i],
                    direct_stable=adjusted[1][i],
                )
            if start % 160 == 0:
                print("processed", start + len(examples), flush=True)
    fields = list(dict.fromkeys(k for row in results.values() for k in row))
    with (out / "forward.tsv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(results.values())
    evidence = dict(
        started_utc=started,
        finished_utc=datetime.now(UTC).isoformat(),
        n=len(results),
        successful=len(replay),
        max_discrepancy_nt=max(replay),
        gpu=torch.cuda.get_device_name(0),
        physical=os.environ["CUDA_VISIBLE_DEVICES"],
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        seed=prov["random_seed"],
        epoch=prov["epoch"],
        checkpoint_sha=prov["sha256"]["checkpoint"],
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        bonito=subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
        ).strip(),
        training_acquisitions=sorted(old_acq),
        other_acquisitions=sorted(other_acq),
        combined_manifest_overlap=0,
        processing_sha=digest(Path(__file__)),
        source_hash=digest(args.manifest),
        timing_sha=digest(out / "timing.tsv"),
        protocol_sha=digest(args.archive.parent.parent / "PROTOCOL.md"),
    )
    (out / "forward.json").write_text(json.dumps(evidence, indent=2))
    print("success", len(replay), "max error", max(replay))
    assert max(replay) < 0.001


if __name__ == "__main__":
    run()

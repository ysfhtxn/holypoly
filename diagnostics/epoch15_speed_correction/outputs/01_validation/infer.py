"""Frozen validation, bounded ID reads, compact float32 per-frame integrals."""

import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import toml
import torch
from holypoly.models.model import (
    HolypolyModel,
    head_config_from_checkpoint,
    load_bonito_v5_model,
)
from holypoly.models.poly_heads import BONITO_V5_STRIDE, ReadStatus
from holypoly.training.data import (
    Pod5SignalReader,
    PolyTrainingDataset,
    _parse_manifest_row,
    collate_poly_training_examples,
)
from holypoly.training.engine import set_random_seed

RUN, DIRECTORY = sys.argv[1:]
WORK = Path(os.environ["HOLYPOLY_WORK_ROOT"]).resolve(strict=True)
DEST = Path(DIRECTORY).resolve(strict=True)
ROOT = WORK / "results/training_evaluation"
SOURCE = ROOT / RUN
STRIDE = BONITO_V5_STRIDE


def now():
    """UTC event time."""
    return datetime.now(timezone.utc).isoformat()


def read(path):
    """Read an experiment record."""
    return json.loads(path.read_text())


def write(name, obj):
    """Create a new JSON report in the diagnostic folder."""
    with (DEST / name).open("x") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def sha(path):
    """Stream the artifact bytes for provenance only."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def val_rows(path):
    """Use the split-sorted v4 table, verify count independently before POD5 access."""
    with path.open("rb") as f:
        header = f.readline().decode().strip().split("\t")
        f.seek(int(0.78 * path.stat().st_size))
        f.readline()
        seen_train = False
        for row in csv.DictReader(
            (line.decode() for line in f), fieldnames=header, delimiter="\t"
        ):
            if row["split"] == "test":
                break
            if row["split"] == "train":
                seen_train = True
            else:
                assert seen_train and row["split"] == "validation"
                yield row


@torch.inference_mode()
def run():
    """Run one epoch-15 validation pass. Save unpadded gate/rate, never signal."""
    start = now()
    best, summary = (
        read(SOURCE / f) for f in ("best_checkpoint.json", "run_summary.json")
    )
    cfg = best["joint_config"]
    raw = Path(summary["pod5_root"]).resolve(strict=True)
    assert DEST.parent == ROOT and DEST != SOURCE and not DEST.is_relative_to(raw)
    assert cfg == summary["joint_config"] and best["epoch"] == 15
    cp = Path(best["checkpoint"])
    assert cp == WORK / "models" / RUN / "heads.epoch_0015.pt"
    length, seq, model_dir = map(
        Path, [cfg["length_manifest"], cfg["sequence_manifest"], cfg["model_dir"]]
    )
    paths = dict(
        length_manifest=length,
        sequence_manifest=seq,
        model_config=model_dir / "config.toml",
        checkpoint=cp,
        bonito_weights=model_dir / "weights_1.tar",
        selection=SOURCE / "best_checkpoint.json",
        run_summary=SOURCE / "run_summary.json",
    )
    hashes = {k: sha(p) for k, p in paths.items()}
    for k in ("length_manifest", "sequence_manifest", "model_config"):
        assert hashes[k] == cfg[k + "_sha256"], k
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    assert ck["epoch"] == 15 and ck["joint_config"] == cfg
    assert ck["loss_config"] == best["loss_config"] == summary["loss_config"]
    head = head_config_from_checkpoint(ck)
    assert cfg["s_local_source"] == "manifest_s_local"
    assert (
        head["length_head_type"] == "gated_rate_integral" and not head["use_exit_bias"]
    )
    assert (
        head["poly_stride"] == STRIDE == cfg["poly_stride"]
        and not cfg["location_supervision"]
    )
    assert tuple(head["s_local_clamp"]) == tuple(cfg["s_local_clamp"])
    assert head["rate_beta"] == cfg["rate_beta"]
    assert toml.load(paths["model_config"]) == ck["model_config"]
    norm = ck["model_config"]["standardisation"]
    rows = list(val_rows(length))
    records = [_parse_manifest_row(r, i + 2, length) for i, r in enumerate(rows)]
    assert (
        len({r.read_id for r in records})
        == len(rows)
        == summary["split_counts"]["validation"]
        == 6996
    )
    assert sum(r.raw_signal_length for r in records) == 98642136
    for rec, row in zip(records, rows):
        assert rec.manifest_version == ck["manifest_schema_version"]
        assert rec.pod5_path.resolve(strict=True).is_relative_to(raw)
        assert (
            rec.true_length_nt == rec.nominal_length_nt
            and row["orientation"] == "forward"
        )
        assert row["label_source"] == "construct_nominal_weak_supervision"
        assert rec.head_boundary_sample == rec.chunk_start_sample
        assert rec.chunk_end_sample == rec.raw_signal_length
    assert torch.cuda.device_count() == 1
    device = torch.device("cuda:0")
    set_random_seed(ck["random_seed"])
    model = HolypolyModel(
        load_bonito_v5_model(model_dir, device=str(device)), **head
    ).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.requires_grad_(False).eval()
    scalars = model.length_head_scalars()
    assert scalars["b_exit"] == 0 and model.parameter_counts()["trainable"] == 0
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    bonito = subprocess.check_output(
        ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
    ).strip()
    assert git == ck["git_commit"] and bonito == ck["bonito_commit"]
    info = dict(
        started=start,
        run=RUN,
        files={k: str(p) for k, p in paths.items()},
        sha256=hashes,
        git=git,
        bonito=bonito,
        epoch=ck["epoch"],
        global_step=ck["global_step"],
        python=sys.version,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        physical=os.environ["CUDA_VISIBLE_DEVICES"],
        batch=cfg["length_batch_size"],
        head=head,
        scalars=scalars,
        random_seed=ck["random_seed"],
        joint_config=cfg,
        loss=ck["loss_config"],
        standardisation=norm,
        manifest_schema=ck["manifest_schema_version"],
        params=model.parameter_counts(),
        order_sha256=hashlib.sha256(
            ("\n".join(r.read_id for r in records) + "\n").encode()
        ).hexdigest(),
        selection_mae=best["validation_mae_nt"],
        split="validation",
        command=sys.argv,
        labels="construct_nominal_weak_supervision",
        coordinates="raw samples, 0-based half-open",
        output=str(DEST),
        signal_samples=sum(r.raw_signal_length for r in records),
    )
    write("provenance.json", info)
    print(now(), "checked sources and loaded model", info["gpu"], scalars, flush=True)
    del ck
    batch_size = cfg["length_batch_size"]
    gate, rate, counts, results = [], [], [], []
    abs_sum = 0.0
    direct = {}
    with Pod5SignalReader(
        signal_shift=norm["mean"], signal_scale=norm["stdev"], max_open_files=8
    ) as reader:
        data = PolyTrainingDataset(records, reader)
        for offset in range(0, len(rows), batch_size):
            examples = []
            for idx in range(offset, min(offset + batch_size, len(rows))):
                try:
                    examples.append(data[idx])
                except Exception as exc:
                    write(
                        "failed_input.json",
                        dict(
                            read_id=records[idx].read_id,
                            reason=str(exc),
                            status="failed",
                        ),
                    )
                    raise
            batch = collate_poly_training_examples(
                examples, supervise_status=True, require_s_local=True
            )
            x, mask, s = (
                v.to(device)
                for v in (batch.signal, batch.raw_padding_mask, batch.s_local)
            )
            output = model.forward_poly(x, mask, s_local=s)
            y = output.length
            assert torch.equal(y.valid_mask, ~output.feature_padding_mask)
            units = (
                y.frame_poly_prob.float() * y.frame_rate.float() * y.valid_mask.float()
            ).sum(1)
            assert torch.equal(
                y.length_nt, (STRIDE / s.clamp(*head["s_local_clamp"])) * units
            )
            assert torch.isfinite(y.length_nt).all()
            label = rows[offset]["nominal_length_nt"]
            if label not in direct:
                alt = s * 1.1
                other = model.forward_poly(x, mask, s_local=alt).length
                assert torch.equal(y.frame_rate, other.frame_rate) and torch.equal(
                    y.frame_poly_prob, other.frame_poly_prob
                )
                direct[label] = float(
                    (
                        other.length_nt
                        - (STRIDE / alt.clamp(*head["s_local_clamp"])) * units
                    )
                    .abs()
                    .max()
                )
            abs_sum += float(
                (y.length_nt - batch.true_length_nt.to(device)).abs().sum()
            )
            status = (
                (output.location.status_logits + y.status_logits).argmax(-1).tolist()
            )
            g, r, m = (
                v.cpu().numpy() for v in (y.frame_poly_prob, y.frame_rate, y.valid_mask)
            )
            for i, (uid, nt) in enumerate(zip(batch.read_ids, y.length_nt.tolist())):
                rec, rawrow = records[offset + i], rows[offset + i]
                assert uid == rec.read_id
                n = (rec.chunk_length_samples + STRIDE - 1) // STRIDE
                assert np.array_equal(m[i], np.arange(len(m[i])) < n)
                counts.append(n)
                gate.append(g[i, :n].copy())
                rate.append(r[i, :n].copy())
                keep = (
                    "read_id",
                    "split",
                    "pod5_file_id",
                    "training_length_nt",
                    "nominal_length_nt",
                    "label_status",
                    "label_source",
                    "s_local",
                    "raw_signal_length",
                    "chunk_start_sample",
                    "chunk_end_sample",
                    "platform_qc_candidate_start_sample",
                    "platform_qc_candidate_end_sample",
                    "platform_qc_boundary_status",
                    "platform_qc_duration_ratio",
                )
                results.append(
                    dict(
                        {key: rawrow[key] for key in keep},
                        valid_frames=n,
                        regression_length_nt=nt,
                        shared_status=ReadStatus(status[i]).name.lower(),
                        prediction_status="ok",
                        failure_reason="",
                    )
                )
            if offset % 320 == 0 or len(results) == len(rows):
                print(now(), len(results), "/", len(rows), flush=True)
    assert len(results) == len(rows)
    with (DEST / "validation.tsv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(results)
    np.savez_compressed(
        DEST / "frames.npz",
        gate=np.concatenate(gate),
        rate=np.concatenate(rate),
        offsets=np.cumsum([0, *counts], dtype=np.int64),
    )
    result = dict(
        n=len(rows),
        batch_mae=abs_sum / len(rows),
        target=best["validation_mae_nt"],
        direct_max_nt=direct,
        frames=sum(counts),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        finished=now(),
    )
    write("inference_check.json", result)
    print(result)
    assert (
        abs(result["batch_mae"] - result["target"]) < 1e-3
        and max(direct.values()) < 1e-4
    )


if __name__ == "__main__":
    run()

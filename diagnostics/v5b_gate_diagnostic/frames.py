"""Single-GPU replay of saved Poly outputs, validation reads only."""

import csv
import json
from pathlib import Path

import numpy as np
import toml
import torch
from cohort import CLASSES, FILE, LABEL, NT, check, relocated, sha
from measures import check_prediction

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
from holypoly.training.engine import require_single_cuda_device, set_random_seed


def records_for(df, meta, raw, original_raw):
    """Hash the manifest and parse only rows explicitly selected by validation ID."""
    path = Path(meta["files"]["length_manifest"])
    check(sha(path) == meta["sha256"]["length_manifest"], "changed length manifest")
    selected = set(df.index)
    rows = {}
    with path.open("r", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        fields = next(reader)
        id_col = fields.index("read_id")
        for i, values in enumerate(reader, 2):
            uid = values[id_col]
            if uid not in selected:
                continue
            check(uid not in rows, "duplicate selected ID")
            row = dict(zip(fields, values, strict=True))
            original = Path(row["pod5_path"])
            if original.is_absolute():
                row["pod5_path"] = str(relocated(original, original_raw, raw))
            rec = _parse_manifest_row(row, i, path)
            item = df.loc[uid]
            check(
                rec.split.value == "validation"
                and rec.orientation == "forward"
                and rec.label_source == LABEL
                and rec.label_status.value == item.label_status
                and rec.manifest_version == meta["manifest_schema"]
                and rec.pod5_file_id == item[FILE]
                and rec.nominal_length_nt == rec.true_length_nt == item[NT]
                and rec.head_boundary_sample
                == rec.chunk_start_sample
                == item.chunk_start_sample
                and rec.chunk_end_sample
                == item.chunk_end_sample
                == rec.raw_signal_length
                and rec.s_local is not None
                and np.isclose(rec.s_local, item.s_local)
                and rec.pod5_path.resolve(strict=True).is_relative_to(raw),
                f"invalid validation input for {uid}",
            )
            rows[uid] = rec
    check(set(rows) == selected, "missing selected validation ID")
    return [rows[uid] for uid in df.index]


def load_examples(df, meta, raw, original_raw, out):
    """Read each selected POD5 once. Keep only padded inputs in CPU memory."""
    records = records_for(df, meta, raw, original_raw)
    norm = meta["standardisation"]
    examples = []
    with Pod5SignalReader(
        signal_shift=norm["mean"], signal_scale=norm["stdev"], max_open_files=8
    ) as reader:
        dataset = PolyTrainingDataset(records, reader)
        for i, record in enumerate(records):
            try:
                examples.append(dataset[i])
            except Exception as exc:
                (out / "failed_input.json").write_text(
                    json.dumps(
                        dict(
                            read_id=record.read_id,
                            status="failure",
                            failure_reason=str(exc),
                        )
                    )
                )
                raise
            if (i + 1) % 250 == 0 or i + 1 == len(records):
                print(f"POD5 {i + 1}/{len(records)}")
    return examples


def serializable(config):
    """Normalize tuple/list differences between checkpoints and their JSON logs."""
    return json.loads(json.dumps(config))


def restore(path, tag, summary, meta, model, device):
    """Restore the complete trained encoder and both heads, with strict key checks."""
    # Local trusted training artifacts, which include optimizer and RNG state.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = summary["joint_config"]
    head = head_config_from_checkpoint(payload)
    check(
        payload["epoch"] == int(tag[1])
        and cfg["v5b"]["arm"] == tag[0]
        and serializable(payload["joint_config"]) == cfg
        and serializable(payload["loss_config"]) == summary["loss_config"]
        and payload["manifest_schema_version"] == meta["manifest_schema"]
        and payload["random_seed"] == cfg["random_seed"]
        and payload["model_config"] == toml.load(meta["files"]["model_config"])
        and payload["model_config"]["standardisation"] == meta["standardisation"]
        and serializable(head) == meta["head"]
        and not head["use_exit_bias"]
        and head["poly_stride"] == BONITO_V5_STRIDE,
        "checkpoint mismatch " + tag,
    )
    if model is None:
        base = load_bonito_v5_model(
            Path(meta["files"]["model_config"]).parent, device=str(device)
        )
        model = HolypolyModel(base, **head).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.requires_grad_(False).eval()
    scalars = model.length_head_scalars()
    check(
        scalars["b_exit"] == 0 and model.parameter_counts()["trainable"] == 0,
        "expected frozen integral with zero exit bias",
    )
    details = {
        k: payload[k]
        for k in (
            "epoch",
            "global_step",
            "git_commit",
            "bonito_commit",
            "loss_config",
            "random_seed",
            "manifest_schema_version",
        )
    }
    details.update(scalars, checkpoint=str(path), sha256=sha(path))
    return model, details


@torch.no_grad()
def extract(model, examples, df, batch_size, device):
    """Concatenate valid [time] float32 frames and [read,3] status logits."""
    gate, rate, location, length, estimates = [], [], [], [], []
    for start in range(0, len(df), batch_size):
        batch = collate_poly_training_examples(
            examples[start : start + batch_size],
            supervise_status=True,
            require_s_local=True,
        )
        rows = df.iloc[start : start + batch_size]
        check(tuple(rows.index) == batch.read_ids, "changed batch order")
        out = model.forward_poly(
            batch.signal.to(device),
            batch.raw_padding_mask.to(device),
            s_local=batch.s_local.to(device),
        )
        y = out.length
        mask = y.valid_mask
        check(torch.equal(mask, ~out.feature_padding_mask), "padding disagreement")
        expected = (
            np.arange(mask.shape[1])[None, :] < rows.valid_frames.to_numpy()[:, None]
        )
        check(np.array_equal(mask.cpu().numpy(), expected), "valid frame disagreement")
        for stream, values in [
            (gate, y.frame_poly_prob[mask]),
            (rate, y.frame_rate[mask]),
            (location, out.location.status_logits),
            (length, y.status_logits),
            (estimates, y.length_nt),
        ]:
            stream.append(values.float().cpu().numpy())
        if start % (batch_size * 100) == 0:
            print(f"  forward {start + len(rows)}/{len(df)}")
    return {
        name: np.concatenate(values)
        for name, values in zip(
            ("gate", "rate", "location_logits", "length_logits", "estimate"),
            (gate, rate, location, length, estimates),
            strict=True,
        )
    }


def replay(df, meta, summaries, raw, checkpoints, out, threshold):
    """Run sequentially on one logical device and reuse the selected signal chunks."""
    device = torch.device("cuda:0")
    require_single_cuda_device(device)
    check(torch.cuda.device_count() == 1, "select one GPU")
    check([v.name.lower() for v in ReadStatus] == CLASSES, "status class order changed")
    set_random_seed(summaries["A"]["joint_config"]["random_seed"])
    for name in ["model_config", "bonito_weights"]:
        check(sha(Path(meta["files"][name])) == meta["sha256"][name], "changed " + name)
    base = Path(meta["files"]["model_config"]).parent.resolve()
    check(
        Path(meta["files"]["bonito_weights"]).resolve().parent == base,
        "unexpected weight directory",
    )
    details = dict(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        models={},
    )
    print("GPU", details["gpu"])
    model = None
    examples = None
    for tag, path in checkpoints.items():
        print("Restoring", tag)
        summary = summaries[tag[0]]
        model, info = restore(path, tag, summary, meta, model, device)
        if examples is None:
            examples = load_examples(df, meta, raw, Path(summary["pod5_root"]), out)
        arrays = extract(
            model, examples, df, summary["joint_config"]["length_batch_size"], device
        )
        delta = np.abs(arrays["estimate"] - df[tag].to_numpy())
        info["max_prediction_difference_nt"] = float(delta.max())
        check_prediction(
            df[tag].to_numpy(),
            arrays["estimate"].astype(float),
            df[NT].to_numpy(),
            threshold,
        )
        states = np.asarray(CLASSES)[
            (arrays["location_logits"] + arrays["length_logits"]).argmax(axis=1)
        ]
        check(
            np.array_equal(states, df[tag + "_status"]), tag + " shared status mismatch"
        )
        details["models"][tag] = info
        np.savez_compressed(
            out / f"{tag}.npz",
            **arrays,
            offsets=np.r_[0, df.valid_frames.to_numpy().cumsum()],
            read_id=df.index.to_numpy(dtype=str),
        )
        print(f"{tag} checked {len(df)} reads, max delta {delta.max():.6g} nt")
    details["peak_gpu_mib"] = torch.cuda.max_memory_allocated() / 2**20
    return examples, details

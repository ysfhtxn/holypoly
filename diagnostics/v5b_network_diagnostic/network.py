"""Small V5-B network probe. Reuse the validated gate cohort and model contracts."""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from cohort import ARCHIVE, FILE, NT, PROJECT, check, prepare, read_json, relocated, sha
from frames import load_examples, serializable
from measures import check_prediction
from probes import capture, cross_heads, gradients, statistics

from holypoly.models.joint_model import JointHolypolyModel
from holypoly.models.model import head_config_from_checkpoint, load_bonito_v5_model
from holypoly.training.data import (
    ManifestSplit,
    Pod5SignalReader,
    PolyTrainingDataset,
    _parse_manifest_row,
    collate_poly_training_examples,
)
from holypoly.training.engine import require_single_cuda_device, set_random_seed
from holypoly.training.sequence_data import SequenceDataset, load_sequence_manifest


def select(df, masks, mode, n, seed):
    """Match G1/G2/G3 by nominal length and file, and G4/G5 by file."""
    rng = np.random.default_rng(seed)
    # Compare only near-nominal C2 positives to avoid prior low estimates.
    drops = masks.positive_drop & mode & (df.C2 - df[NT]).abs().le(10)
    stable = masks.positive_control
    improved = masks.zero_improved
    picked = {}
    for first, pools in [
        (drops, {"G2": stable & mode, "G3": stable & ~mode}),
        (improved, {"G5": masks.zero_conflict & ~improved}),
    ]:
        # Interleave lengths to keep both short and long candidates when possible.
        buckets = [list(rng.permutation(g.index)) for _, g in df[first].groupby(NT)]
        count = 0
        while buckets and count < n:
            pool = buckets.pop(0)
            uid = pool.pop()
            if pool:
                buckets.append(pool)
            row = df.loc[uid]
            match = (
                (df[NT] == row[NT]) & (df[FILE] == row[FILE]) & ~df.index.isin(picked)
            )
            members = {"G1" if "G2" in pools else "G4": uid}
            for group, mask in pools.items():
                candidates = df.loc[match & mask]
                if candidates.empty:
                    break
                distance = (
                    np.log(candidates.s_local / row.s_local).abs()
                    + np.log(candidates.valid_frames / row.valid_frames).abs()
                )
                members[group] = distance.idxmin()
            else:
                count += 1
                for group, member in members.items():
                    picked[member] = (group, count)
        check(count == n, f"only {count} complete matches, reduce --per-group")
    sample = df.loc[list(picked)].copy()
    check(sample.index.is_unique and len(sample) == 5 * n, "nonunique diagnostic IDs")
    sample[["group", "match"]] = pd.DataFrame.from_dict(picked, orient="index")
    sample["C2_mode"] = mode.loc[sample.index]
    return sample


def collate(items):
    """Use the joint validation padding and status convention."""
    return collate_poly_training_examples(
        items, supervise_status=True, require_s_local=True
    )


def train_batches(meta, raw, previous, validation, cache):
    """Select two deterministic train batches with one example per nominal value."""
    path = Path(meta["files"]["length_manifest"])
    seq = Path(meta["files"]["sequence_manifest"])
    check(sha(seq) == meta["sha256"]["sequence_manifest"], "sequence manifest changed")
    groups = {nt: [] for nt in sorted(validation[NT].unique())}
    with path.open() as stream:
        for i, row in enumerate(csv.DictReader(stream, delimiter="\t"), 2):
            if row["split"] != "train":
                continue
            group = groups[float(row[NT])]
            if len(group) == 2:
                continue
            row["pod5_path"] = str(relocated(row["pod5_path"], previous, raw))
            item = _parse_manifest_row(row, i, path)
            check(
                item.read_id not in validation.index and item.s_local is not None,
                "invalid training membership",
            )
            group.append(item)
            if all(len(g) == 2 for g in groups.values()):
                break
    check(all(len(g) == 2 for g in groups.values()), "missing train strata")
    batches = list(zip(*groups.values(), strict=True))
    by_id = {r.read_id: j for j, rows in enumerate(batches) for r in rows}
    heads = {}
    with seq.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            j = by_id.get(row["read_id"])
            if j is not None and j not in heads:
                row["pod5_path"] = str(relocated(row["pod5_path"], previous, raw))
                heads[j] = row
            if len(heads) == len(batches):
                break
    check(len(heads) == len(batches), "no accepted head for selected train batch")
    # Reuse the project's strict validator on just the selected sequence rows.
    with NamedTemporaryFile(mode="w", dir=cache, suffix=".tsv") as subset:
        pd.DataFrame([heads[i] for i in range(len(batches))]).to_csv(
            subset, sep="\t", index=False
        )
        subset.flush()
        refs = load_sequence_manifest(
            Path(subset.name),
            [r for g in batches for r in g],
            source_manifest_sha256=meta["sha256"]["length_manifest"],
            data_root=raw,
        )
    check(
        all(
            r.reference_sha256 == meta["joint_config"]["reference_sha256"] for r in refs
        ),
        "different reference",
    )
    norm = meta["standardisation"]
    with Pod5SignalReader(
        signal_shift=norm["mean"], signal_scale=norm["stdev"], max_open_files=8
    ) as reader:
        sequences = SequenceDataset(refs, reader, split=ManifestSplit.TRAIN)
        return [
            (collate(list(PolyTrainingDataset(g, reader))), sequences[i])
            for i, g in enumerate(batches)
        ]


@torch.no_grad()
def probe(model, tag, sample, examples, device, cache, cross):
    """Measure both classifiers' input path and hold only C2 feature tensors in RAM."""
    head = model.length_head
    if tag == "C2":
        cache["head"] = deepcopy(head)
    observations = []
    for i in range(0, len(sample), 16):
        batch = collate(examples[i : i + 16])
        part = sample.iloc[i : i + 16]
        check(tuple(part.index) == batch.read_ids, "wrong batch order")
        with capture(head) as obs:
            out = model.forward_poly(
                batch.signal.to(device),
                batch.raw_padding_mask.to(device),
                s_local=batch.s_local.to(device),
            )
        y = out.length
        check_prediction(
            part[tag].to_numpy(),
            y.length_nt.cpu().double().numpy(),
            part[NT].to_numpy(),
            10,
        )
        mask = out.feature_padding_mask
        check(
            np.array_equal((~mask).sum(1).cpu().numpy(), part.valid_frames),
            "invalid frame counts",
        )
        rows = statistics(head, obs, y)
        observations.extend(
            dict(model=tag, read_id=uid, **row)
            for uid, row in zip(batch.read_ids, rows, strict=True)
        )
        if tag == "C2":
            cache[i] = out.encoder_features.cpu()
        if tag == "C3":
            metrics = cross_heads(
                cache["head"], head, cache.pop(i).to(device), out.encoder_features, mask
            )
            cross.append(pd.DataFrame(metrics, index=part.index))
    return observations


def execute(out, plan, sample, validation, meta, raw, checkpoints, summaries, hashes):
    """Use a single joint model in eval mode, never construct an optimizer."""
    device = torch.device("cuda:0")
    require_single_cuda_device(device)
    check(torch.cuda.device_count() == 1, "select exactly one GPU")
    set_random_seed(plan["seed"])
    cfg = meta["joint_config"]
    for name in ("model_config", "bonito_weights"):
        check(sha(Path(meta["files"][name])) == meta["sha256"][name], "wrong " + name)
    previous = Path(plan["original_pod5_root"])
    examples = load_examples(sample, meta, raw, previous, out)
    batches = train_batches(meta, raw, previous, validation, out / "cache")
    plan.update(
        train=[
            dict(length=list(b.read_ids), sequence=s.record.read_id) for b, s in batches
        ],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
    )
    model = (
        JointHolypolyModel(
            load_bonito_v5_model(
                Path(meta["files"]["model_config"]).parent, device=str(device)
            ),
            **meta["head"],
            unfreeze_last_layers=cfg["unfreeze_last_layers"],
        )
        .to(device)
        .eval()
    )

    def version():
        """Detect any in-place parameter writes during a checkpoint probe."""
        return tuple(p._version for p in model.parameters())

    rows, grad_rows, cross, cache = [], [], [], {}
    for tag, path in checkpoints.items():
        print("Probing", tag, flush=True)
        check(sha(path) == hashes[tag], "changed checkpoint " + tag)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        joint = cfg if tag == "E15" else summaries[tag[0]]["joint_config"]
        check(
            payload["epoch"] == int(tag[1:])
            and serializable(payload["joint_config"]) == joint
            and serializable(head_config_from_checkpoint(payload)) == meta["head"]
            and payload["loss_config"] == meta["loss"]
            and joint["unfreeze_last_layers"] == cfg["unfreeze_last_layers"]
            and joint["lambda_basecall"] == cfg["lambda_basecall"],
            "unexpected model " + tag,
        )
        model.load_state_dict(payload["model_state_dict"], strict=True)
        del payload
        before = version()
        rows.extend(probe(model, tag, sample, examples, device, cache, cross))
        for idx, (batch, sequence) in enumerate(batches):
            metrics = gradients(
                model, batch, sequence, meta["loss"], joint["lambda_basecall"], device
            )
            grad_rows.extend(dict(model=tag, batch=idx, **row) for row in metrics)
        check(before == version(), "parameters changed")
    info = sample[["group", "match", NT, FILE, "s_local", "valid_frames", "C2_mode"]]
    table = pd.DataFrame(rows).join(info.drop(columns="valid_frames"), on="read_id")
    swaps = pd.concat(cross).join(info)
    for key in ("2", "3"):
        actual = table[table.model == "C" + key].set_index("read_id").loc[swaps.index]
        check(
            np.allclose(swaps["gate_" + key * 3], actual.gate_mean, atol=1e-6),
            "gate swap baseline mismatch",
        )
    for name, frame in [
        ("reads", table),
        ("cross", swaps.reset_index()),
        ("gradients", pd.DataFrame(grad_rows)),
    ]:
        frame.to_csv(out / (name + ".tsv"), sep="\t", index=False, na_rep="NA")
    summary = table.groupby(["model", "group"]).mean(numeric_only=True).reset_index()
    summary.to_csv(out / "summary.tsv", sep="\t", index=False)
    print(
        summary[["model", "group", "bias_only", "gelu_all_zero", "gate_mean"]].round(4)
    )
    print(
        swaps.groupby("group").mean(numeric_only=True).filter(regex="^gate_").round(4)
    )
    plan["peak_gpu_mib"] = torch.cuda.max_memory_allocated() / 2**20


def main():
    """Plan from a verified full V5-B replay, then optionally run the bounded probes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local.yaml"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--gate-run", default="full-20260923-20261219T074142Z")
    parser.add_argument("--per-group", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--prefix", default="v5b-pilot")
    parser.add_argument(
        "--name", default=datetime.now(UTC).strftime("probe-%Y%m%dT%H%M%SZ")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    check(
        1 <= args.per_group <= 100
        and re.fullmatch(r"[A-Za-z0-9][\w.-]*", args.gate_run),
        "invalid sample size or archive name",
    )
    args.full, args.threshold_nt = True, 10
    df, _, masks, _, meta, summaries, raw, checkpoints, source = prepare(args)
    parent = Path(source["output"]).parent
    archive = parent / args.gate_run
    done = read_json(archive / "complete.json")
    old = read_json(archive / "plan.json")
    check(
        done["status"] == "complete"
        and old["mode"] == "full"
        and old["input_sha256"] == source["input_sha256"]
        and sha(archive / "plan.json") == done["sha256"]["plan.json"]
        and sha(archive / "01_frames/C2.npz") == done["sha256"]["01_frames/C2.npz"],
        "gate archive does not match the runs",
    )
    with np.load(archive / "01_frames/C2.npz", allow_pickle=False) as saved:
        check(np.array_equal(df.index, saved["read_id"]), "C2 ID mismatch")
        logits = saved["length_logits"]
    values, counts = np.unique(logits, axis=0, return_counts=True)
    mode = pd.Series((logits == values[counts.argmax()]).all(1), index=df.index)
    sample = select(df, masks, mode, args.per_group, args.seed)
    origin = Path(summaries["A"]["result_dir"]).parents[2]
    for key in ("checkpoint", "sequence_manifest"):
        meta["files"][key] = str(
            relocated(meta["files"][key], origin, Path(source["work_root"]))
        )
    checkpoints["E15"] = Path(meta["files"]["checkpoint"])
    hashes = {tag: info["sha256"] for tag, info in done["models"].items()}
    hashes["E15"] = meta["sha256"]["checkpoint"]
    out = parent.parent / "v5b_network_diagnostic" / args.name
    check(
        out == out.resolve()
        and not out.exists()
        and not out.is_symlink()
        and not out.is_relative_to(raw)
        and not out.is_relative_to(source["data_root"])
        and out.is_relative_to(source["work_root"])
        and not out.is_relative_to(PROJECT),
        "unsafe or existing destination",
    )
    plan = dict(
        start=datetime.now(UTC).isoformat(),
        command=sys.argv,
        seed=args.seed,
        gate_run=args.gate_run,
        models=hashes,
        original_pod5_root=source["original_pod5_root"],
        raw=str(raw),
        validation=len(sample),
        per_group=args.per_group,
        output=str(out),
        validation_signal_mib=round(
            float(sample.raw_signal_length.sum()) * 4 / 2**20, 2
        ),
        train_batch_sizes=[len(df[NT].unique())] * 2,
        reference_heads=2,
    )
    print(json.dumps(plan, indent=2))
    if not args.run:
        return
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    check(re.fullmatch("[0-9]+", gpu), "choose a single physical GPU_ID")
    out.mkdir(parents=True)
    for key in (
        "XDG_CACHE_HOME",
        "CUDA_CACHE_PATH",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "TORCH_HOME",
        "TMPDIR",
        "TORCH_EXTENSIONS_DIR",
    ):
        folder = out / "cache" / key.lower()
        folder.mkdir(parents=True)
        os.environ[key] = str(folder)
    plan.update(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        bonito=subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
        ).strip(),
        python=sys.version,
        physical_gpu=gpu,
        config=str(args.config),
        inputs=source["input_sha256"],
        code={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        source_sha256=meta["sha256"],
        manifest_schema=meta["manifest_schema"],
        label_source=meta["labels"],
        coordinates=meta["coordinates"],
        head=meta["head"],
        loss=meta["loss"],
        lambda_basecall=meta["joint_config"]["lambda_basecall"],
    )
    try:
        execute(out, plan, sample, df, meta, raw, checkpoints, summaries, hashes)
    except Exception as error:
        (out / "failure.json").write_text(
            json.dumps(dict(plan, failure_reason=str(error)))
        )
        raise
    plan.update(
        finished=datetime.now(UTC).isoformat(),
        sha256={p.name: sha(p) for p in out.glob("*.tsv")},
    )
    (out / "complete.json").write_text(json.dumps(plan, indent=2))
    print("Completed", out)


if __name__ == "__main__":
    main()

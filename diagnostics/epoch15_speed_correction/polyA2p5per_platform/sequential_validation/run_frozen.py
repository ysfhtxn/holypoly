"""Execute a locked single-GPU position experiment, then the speed input check."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pod5
import torch
from collect import ARCHIVE, HOME, check_output, now, source_dirs, write
from endpoint import ARMS, compare, eligible, perturb
from holdout import HERE, LOCK
from locked import digest, read
from replay import load_model, predict, reader_for

from holypoly.datasets.build_strict_poly_dataset import _fingerprint


def read_signal(d, pod, prov, meta):
    """Use the same float32 calibration as Pod5SignalReader and verify one per file."""
    signals = {}
    norm = prov["standardisation"]
    with reader_for(prov) as verify:
        for index, sub in d.groupby("file"):
            path = (pod / sub.pod5_file.iloc[0]).resolve(strict=True)
            assert path.parent == pod and path.name.endswith(f"_{index}.pod5")
            assert _fingerprint(path) == meta["files"][str(index)]["pod_fingerprint"]
            rows = {row.read_id: row for row in sub.itertuples()}
            first = True
            with pod5.Reader(path) as reader:
                for rec in reader.reads(selection=list(rows), missing_ok=False):
                    uid = str(rec.read_id)
                    row = rows.pop(uid)
                    assert (
                        row.end == rec.num_samples
                        and row.fs == rec.run_info.sample_rate == 5000
                    )
                    raw = torch.from_numpy(rec.signal.astype("float32"))
                    current = rec.calibration.scale * (raw + rec.calibration.offset)
                    full = (current - norm["mean"]) / norm["stdev"]
                    if first:
                        assert torch.equal(full, verify(path, uid))
                        first = False
                    x = full[row.start : row.end].numpy().copy()
                    assert np.isfinite(x).all() and len(x) == row.raw_samples
                    signals[uid] = x
            assert not rows
    return signals


def batch(model, items, width):
    """Return unpadded arrays in deterministic order with 12000-sample inputs."""
    output = []
    for i in range(0, len(items), LOCK["gate_batch"]):
        block = items[i : i + LOCK["gate_batch"]]
        x = np.zeros((len(block), 1, width), dtype=np.float32)
        mask = np.ones((len(block), width), dtype=bool)
        for j, (signal, _) in enumerate(block):
            x[j, 0, : len(signal)] = signal
            mask[j, : len(signal)] = False
        speeds = torch.tensor([speed for _, speed in block], dtype=torch.float32)
        output.extend(
            predict(model, torch.from_numpy(x), torch.from_numpy(mask), speeds)
        )
        if i % 400 == 0:
            print(now(), i, len(items), flush=True)
    assert len(output) == len(items)
    return output


def raw_predictions(rows, results, stride, src):
    """Keep failed timing with its reason and the valid frame archive separately."""
    records = []
    ids, gates, rates = [], [], []
    for row in rows:
        item = dict(
            read_id=row.read_id, prediction_status="failure", failure_reason=row.timing
        )
        if row.timing == "ok":
            nt, status, g, r = results[row.read_id]
            assert len(g) == len(r) == (row.raw_samples + stride - 1) // stride
            item.update(
                prediction_status="ok",
                failure_reason="",
                predicted_length_nt=nt,
                shared_status=["poly_present", "zero_nt", "failure"][status],
            )
            ids.append(row.read_id)
            gates.append(g)
            rates.append(r)
        records.append(item)
    write(src / "predictions.tsv", records)
    with (src / "frames.npz").open("xb") as output:
        np.savez_compressed(
            output,
            ids=np.array(ids),
            counts=np.array(list(map(len, gates))),
            gate=np.concatenate(gates),
            rate=np.concatenate(rates),
        )


def positions(rows, signals, results, stride, model, width, src):
    """Evaluate each perturbation on the same read, retaining the original signal."""
    selected = [r for r in rows if eligible(r, stride, width)]
    assert len(selected) > 0
    print("eligible", len(selected), flush=True)
    records = []
    for shift in LOCK["shift_frames"]:
        jobs = []
        for row in selected:
            outputs = perturb(signals[row.read_id], shift, stride)
            jobs.extend((outputs[k], row.s_local) for k in ARMS)
        preds = batch(model, jobs, width)
        for i, row in enumerate(selected):
            start = i * len(ARMS)
            other = dict(zip(ARMS, preds[start : start + len(ARMS)], strict=True))
            records.extend(compare(row, results[row.read_id], other, stride, shift))
    write(src / "endpoint.tsv", records)
    print("endpoint complete", len(records), flush=True)
    return len(selected)


def speed_check(rows, signals, model, width, src):
    """Change only the timing tensor. Keep identical batches for each replay."""
    assert (src / "02.json").exists()
    selected = []
    for value in (True, False, None):
        matches = [
            r
            for r in rows
            if r.timing == "ok"
            and (pd.isna(r.is_long) if value is None else r.is_long == value)
        ]
        selected.extend(matches[:16])
    records = []
    natural = batch(model, [(signals[r.read_id], r.s_local) for r in selected], width)
    for scale in LOCK["speed_scale"]:
        altered = batch(
            model, [(signals[r.read_id], r.s_local * scale) for r in selected], width
        )
        for row, base, alt in zip(selected, natural, altered, strict=True):
            expected = (
                base[0]
                * np.clip(row.s_local, 4, 60)
                / np.clip(row.s_local * scale, 4, 60)
            )
            records.append(
                dict(
                    read_id=row.read_id,
                    scale=scale,
                    gate_diff=np.max(abs(alt[2] - base[2])),
                    rate_diff=np.max(abs(alt[3] - base[3])),
                    status_diff=alt[1] != base[1],
                    length_diff_nt=abs(alt[0] - expected),
                )
            )
    write(src / "speed_probe.tsv", records)
    with (src / "03_probe.json").open("x") as file:
        json.dump(
            dict(
                n=len(selected),
                end=now(),
                stage_two=digest(src / "02.json"),
                probe=digest(src / "speed_probe.tsv"),
            ),
            file,
            indent=2,
        )


def main():
    """Require sealed stage one. Neither stage reads nominal lengths."""
    start = now()
    src = check_output(Path(sys.argv[1]))
    seal = Path(sys.argv[2]).resolve()
    meta = read(src / "holdout.json")
    assert read(seal)["holdout"] == digest(src / "holdout.json")
    assert meta["config"] == LOCK and meta["evidence"] == digest(src / "evidence.tsv")
    assert not (src / "predictions.tsv").exists()
    _, _, pod, prov = source_dirs()
    device = torch.device("cuda:0")
    assert torch.cuda.device_count() == 1
    properties = torch.cuda.get_device_properties(device)
    torch.cuda.set_per_process_memory_fraction(
        LOCK["gpu_cap_gib"] * 1024**3 / properties.total_memory, device
    )
    model, ck, _ = load_model(ARCHIVE)
    del ck
    model.requires_grad_(False).eval()
    assert model.parameter_counts()["trainable"] == 0
    stride = prov["head"]["poly_stride"]
    width = prov["joint_config"]["chunk_size_samples"]
    assert (
        stride == 6 and width == 12000 and prov["head"]["s_local_clamp"] == [4.0, 60.0]
    )
    data = pd.read_csv(src / "evidence.tsv", sep="\t", float_precision="round_trip")
    assert "nominal_length_nt" not in data and data.read_id.is_unique
    signals = read_signal(data, pod, prov, meta)
    rows = list(data.itertuples())
    valid = [r for r in rows if r.timing == "ok"]
    base = batch(model, [(signals[r.read_id], r.s_local) for r in valid], width)
    results = dict(zip([r.read_id for r in valid], base, strict=True))
    raw_predictions(rows, results, stride, src)
    n = positions(rows, signals, results, stride, model, width, src)
    info = dict(
        start=start,
        end=now(),
        n=n,
        n_valid=len(valid),
        command=sys.argv,
        seal=digest(seal),
        checkpoint=prov["sha256"]["checkpoint"],
        epoch=prov["epoch"],
        torch=torch.__version__,
        cuda=torch.version.cuda,
        physical=os.environ["CUDA_VISIBLE_DEVICES"],
        gpu=properties.name,
        peak=torch.cuda.max_memory_allocated(device),
        seed=prov["random_seed"],
        hashes={
            p.name: digest(p)
            for p in [
                Path(__file__),
                HERE / "endpoint.py",
                HOME.parent / "scripts/replay.py",
                src / "predictions.tsv",
                src / "frames.npz",
                src / "endpoint.tsv",
            ]
        },
    )
    with (src / "02.json").open("x") as file:
        json.dump(info, file, indent=2)
    speed_check(rows, signals, model, width, src)
    print("probe complete", now(), flush=True)


if __name__ == "__main__":
    main()

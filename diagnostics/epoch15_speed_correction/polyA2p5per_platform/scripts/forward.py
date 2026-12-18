"""Frozen epoch-15 raw-edge forward without opening the new label table."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from collect import ARCHIVE, HOME, SETTINGS, check_output, now, source_dirs, write
from locked import digest, read
from replay import load_model, predict, reader_for


def main():
    """Preserve every input status and archive only unpadded gate/rate values."""
    out = check_output(Path(sys.argv[1]))
    assert not (out / "predictions.tsv").exists()
    evidence = out / "evidence.tsv"
    meta = read(out / "collection.json")
    assert digest(evidence) == meta["evidence"]
    _, _, pod, prov = source_dirs()
    data = pd.read_csv(evidence, sep="\t", float_precision="round_trip")
    assert data.read_id.is_unique and "nominal_length_nt" not in data
    assert set(data.file) == set(SETTINGS["files"])
    assert torch.cuda.device_count() == 1
    device = torch.device("cuda:0")
    info = dict(
        start=now(),
        command=sys.argv,
        physical=os.environ["CUDA_VISIBLE_DEVICES"],
        gpu=torch.cuda.get_device_name(device),
        cuda=torch.version.cuda,
        python=sys.version,
        torch=torch.__version__,
        git=meta["git"],
        bonito=meta["bonito"],
        checkpoint=prov["sha256"]["checkpoint"],
        epoch=prov["epoch"],
        seed=prov["random_seed"],
        script=digest(__file__),
        replay=digest(HOME.parent / "scripts/replay.py"),
        batch=SETTINGS["batch"],
        evidence=meta["evidence"],
    )
    torch.cuda.set_per_process_memory_fraction(
        min(1, 2.8 * 1024**3 / torch.cuda.get_device_properties(device).total_memory),
        device,
    )
    model, ck, _ = load_model(ARCHIVE)
    del ck
    model.requires_grad_(False).eval()
    assert model.parameter_counts()["trainable"] == 0
    stride = prov["head"]["poly_stride"]
    width = prov["joint_config"]["chunk_size_samples"]
    assert stride == 6 and width == 12000 and prov["scalars"]["b_exit"] == 0
    batch = SETTINGS["batch"]
    predictions = []
    ids = []
    gate = []
    rates = []
    with reader_for(prov) as reader:
        for offset in range(0, len(data), batch):
            signals = []
            entries = []
            for row in data.iloc[offset : offset + batch].itertuples():
                result = dict(
                    read_id=row.read_id,
                    prediction_status="failure",
                    failure_reason=row.timing,
                )
                predictions.append(result)
                if row.timing != "ok":
                    continue
                path = (pod / row.pod5_file).resolve(strict=True)
                assert path.parent == pod and path.name.endswith(f"_{row.file}.pod5")
                try:
                    full = reader(path, row.read_id)
                    assert len(full) == row.end and torch.isfinite(full).all()
                    chunk = full[row.start : row.end]
                    assert len(chunk) == row.raw_samples and 0 < len(chunk) <= width
                    signals.append(
                        torch.nn.functional.pad(chunk, (0, width - len(chunk)))
                    )
                    entries.append((row, result))
                except (OSError, ValueError, KeyError) as exc:
                    result["failure_reason"] = str(exc)
            if not entries:
                continue
            x = torch.stack(signals)[:, None]
            mask = (
                torch.arange(width)[None, :]
                >= torch.tensor([r.raw_samples for r, _ in entries])[:, None]
            )
            speed = torch.tensor([r.s_local for r, _ in entries], dtype=torch.float32)
            for (row, result), (nt, status, g, r) in zip(
                entries, predict(model, x, mask, speed), strict=True
            ):
                assert len(g) == len(r) == (row.raw_samples + stride - 1) // stride
                result.update(
                    prediction_status="ok",
                    failure_reason="",
                    predicted_length_nt=nt,
                    shared_status=["poly_present", "zero_nt", "failure"][status],
                )
                ids.append(row.read_id)
                gate.append(g)
                rates.append(r)
            if offset % 200 == 0:
                print(now(), offset, "valid", len(ids), flush=True)
    write(out / "predictions.tsv", predictions)
    with (out / "frames.npz").open("xb") as f:
        np.savez_compressed(
            f,
            ids=np.array(ids),
            counts=np.array(list(map(len, gate))),
            gate=np.concatenate(gate),
            rate=np.concatenate(rates),
        )
    info.update(
        n=len(data),
        valid=len(ids),
        peak_allocated=torch.cuda.max_memory_allocated(device),
        predictions=digest(out / "predictions.tsv"),
        frames=digest(out / "frames.npz"),
        end=now(),
    )
    with (out / "forward.json").open("x") as stream:
        json.dump(info, stream, indent=2)
    print(info, flush=True)


if __name__ == "__main__":
    main()

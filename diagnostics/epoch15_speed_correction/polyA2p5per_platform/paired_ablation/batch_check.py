"""Independently replay the reference using the prior and current batch sizes."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from collect import check_output, now, source_dirs, write
from evaluate import read_cohort
from intervention import start
from locked import digest, read
from paired_data import HERE
from position_probe import GRID, heads, offsets, placed
from replay import DEVICE


@torch.no_grad()
def replay(model, valid, signals, size):
    """Use the baseline model only, passing through the original encoder modules."""
    enc = model.basecaller.encoder
    values = []
    for i in range(0, len(valid), size):
        block = valid.iloc[i : i + size]
        x = [signals[uid] for uid in block.read_id]
        sizes = [len(v) for v in x]
        lengths = torch.tensor(sizes, device=DEVICE)
        s = torch.tensor(block.s_local.tolist(), dtype=torch.float32, device=DEVICE)
        plan = offsets(sizes, 12000)
        results = {}
        for key in GRID:
            z = placed(x, plan[key], 12000, DEVICE)
            if key == "left":
                pad = torch.arange(12000, device=DEVICE)[None] >= lengths[:, None]
                y = model.forward_poly(z, pad, s_local=s)
            else:
                feat = enc.upsample(enc.transformer_encoder(enc.conv(z)))
                shift = torch.as_tensor(plan[key], device=DEVICE)
                y = heads(model, feat, shift, lengths, s)
            results[key] = y.length.length_nt.tolist()
            status = (y.location.status_logits + y.length.status_logits).argmax(-1)
            results[key + "_status"] = status.tolist()
        values.append(pd.DataFrame(dict(read_id=block.read_id.to_list(), **results)))
        if (i + len(x)) % 400 == 0:
            print(now(), "batch", size, i + len(x), flush=True)
    result = pd.concat(values, ignore_index=True)
    assert np.isfinite(result[list(GRID)].to_numpy()).all()
    return result


def run():
    """Seal both numerical checks separately from training and inference results."""
    root, src = [check_output(Path(p)) for p in sys.argv[1:3]]
    prior = check_output(HERE.parent / "encoder_position/outputs")
    base = read(prior / "run.json")
    current = read(root / "review/complete.json")
    assert base["batch"] == 4 and base["source"] == current["source"]
    assert digest(src / "holdout.json") == current["source"]
    out = check_output(root / "batch_check")
    out.mkdir(exist_ok=True)
    assert not (out / "checks.json").exists()
    info = dict(
        start=now(),
        command=sys.argv,
        script=digest(__file__),
        old=digest(prior / "run.json"),
        current=digest(root / "review/complete.json"),
        gpu=torch.cuda.get_device_name(0),
        device=os.environ["CUDA_VISIBLE_DEVICES"],
        torch=torch.__version__,
        cuda=torch.version.cuda,
        python=sys.version,
        files={},
    )
    model, ck, prov, _ = start()
    del ck
    assert prov["sha256"]["checkpoint"] == base["hashes"]["checkpoint"]
    _, _, pod, _ = source_dirs()
    _, valid, signals = read_cohort(src, pod, prov)
    assert len(valid) == 2096 and set(valid.file) == {7, 9, 11}
    for size in [4, 8]:
        path = out / f"batch_{size}.tsv"
        values = replay(model, valid, signals, size)
        write(path, values)
        info["files"][path.name] = digest(path)
    info.update(end=now(), peak=torch.cuda.max_memory_allocated())
    with (out / "checks.json").open("x") as stream:
        json.dump(info, stream, indent=2)
    print(now(), "batch check complete", flush=True)


if __name__ == "__main__":
    run()

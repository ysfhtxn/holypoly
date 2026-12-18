"""Single-GPU frozen forward and frame audit for matched cohorts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from locked import digest, fixed_config, read
from other_run import acquisition_ids
from transfer import now

from holypoly.models.joint_model import JointHolypolyModel
from holypoly.models.model import head_config_from_checkpoint, load_bonito_v5_model
from holypoly.training.data import Pod5SignalReader
from holypoly.training.engine import set_random_seed

DEVICE = torch.device("cuda:0")


def load_model(archive):
    """Check original model and provenance, then load a single designated GPU."""
    prov, _, _ = fixed_config(archive)
    assert (
        len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1
        and torch.cuda.device_count() == 1
    )
    for name in (
        "checkpoint",
        "bonito_weights",
        "model_config",
        "length_manifest",
        "sequence_manifest",
    ):
        assert digest(prov["files"][name]) == prov["sha256"][name]
    ck = torch.load(prov["files"]["checkpoint"], map_location="cpu", weights_only=False)
    assert (
        ck["epoch"] == 15
        and ck["joint_config"] == prov["joint_config"]
        and ck["loss_config"] == prov["loss"]
    )
    cfg = ck["joint_config"]
    set_random_seed(ck["random_seed"])
    model = JointHolypolyModel(
        load_bonito_v5_model(Path(cfg["model_dir"]), device=str(DEVICE)),
        unfreeze_last_layers=cfg["unfreeze_last_layers"],
        isolate_status_gradients=cfg.get("isolate_status_gradients", False),
        **head_config_from_checkpoint(ck),
    ).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    assert model.length_head_scalars() == prov["scalars"] and cfg["poly_stride"] == 6
    print(
        now(),
        "loaded",
        model.parameter_counts(),
        torch.cuda.get_device_name(0),
        flush=True,
    )
    return model, ck, prov


def run_info(out):
    """Record runtime and exact input archive."""
    out = out.resolve(strict=True)
    assert not out.is_relative_to(
        Path(os.environ["HOLYPOLY_DATA_ROOT"]).resolve(strict=True)
    )
    return dict(
        start=now(),
        command=sys.argv,
        output=str(out),
        physical=os.environ["CUDA_VISIBLE_DEVICES"],
        gpu=torch.cuda.get_device_name(0),
        python=sys.version,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        bonito=subprocess.check_output(
            ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
        ).strip(),
        scripts={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        archive=digest(out.parent / "01_validation/provenance.json"),
        protocol=digest(out.parents[1] / "FOLLOWUP_PROTOCOL.md"),
    )


def reader_for(prov):
    """Use the training normalization and bounded POD5 reader pool."""
    norm = prov["standardisation"]
    return Pod5SignalReader(
        signal_shift=norm["mean"], signal_scale=norm["stdev"], max_open_files=8
    )


@torch.no_grad()
def predict(model, signal, mask, speeds):
    """Input float32 [B,1,12000] and bool padding. Return validated unpadded frames."""
    s = speeds.to(DEVICE)
    pred = model.forward_poly(signal.to(DEVICE), mask.to(DEVICE), s_local=s)
    y = pred.length
    gate, rate, valid = y.frame_poly_prob, y.frame_rate, y.valid_mask
    assert torch.equal(valid, ~pred.feature_padding_mask)
    assert torch.equal(
        y.length_nt,
        6 / s.clamp(4, 60) * (gate.float() * rate.float() * valid.float()).sum(1),
    )
    assert torch.isfinite(y.length_nt).all()
    status = (pred.location.status_logits + y.status_logits).argmax(-1).tolist()
    g, r, m = [v.cpu().numpy() for v in (gate, rate, valid)]
    counts = ((~mask).sum(1) + 5) // 6
    for i, n in enumerate(counts.tolist()):
        assert np.array_equal(m[i], np.arange(len(m[i])) < n)
        yield float(y.length_nt[i]), status[i], g[i, :n].copy(), r[i, :n].copy()


def main():
    """Forward fresh candidates and the original 100 B 60-nt test reads."""
    out = Path(sys.argv[1]).resolve(strict=True)
    info = run_info(out)
    source = read(out / "collection.json")
    assert not (out / "forward.tsv").exists()
    prior = read(out.parent / "03_other_run/forward.json")
    model, _, prov = load_model(out.parent / "01_validation")
    model.requires_grad_(False)
    results = []
    ids, gate, rate = [], [], []
    with reader_for(prov) as reader:
        for name in ("A", "B"):
            path = out / f"{name}_audit.tsv"
            assert digest(path) == source[name]["sha"]
            df = pd.read_csv(path, sep="\t", float_precision="round_trip")
            df = df.loc[
                df.cohort.eq("fresh")
                | (df.cohort.eq("old") & df.nominal_length_nt.eq(60))
            ]
            pod = Path(source[name]["pod"]).resolve(strict=True)
            assert not out.is_relative_to(pod)
            paths = {
                f: (pod / f).resolve(strict=True) for f in df.pod5_file_id.unique()
            }
            assert all(p.parent == pod for p in paths.values())
            acq = acquisition_ids(paths.values())
            assert acq and acq.issubset(
                prior["training_acquisitions" if name == "A" else "other_acquisitions"]
            )
            info[name] = dict(acquisitions=sorted(acq), sha=source[name]["sha"])
            for start in range(0, len(df), 16):
                rows = []
                x = []
                for e in df.iloc[start : start + 16].itertuples():
                    result = dict(
                        read_id=e.read_id,
                        prediction_status="failure",
                        failure_reason=e.timing,
                    )
                    results.append(result)
                    if e.timing != "ok":
                        continue
                    try:
                        data = reader(paths[e.pod5_file_id], e.read_id)
                        assert len(data) == e.end and torch.isfinite(data).all()
                        chunk = data[int(e.start) : int(e.end)]
                        assert 0 < len(chunk) == e.raw_samples <= 12000
                        x.append(
                            torch.nn.functional.pad(chunk, (0, 12000 - len(chunk)))
                        )
                        rows.append((e, result))
                    except (OSError, ValueError, KeyError) as exc:
                        result["failure_reason"] = str(exc)
                if rows:
                    mask = (
                        torch.arange(12000)[None, :]
                        >= torch.tensor([e.raw_samples for e, _ in rows])[:, None]
                    )
                    speeds = torch.tensor(
                        [e.s_local for e, _ in rows], dtype=torch.float32
                    )
                    for (e, result), (nt, status, g, r) in zip(
                        rows,
                        predict(model, torch.stack(x)[:, None], mask, speeds),
                        strict=True,
                    ):
                        result.update(
                            prediction_status="ok",
                            failure_reason="",
                            original=nt,
                            status=status,
                        )
                        if e.nominal_length_nt == 60:
                            ids.append(e.read_id)
                            gate.append(g)
                            rate.append(r)
                if start % 160 == 0:
                    print(now(), name, start, len(df), flush=True)
    predictions = pd.DataFrame(results)
    old = pd.read_csv(out.parent / "03_other_run/predictions.tsv", sep="\t")
    both = predictions.merge(old, on="read_id", validate="1:1")
    assert len(both) == 100
    diff = float((both.original_x - both.original_y).abs().max())
    info.update(
        n=len(results),
        success=int(predictions.prediction_status.eq("ok").sum()),
        max_diff_old_nt=diff,
        peak_allocated=torch.cuda.max_memory_allocated(),
        end=now(),
    )
    print("comparison", diff, "ok", info["success"], flush=True)
    predictions.to_csv(out / "forward.tsv", sep="\t", index=False, mode="x")
    with (out.parent / "06_sixty_audit/frames.npz").open("xb") as f:
        np.savez_compressed(
            f,
            ids=np.array(ids),
            counts=np.array(list(map(len, gate))),
            gate=np.concatenate(gate),
            rate=np.concatenate(rate),
        )
    with (out / "forward.json").open("x") as f:
        json.dump(info, f, indent=2)
    assert diff < 0.001


if __name__ == "__main__":
    main()

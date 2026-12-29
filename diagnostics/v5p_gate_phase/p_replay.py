"""Optional frozen D10 nearest Rate replay. No optimizer, training or test split."""

import json
from types import SimpleNamespace

import numpy as np
import torch
from cohort import CLASSES, NT, check
from e_replay import restore, verify
from measures import check_prediction
from mechanism import utc
from n_training import frozen, project
from p_metrics import NEAREST, pair_index
from paired import cached_chunks
from probe import checked
from run import write_json

from holypoly.models.t1_rate import T1Rate


def load_projection(job, model, device):
    """Bind the verified V5-N local Rate projection to its exact D10 endpoint."""
    path = checked(job.nroot, NEAREST + "/rate.pt", job.nreceipt)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    width = model.length_head.projection[0].normalized_shape[0]
    check(
        saved["version"] == "v5n-rate-only-v1"
        and saved["base"] == "d10"
        and saved["endpoint"] == job.endpoints["d10"]
        and saved["head"] == job.head
        and saved["rate_width"] == width
        and saved["spec"] == job.spec
        and saved["global_step"] == job.rate_steps
        # The checkpoint keeps integer nt keys, training_config.json uses strings.
        and json.loads(json.dumps(saved["sampling"])) == job.rate_sampling
        and saved["scale"] == job.plan["settings"]["rules"]["speed_log_sd_limit"],
        "different V5-N Rate projection",
    )
    rate = T1Rate(width, job.spec["mode"], saved["scale"])
    rate.load_state_dict(saved["model_state_dict"], strict=True)
    return SimpleNamespace(
        spec=job.spec, rate=rate.to(device).eval().requires_grad_(False)
    )


@torch.no_grad()
def nearest_increment(job, device):
    """Recover exact nt gain for full odd compensation, retaining the unpaired tail."""
    rows = job.refs["d10"]
    local = job.rates[NEAREST]
    width = job.plan["settings"]["chunk_size_samples"]
    inputs = cached_chunks(job.src, job.entries, rows, width)
    model = restore(job, "d10", device)
    arm = load_projection(job, model, device)
    near = local.s_nearest2.to_dict()
    batch = job.plan["batch"]
    values = []
    for start in range(0, len(rows), batch):
        part = rows.iloc[start : start + batch]
        signal = torch.from_numpy(inputs[start : start + batch, None, :]).to(device)
        lengths = (part.chunk_end_sample - part.chunk_start_sample).to_numpy()
        padding = (
            torch.arange(signal.shape[-1], device=device)[None, :]
            >= torch.tensor(lengths, device=device)[:, None]
        )
        data = SimpleNamespace(
            signal=signal,
            raw_padding_mask=padding,
            s_local=torch.tensor(
                part.s_local.to_numpy(), dtype=torch.float32, device=device
            ),
            read_ids=tuple(part.index),
        )
        shared = frozen(model, data, near)
        out = shared.output
        verify(out, part.valid_frames.to_numpy(), part.alpha.iloc[0])
        logits = out.location.status_logits + out.length.status_logits
        check(
            np.array_equal(
                np.asarray(CLASSES)[logits.argmax(1).cpu().numpy()], part.shared_status
            )
            and np.allclose(shared.speed.cpu().numpy(), part.s_used, rtol=1e-7),
            "D10 status or speed drift",
        )
        estimate, rate = project(arm, shared)
        for current, historical in [
            (out.length.length_nt, part.predicted_nt),
            (estimate, local.loc[part.index, "predicted_nt"]),
        ]:
            check_prediction(
                historical.to_numpy(), current.cpu().numpy(), part[NT].to_numpy(), 10
            )
        mask = out.length.valid_mask
        values.append(
            torch.stack((out.length.frame_poly_prob[mask], rate[mask]), 1)
            .float()
            .cpu()
            .numpy()
        )
        if start % (100 * batch) == 0 or start + len(part) == len(rows):
            print(utc(), "D10 nearest", start + len(part), "/", len(rows))
    actual, rate = np.concatenate(values).T
    gate = job.gates["d10"].astype(float)
    edges, offsets, i = pair_index(rows.valid_frames.to_numpy(np.int64))
    check(
        np.allclose(actual, gate, atol=1e-5, rtol=0)
        and np.array_equal(rate[i], rate[i + 1]),
        "D10 Gate drift or T1 frame-pair mismatch",
    )
    unit = job.stride / rows.s_used
    baseline = unit * np.add.reduceat(gate * rate, edges[:-1])
    check_prediction(
        local.predicted_nt.to_numpy(), baseline.to_numpy(), rows[NT].to_numpy(), 10
    )
    delta = unit * np.add.reduceat(
        np.maximum(gate[i] - gate[i + 1], 0) * rate[i + 1], offsets[:-1]
    )
    np.savez_compressed(
        job.out / "p4_nearest_rate.npz",
        read_ids=np.asarray(rows.index, dtype=str),
        offsets=edges,
        rate=rate,
    )
    write_json(
        job.out / "nearest_replay.json",
        dict(
            n=len(rows),
            steps=job.rate_steps,
            max_gate_delta=float(np.max(abs(gate - actual))),
            max_nt_delta=float(abs(baseline - local.predicted_nt).max()),
            status_changed=0,
            rate_sha256=job.nreceipt["sha256"][NEAREST + "/rate.pt"],
        ),
    )
    return delta

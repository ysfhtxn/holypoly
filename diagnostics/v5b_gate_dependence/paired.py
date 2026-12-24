"""Frozen, aligned read and component comparisons for the two trained variants."""

from itertools import permutations, product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from cohort import FILE, NT, check, sha
from measures import check_prediction, save_table

MODELS = ("original", "holdout100")
TARGETS = (60, 80, 100, 150)


def select(df, batch, blocks, seed):
    """Sample whole archived validation batches, without using predictions."""
    rng = np.random.default_rng(seed)
    values = df[NT].to_numpy()
    full = values[: len(values) // batch * batch].reshape(-1, batch)
    picks = []
    for nt in TARGETS:
        pool = np.flatnonzero((full == nt).all(axis=1))
        n = blocks * (3 if nt == 150 else 1)
        check(len(pool) >= n, f"too few complete batches at {nt} nt")
        picks.extend(rng.choice(pool, n, replace=False))
    positions = np.sort(picks)[:, None] * batch + np.arange(batch)
    return df.iloc[positions.ravel()].copy()


def cached_chunks(source, entries, rows, width):
    """Gather only requested validation chunks from uncompressed np.savez caches.

    Signal is standardized float32. Slice raw samples [start,end), then zero pad.
    Seek monotonically within a file. Never construct the full signal array.
    """
    inputs = np.zeros((len(rows), width), dtype=np.float32)
    found = set()
    for entry in entries:
        wanted = rows[rows[FILE] == Path(entry["path"]).name]
        if not len(wanted):
            continue
        name = entry["name"]
        path = source / "cache" / name
        check(
            Path(name).name == name
            and path.resolve() == path
            and sha(path) == entry["sha256"],
            f"changed signal cache {name}",
        )
        with np.load(path, allow_pickle=False) as saved:
            ids = pd.Index(saved["read_ids"])
            offsets = saved["offsets"]
        check(
            ids.is_unique
            and len(ids) == entry["count"]
            and len(offsets) == len(ids) + 1
            and offsets[0] == 0
            and (np.diff(offsets) > 0).all(),
            "bad cache index",
        )
        idx = ids.get_indexer(wanted.index)
        check((idx >= 0).all(), "validation ID missing from cache")
        with ZipFile(path) as z, z.open("signal.npy") as stream:
            fmt = np.lib.format
            check(fmt.read_magic(stream) == (1, 0), "unexpected npy version")
            shape, _, dtype = fmt.read_array_header_1_0(stream)
            start = stream.tell()
            check(
                shape == (offsets[-1],) and dtype == np.float32, "invalid signal layout"
            )
            for k in np.sort(idx):
                uid = ids[k]
                row = rows.loc[uid]
                first, last = int(row.chunk_start_sample), int(row.chunk_end_sample)
                n = last - first
                check(
                    uid not in found
                    and 0 <= first < last == offsets[k + 1] - offsets[k]
                    and n <= width,
                    "invalid chunk or duplicate ID",
                )
                stream.seek(start + int(offsets[k] + first) * dtype.itemsize)
                data = stream.read(n * dtype.itemsize)
                check(len(data) == n * dtype.itemsize, "short signal")
                inputs[rows.index.get_loc(uid), :n] = np.frombuffer(data, dtype=dtype)
                found.add(uid)
    check(
        found == set(rows.index) and np.isfinite(inputs).all(),
        "incomplete replay inputs",
    )
    return inputs


def restore(source, tag, receipt, plan, device):
    """Use the trusted full checkpoint including its Bonito architecture and weights."""
    import torch
    from bonito.util import load_symbol, set_config_defaults
    from frames import serializable

    from holypoly.models.model import HolypolyModel, head_config_from_checkpoint

    key = f"training/{tag}/final.pt"
    path = source / key
    check(
        path.resolve() == path and sha(path) == receipt["sha256"][key],
        "checkpoint digest drift",
    )
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    head = head_config_from_checkpoint(saved)
    cfg = saved["joint_config"]["length_limits"]
    check(
        cfg["variant"] == tag
        and cfg["validation"]["length_validation"] == plan["order"]
        and saved["global_step"] == plan["global_step"]
        and saved["random_seed"] == plan["training_seed"]
        and saved["model_config"]["standardisation"] == plan["standardisation"]
        and serializable(head) == plan["model_config"],
        "checkpoint configuration drift",
    )
    config = set_config_defaults(saved["model_config"])
    model = HolypolyModel(load_symbol(config, "Model")(config), **head)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.to(device).requires_grad_(False).eval()


def cross_gate(models, outputs, valid):
    """Return [B] Gate means for each encoder, TCN, Gate-projection combination."""
    import torch

    from holypoly.models.tcn_heads import _encode

    result = {}
    for i, j in product(range(2), repeat=2):
        head = models[j].length_head
        h = _encode(head.projection, head.blocks, outputs[i].encoder_features, ~valid)
        for k, model in enumerate(models):
            gate = model.length_head.gate_proj(h).squeeze(-1).sigmoid()
            if i == j == k:
                check(
                    torch.allclose(
                        gate[valid], outputs[i].length.frame_poly_prob[valid]
                    ),
                    "unmixed Gate failed reconstruction",
                )
            result[f"gate_{i}{j}{k}"] = (
                ((gate * valid).sum(1) / valid.sum(1)).cpu().numpy()
            )
    return result


def mix(gates, rates, alphas, unit):
    """Cross Gate, normalized local Rate shape and global alpha on the same frames."""
    result = {}
    for i, j, k in product(range(2), repeat=3):
        result[f"nt_{i}{j}{k}"] = (
            unit * np.dot(gates[i], rates[j] / alphas[j]) * alphas[k]
        )
    return result


def contributions(values, prefix, labels):
    """Average the effects over all six orders of switching the three components."""
    base = values[prefix + "_000"]
    effects = pd.DataFrame(0.0, index=values.index, columns=labels)
    for order in permutations(range(3)):
        bits = ["0"] * 3
        prev = base
        for index in order:
            bits[index] = "1"
            current = values[prefix + "_" + "".join(bits)]
            effects[labels[index]] += (current - prev) / 6
            prev = current
    check(
        np.allclose(effects.sum(axis=1), values[prefix + "_111"] - base, atol=1e-6),
        "swap decomposition does not close",
    )
    return values.join(effects)


def paired_batch(models, rows, inputs, refs, head, device):
    """Replay both forwards once. Retain read-level, valid-frame, and swap tables."""
    import torch

    x = torch.from_numpy(inputs).unsqueeze(1).to(device)
    sizes = (rows.chunk_end_sample - rows.chunk_start_sample).to_numpy()
    pad = (
        torch.arange(inputs.shape[1], device=device)[None, :]
        >= torch.tensor(sizes, device=device)[:, None]
    )
    local = torch.tensor(rows.s_local.to_numpy(), device=device, dtype=torch.float32)
    outputs = [m.forward_poly(x, pad, s_local=local) for m in models]
    valid = outputs[0].length.valid_mask
    lengths = rows.valid_frames.to_numpy(dtype=int)
    expected = np.arange(valid.shape[1])[None, :] < lengths[:, None]
    check(np.array_equal(valid.cpu().numpy(), expected), "archive frame mismatch")
    replay = []
    for tag, out in zip(MODELS, outputs, strict=True):
        y = out.length
        ref = refs[tag].loc[rows.index]
        check(
            torch.equal(valid, y.valid_mask)
            and torch.equal(valid, ~out.feature_padding_mask),
            "unaligned frames",
        )
        pred = y.length_nt.cpu().numpy()
        check_prediction(ref.predicted_nt.to_numpy(), pred, rows[NT].to_numpy(), 10)
        gate = y.frame_poly_prob.cpu().numpy().astype(float)
        rate = y.frame_rate.cpu().numpy().astype(float)
        check(
            np.allclose((gate * expected).sum(1), ref.gate_sum, rtol=0, atol=0.01)
            and np.allclose(float(y.alpha), ref.alpha, atol=1e-6),
            "Gate sum or alpha drift",
        )
        replay.append((gate, rate, float(y.alpha), pred))
    cross = pd.DataFrame(
        cross_gate(models, outputs, valid), index=rows.index, dtype=float
    )
    gate_rows, swaps = [], []
    stride = head["poly_stride"]
    for i, row in enumerate(rows.itertuples()):
        n = lengths[i]
        g, r, a, p = zip(
            *[(x[i, :n], y[i, :n], z, v[i]) for x, y, z, v in replay], strict=True
        )
        unit = stride / np.clip(row.s_local, *head["s_local_clamp"])
        mixed = mix(g, r, a, unit)
        check(
            np.allclose([mixed["nt_000"], mixed["nt_111"]], p, atol=0.001, rtol=1e-5),
            "unmixed length failed reconstruction",
        )
        swaps.append(mixed)
        frames = np.arange(n)
        start = row.chunk_start_sample + stride * frames
        gate_rows.append(
            pd.DataFrame(
                dict(
                    read_id=row.Index,
                    frame=frames,
                    start_sample=start,
                    end_sample=np.minimum(start + stride, row.chunk_end_sample),
                    third=np.minimum(2, 3 * frames // n),
                    gate_0=g[0],
                    gate_1=g[1],
                    gate_delta=g[1] - g[0],
                    rate_0=r[0],
                    rate_1=r[1],
                )
            )
        )
    return (
        pd.concat(gate_rows, ignore_index=True),
        cross,
        pd.DataFrame(swaps, index=rows.index),
    )


def archive_comparison(refs):
    """Compare both complete archives with the holdout status explicitly labelled."""
    results = []
    for tag, df in refs.items():
        for nt, part in df.groupby(NT):
            delta = part.predicted_nt - nt
            results.append(
                dict(
                    model=tag,
                    nominal_length_nt=nt,
                    n=len(part),
                    held_out=(tag == MODELS[1] and nt == 150),
                    mean_prediction=part.predicted_nt.mean(),
                    bias_nt=delta.mean(),
                    mean_abs_nt=delta.abs().mean(),
                    within10_pct=100 * delta.abs().le(10).mean(),
                    mean_gate=(part.gate_sum / part.valid_frames).mean(),
                    rate_nt=part.rate_correction_nt.mean(),
                )
            )
    return pd.DataFrame(results)


def replay(source, receipt, plan, panel, refs, entries, out, device):
    """P0/P1/P3 share both forwards. Summaries always weight reads equally."""
    import torch

    inputs = cached_chunks(
        source, entries, panel, plan["settings"]["chunk_size_samples"]
    )
    models = [restore(source, tag, receipt, plan, device) for tag in MODELS]
    batch = plan["batch"]
    pieces = []
    with torch.no_grad():
        for k in range(0, len(panel), batch):
            sl = slice(k, k + batch)
            pieces.append(
                paired_batch(
                    models,
                    panel.iloc[sl],
                    inputs[sl],
                    refs,
                    plan["model_config"],
                    device,
                )
            )
            print("Paired replay", k + batch, "/", len(panel))
    frames, cross, mixed = [pd.concat(series) for series in zip(*pieces, strict=True)]
    cut = plan["gate_cut"]
    frames["closed"] = (frames.gate_0 >= cut) & (frames.gate_1 < cut)
    frames["opened"] = (frames.gate_0 < cut) & (frames.gate_1 >= cut)
    save_table(frames, out / "p0_frames.tsv")
    metrics = ["gate_0", "gate_1", "gate_delta", "closed", "opened"]
    by_read = (
        frames.groupby(["read_id", "third"])[metrics]
        .mean()
        .reset_index()
        .join(panel[NT], on="read_id")
    )
    groups = by_read.groupby([NT, "third"])
    summary = groups[metrics].mean().join(groups.size().rename("n"))
    save_table(summary.reset_index(), out / "p0_thirds.tsv")
    print("p0", summary.round(4).to_string())
    cross = contributions(
        cross, "gate", ["encoder_delta", "tcn_delta", "projection_delta"]
    )
    mixed = contributions(
        mixed, "nt", ["gate_delta_nt", "local_rate_delta_nt", "alpha_delta_nt"]
    )
    for name, values in (("p1", cross), ("p3", mixed)):
        check(np.isfinite(values.to_numpy()).all(), "nonfinite probe")
        joined = panel[[NT, "valid_frames"]].join(values, validate="one_to_one")
        save_table(joined.reset_index(), out / f"{name}_reads.tsv")
        group = joined.groupby(NT)
        summary = group[values.columns.tolist()].mean().join(group.size().rename("n"))
        save_table(summary.reset_index(), out / f"{name}_summary.tsv")
        print(name, summary.round(3).to_string())

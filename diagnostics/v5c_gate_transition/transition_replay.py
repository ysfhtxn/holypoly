"""Paired duration grid, margin factorial and standardized signal interventions."""

import json

import numpy as np
import pandas as pd
import torch
from cohort import NT, check
from duration_replay import COMMON, METRICS, PAIR, SIZE, effect, outcome
from insertions import GRID, observe
from measures import save_table
from replay import inputs
from transition_layers import FIELDS, patches
from transition_pairs import HIGH, LOW, STEP
from window_metrics import ID, publish
from window_replay import restore

CROSS = (240, 320, 400)
EXTRA = (0, 768, 1536, 3072, 6144)
TARGETS = tuple(range(LOW, HIGH + 1, STEP))
SPECTRAL = ("mean", "variance", "spectrum", "phase", "mean_variance", "background")
SWEEP = [
    "valid_frames",
    "raw_ms",
    "equivalent_nt",
    "prediction_nt",
    "template_nt",
    "template_gap_nt",
    "close_1nt",
    "gate_fraction",
    "gate_mean",
    "step_response",
    "step_decreased",
    "zero",
    "failure",
]


def verify_grid(job):
    """Confirm all edits fit before reading any cached signal or endpoint."""
    width = job.plan["settings"]["chunk_size_samples"]
    check(
        width % PAIR == 0
        and max(CROSS) * GRID + max(EXTRA) <= width
        and max(TARGETS) * GRID <= width,
        "insufficient input width",
    )
    for row in job.panel.join(job.design).itertuples():
        left, right = max(json.loads(row.matching_spans), key=lambda s: s[1] - s[0])
        removed = max(0, row.compact - LOW * GRID)
        start = row.target - (removed // (2 * PAIR)) * PAIR
        check(
            left <= row.chunk_start_sample + min(start, row.target - SIZE)
            and row.chunk_start_sample + max(start + removed, row.target + SIZE)
            <= right,
            "edit leaves the provisional platform",
        )
    print(
        "Time sweep", len(TARGETS), "points, padding factorial", len(CROSS) * len(EXTRA)
    )


def resize(rows, x, target):
    """Preserve paired frame phase and both ends, retaining each native partial tail."""
    check(target in TARGETS and target * GRID <= x.shape[1], "unsupported target")
    y = np.zeros_like(x)
    shifts = target * GRID - rows.compact.to_numpy()
    lengths = rows.original_samples.to_numpy() + shifts
    cuts = []
    for i, row in enumerate(rows.itertuples()):
        n = row.original_samples
        d = int(shifts[i])
        center = row.target
        if d >= 0:
            donor = x[i, center - SIZE : center]
            y[i, :center] = x[i, :center]
            y[i, center : center + d] = np.resize(donor, d)
            y[i, center + d : n + d] = x[i, center:n]
            cuts.append(center + d)
        else:
            start = center - ((-d) // (2 * PAIR)) * PAIR
            check(0 <= start <= n + d, "bad deletion")
            y[i, :start] = x[i, :start]
            y[i, start : n + d] = x[i, start - d : n]
            cuts.append(start)
    return y, lengths, np.array(cuts)


def readout(rows, obs, n, tag, target, alpha):
    """Compute the same template as stage IV on the *edited* valid frames."""
    frames = (n + GRID - 1) // GRID
    expected = frames if tag == "c2" else frames // 2
    unit = rows.nt_per_unit.to_numpy()
    template = expected * alpha * unit
    mass = np.array([g.sum() for g, _ in obs.frames])
    check(
        np.allclose(alpha * unit * mass, obs.values, atol=0.01, rtol=0),
        "sweep integral drift",
    )
    return pd.DataFrame(
        {
            ID: rows.index,
            NT: rows[NT].to_numpy(),
            "model": tag,
            "target": target,
            "valid_frames": frames,
            "samples": n,
            "raw_ms": 1000 * n / rows.sample_rate_hz.to_numpy(),
            "sample_delta": n - rows.original_samples.to_numpy(),
            "equivalent_nt": n * unit / GRID,
            "prediction_nt": obs.values,
            "template_nt": template,
            "template_gap_nt": abs(obs.values - template),
            "close_1nt": abs(obs.values - template) <= 1,
            "gate_fraction": mass / expected,
            "gate_mean": mass / frames,
            "status": obs.calls,
            "zero": obs.calls == "zero_nt",
            "failure": obs.calls == "failure",
        }
    )


def curves(model, rows, x, speed, tag, stages, parts):
    """Cross the same valid samples with different zero suffixes, reusing full width."""
    alpha = model.length_head_scalars()["alpha"]
    for target in TARGETS if "p1" in stages else CROSS:
        raw, n, _ = resize(rows, x, target)
        ref = observe(model, raw, n, speed)
        if "p1" in stages:
            parts["p1"].append(readout(rows, ref, n, tag, target, alpha))
        if "p2" not in stages or target not in CROSS:
            continue
        for extra in EXTRA:
            width = target * GRID + extra
            obs = observe(model, raw[:, :width].copy(), n, speed)
            values = [
                outcome(row, ref.values[i], obs.values[i], ref.calls[i], obs.calls[i])
                for i, row in enumerate(rows.itertuples())
            ]
            parts["p2"].append(
                pd.DataFrame(values).assign(
                    model=tag,
                    target=target,
                    extra_samples=extra,
                    padding_samples=width - n,
                    width=width,
                    valid_frames=(n + GRID - 1) // GRID,
                    equivalent_nt=n * rows.nt_per_unit.to_numpy() / GRID,
                )
            )


def treatments(poly, background):
    """Change moments or Fourier features of a fixed window, in standardized units."""
    a, b = poly.astype(float), background.astype(float)
    check(
        a.shape == b.shape
        and a.ndim == 2
        and a.shape[1] == SIZE
        and np.isfinite(a).all()
        and np.isfinite(b).all(),
        "bad signal controls",
    )
    ma, mb = a.mean(1, keepdims=True), b.mean(1, keepdims=True)
    sa, sb = a.std(1, keepdims=True), b.std(1, keepdims=True)
    check((sa > 0).all() and (sb > 0).all(), "constant donor")
    fa, fb = (
        np.fft.rfft((v - m) / s, axis=1) for v, m, s in ((a, ma, sa), (b, mb, sb))
    )

    def combine(magnitude, phase):
        """Transfer non-DC spectral shape while restoring the Poly mean and SD."""
        freq = np.abs(magnitude) * np.exp(1j * np.angle(phase))
        freq[:, 0] = 0
        return ma + sa * np.fft.irfft(freq, n=SIZE, axis=1)

    return dict(
        mean=a - ma + mb,
        variance=ma + (a - ma) * (sb / sa),
        spectrum=combine(fb, fa),
        phase=combine(fa, fb),
        mean_variance=mb + (a - ma) * (sb / sa),
        background=b,
    )


def signal_controls(model, rows, x, head, speed, base, tag, reference):
    """Anchor the background edit to its stage IV counterpart."""
    window = rows.target.to_numpy()
    source = np.stack([x[i, k : k + SIZE] for i, k in enumerate(window)])
    for name, block in treatments(source, head[:, :SIZE]).items():
        y = x.copy()
        for i, k in enumerate(window):
            y[i, k : k + SIZE] = block[i]
        obs = observe(model, y, rows.original_samples.to_numpy(), speed)
        if name == "background":
            anchor = reference.loc[tag].loc[rows.index]
            check(
                np.allclose(obs.values, anchor.predicted_nt, atol=0.01, rtol=0)
                and np.array_equal(obs.calls, anchor.new_status)
                and np.array_equal(
                    rows.chunk_start_sample + window, anchor.edit_start_sample
                ),
                "stage IV background drift",
            )
        records = [
            effect(row, base, i, obs, i, window[i], None)
            for i, row in enumerate(rows.itertuples())
        ]
        yield pd.DataFrame(records).assign(
            model=tag,
            condition=name,
            original_mean=source.mean(1),
            original_sd=source.std(1),
            changed_mean=block.mean(1),
            changed_sd=block.std(1),
        )


def departures(df):
    """Describe nonmonotonic departures from the template on the sampled grid."""
    rows = []
    for (model, uid), group in df.groupby(["model", ID]):
        check(tuple(group.target) == TARGETS, "incomplete duration sweep")
        near = group.close_1nt.to_numpy()
        far = group.loc[~near, "valid_frames"]
        last = np.flatnonzero(near)
        start = last[-1] + 1 if len(last) else 0
        rows.append(
            {
                ID: uid,
                "model": model,
                NT: group[NT].iloc[0],
                "first_gap_gt1_frame": far.min(),
                "sustained_gap_gt1_frame": group.valid_frames.iloc[start]
                if start < len(group)
                else np.nan,
                "reentries": int(np.sum(~near[:-1] & near[1:])),
                "starts_outside": not near[0],
                "ends_outside": not near[-1],
            }
        )
    return pd.DataFrame(rows)


def outputs(job, parts):
    """Summarize slopes, padding interactions and component changes."""
    keys = ["model", ID]
    for stage, blocks in parts.items():
        df = pd.concat(blocks, ignore_index=True)
        if stage == "p1":
            df = df.sort_values([*keys, "target"])
            grouped = df.groupby(keys)
            df["step_response"] = (
                grouped.prediction_nt.diff() / grouped.equivalent_nt.diff()
            )
            df["step_decreased"] = (
                df.step_response.lt(0).where(df.step_response.notna()).astype(float)
            )
            check(df.step_response.isna().equals(df.target.eq(LOW)), "broken sweep")
            save_table(departures(df), job.out / "p1_crossings.tsv")
            cols, metrics = ["target"], SWEEP
        elif stage == "p2":
            df = df.sort_values([*keys, "extra_samples", "target"])
            grouped = df.groupby([*keys, "extra_samples"])
            df["step_response"] = (
                grouped.predicted_nt.diff() / grouped.equivalent_nt.diff()
            )
            df["interaction_nt"] = grouped.delta_nt.diff()
            cols = ["target", "extra_samples"]
            metrics = [
                *COMMON,
                "predicted_nt",
                "native_nt",
                "padding_samples",
                "step_response",
                "interaction_nt",
            ]
        elif stage == "p3":
            cols, metrics = ["layer"], FIELDS
        else:
            check(set(df.condition) == set(SPECTRAL), "missing signal controls")
            cols, metrics = ["condition"], METRICS
        check(
            df.groupby(["model", *cols]).size().eq(len(job.panel)).all()
            and set(df.model) == {k for k, _ in job.arms},
            "incomplete stage " + stage,
        )
        publish(job.out, stage, df, ["model", *cols], metrics)


@torch.no_grad()
def replay(job, device):
    """Read the signal cache once and restore the verified endpoints serially."""
    width = job.plan["settings"]["chunk_size_samples"]
    x, head = inputs(job.src, job.entries, job.panel, width, GRID)
    check(np.isfinite(x).all() and np.isfinite(head).all(), "nonfinite cached signals")
    batch = job.plan["batch"]
    panel = job.panel.join(job.design)
    parts = {s: [] for s in job.stages if s in ("p1", "p2", "p3", "p4")}
    for tag, mode in job.arms:
        model = restore(job, tag, mode, device)
        check(
            model.basecaller.stride == GRID
            and model.basecaller.encoder.upsample.scale_factor == 2,
            "changed encoder grid",
        )
        for start in range(0, len(panel), batch):
            sl = slice(start, start + batch)
            rows = panel.iloc[sl]
            raw = x[sl]
            speed = torch.tensor(
                rows.s_local.to_numpy(), device=device, dtype=torch.float32
            )
            base = observe(model, raw, rows.original_samples.to_numpy(), speed)
            ref = job.full.loc[rows.index]
            check(
                np.allclose(base.values, ref[tag + "_nt"], atol=0.01, rtol=0)
                and np.array_equal(base.calls, ref[tag + "_status"])
                and np.allclose(
                    [g.sum() for g, _ in base.frames],
                    ref[tag + "_gate_frames"],
                    atol=0.01,
                    rtol=0,
                ),
                "native endpoint drift",
            )
            if "p1" in parts or "p2" in parts:
                curves(model, rows, raw, speed, tag, job.stages, parts)
            if "p3" in parts:
                low = resize(rows, raw, CROSS[0])
                high = resize(rows, raw, CROSS[-1])
                parts["p3"].append(
                    patches(model, rows, speed, low, high).assign(model=tag)
                )
            if "p4" in parts:
                parts["p4"].extend(
                    signal_controls(
                        model, rows, raw, head[sl], speed, base, tag, job.background
                    )
                )
            print(tag, start + len(rows), "/", len(panel))
        del model
    outputs(job, parts)

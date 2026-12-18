"""Compute paired read and seed contrasts with predeclared weak-label safeguards."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import check_output, now, write
from evaluate import FIELDS, POSITIONS, RUNS
from locked import digest, read
from paired_data import CFG, HERE, signature

NT = "nominal_length_nt"
UID = "read_id"
# First five columns use the matching inference denominator, plus a zero-step half.
VARIANTS = (
    "zero",
    "A",
    "B",
    "C",
    "D",
    "zero_half",
    "A_half",
    "B_half",
    "C_raw",
    "D_raw",
)
CONTRASTS = {
    "position_original": {"B": 1, "A": -1},
    "position_half": {"D": 1, "C": -1},
    "speed_left": {"C": 1, "A": -1},
    "speed_augmented": {"D": 1, "B": -1},
    "position_main": {"D": 0.5, "C": -0.5, "B": 0.5, "A": -0.5},
    "speed_main": {"D": 0.5, "C": 0.5, "B": -0.5, "A": -0.5},
    "interaction": {"D": 1, "C": -1, "B": -1, "A": 1},
    "C_vs_A_same_half": {"C": 1, "A_half": -1},
    "D_vs_B_same_half": {"D": 1, "B_half": -1},
    "C_vs_A_same_raw": {"C_raw": 1, "A": -1},
    "D_vs_B_same_raw": {"D_raw": 1, "B": -1},
    "D_vs_A": {"D": 1, "A": -1},
    "D_vs_zero_half": {"D": 1, "zero_half": -1},
    "C_vs_zero_half": {"C": 1, "zero_half": -1},
    **{
        arm + "_vs_zero": {arm: 1, "zero": -1}
        for arm in ["A", "B", "C", "D", "zero_half"]
    },
}
NBOOT = CFG["draws"]


def predictions(folder, src):
    """Load sealed predictions only after all model and ID hashes agree."""
    info = read(folder / "complete.json")
    assert info["code"] == digest(HERE / "evaluate.py")
    assert info["runs"] == RUNS and info["positions"] == list(POSITIONS)
    assert info["fields"] == list(FIELDS)
    assert info["panel"] == digest(folder.parent / "runs/completed.json")
    assert info["source"] == digest(src / "holdout.json")
    inputs = read(src / "holdout.json")
    evidence, targets = [], []
    for key in ["evidence", "labels"]:
        path = src / (key + ".tsv")
        assert inputs[key] == digest(path)
        frame = pd.read_csv(path, sep="\t", float_precision="round_trip")
        if key == "evidence":
            evidence = frame
        else:
            targets = frame
    assert evidence.read_id.equals(targets.read_id)
    assert targets.label_source.eq("construct_nominal_weak_supervision").all()
    all_reads = evidence.merge(targets, on=UID, validate="1:1")
    ok = all_reads[all_reads.timing.eq("ok")].reset_index(drop=True)
    assert info["ids"] == signature(ok.read_id.tolist())
    arrays, ids = [], []
    for name, sha in info["tables"].items():
        path = folder / name
        assert digest(path) == sha
        with np.load(path, allow_pickle=False) as f:
            assert str(f["token"]) == info["token"]
            ids.extend(f["uid"].tolist())
            arrays.append(f["values"])
    assert ids == ok.read_id.tolist()
    p = np.concatenate(arrays, 1).astype(float)
    assert p.shape == (21, len(ok), 7, len(FIELDS)) and np.isfinite(p).all()
    return all_reads, ok, p


def variant_map():
    """Rows are variants, columns are paired training seeds, 0 is frozen epoch 15."""
    return {
        label: [
            0 if label.startswith("zero") else RUNS.index(f"{seed}_{label[0]}")
            for seed in CFG["seeds"]
        ]
        for label in VARIANTS
    }


def half_variant(name):
    """Determine the inference rule, independently of the training rule."""
    return name in ("C", "D", "zero_half", "A_half", "B_half")


def arrange(p):
    """Return predictions [variant,seed,read,position] and original-layout status."""
    nt, states = [], []
    for label, idx in variant_map().items():
        nt.append(p[idx, :, :, int(half_variant(label))])
        states.append(p[idx, :, 0, 2])
    return np.stack(nt), np.stack(states)


def groups(reads):
    """Select planned groups without suppressing zero or timing failures."""
    yield "positive", reads[NT].gt(0)
    yield "no150", reads[NT].between(1, 149)
    for n in CFG["nt"]:
        yield str(n), reads[NT].eq(n)
    yield "long", reads.is_long.eq(True) & reads[NT].gt(0)


def summaries(y, status, target):
    """Metrics on [variant,seed,read,layout]; average over reads last."""
    base = y[..., 0]
    e = base - target
    ae = np.abs(e)
    grid = y[..., :5]
    delta = grid - grid[..., 0:1]
    obs = (target == 0).astype(int)
    return dict(
        mae=ae.mean(-1),
        median_ae=np.median(ae, -1),
        bias=e.mean(-1),
        rmse=np.sqrt((e * e).mean(-1)),
        sd=e.std(-1),
        iqr=np.ptp(np.quantile(e, [0.25, 0.75], axis=-1), axis=0),
        p95=np.quantile(ae, 0.95, axis=-1),
        within1=(ae <= 1).mean(-1),
        within5=(ae <= 5).mean(-1),
        within10=(ae <= 10).mean(-1),
        high10=(e > 10).mean(-1),
        low10=(e < -10).mean(-1),
        wrong_status=(status != obs).mean(-1),
        state_failure=(status == 2).mean(-1),
        W=grid.var(-1).mean(-1),
        position_rms=np.sqrt(grid.var(-1).mean(-1)),
        range10=(np.ptp(grid, axis=-1) > 10).mean(-1),
        abs_center=np.abs(delta[..., 2]).mean(-1),
        abs_right=np.abs(delta[..., 4]).mean(-1),
        abs_one=np.abs(y[..., 5] - base).mean(-1),
        abs_forty=np.abs(y[..., 6] - base).mean(-1),
    )


def read_weights(part, rng, macro):
    """Draw the same read multiplicities per file and nominal stratum for all arms."""
    size = len(part)
    counts = np.zeros((NBOOT, size), dtype=float)
    for (_, nt), idx in part.groupby(["file", NT]).indices.items():
        weight = (
            (1 / (part[NT].nunique() * part[NT].eq(nt).sum())) if macro else 1 / size
        )
        counts[:, idx] = (
            rng.multinomial(len(idx), [1 / len(idx)] * len(idx), size=NBOOT) * weight
        )
    assert np.allclose(counts.sum(1), 1)
    return counts


def bootstrap(y, status, part, rng, seed_weights, macro=False):
    """Recompute denominators, population SD and position RMS inside each resample."""
    w = read_weights(part, rng, macro)
    target = part[NT].to_numpy()
    e = y[..., 0] - target
    ae = np.abs(e)
    grid = y[..., :5]

    def aggregate(v):
        """Return [variant,seed,draw] weighted read means."""
        return (v.reshape(-1, len(part)) @ w.T).reshape(
            len(VARIANTS), len(CFG["seeds"]), NBOOT
        )

    def seeds(v):
        """Combine the same five resampled seeds in each variant."""
        return np.einsum("vsd,ds->vd", v, seed_weights)

    metrics = dict(
        mae=ae,
        within10=ae <= 10,
        bias=e,
        high10=e > 10,
        low10=e < -10,
        wrong_status=status != (target == 0),
        range10=np.ptp(grid, axis=-1) > 10,
        abs_center=np.abs(grid[..., 2] - grid[..., 0]),
    )
    draws = {k: seeds(aggregate(v)) for k, v in metrics.items()}
    if not macro:
        draws["sd"] = seeds(np.sqrt(np.maximum(0, aggregate(e**2) - aggregate(e) ** 2)))
        draws["position_rms"] = seeds(np.sqrt(aggregate(grid.var(-1))))
        draws["W"] = seeds(aggregate(grid.var(-1)))
    return draws


def comparisons(estimate, draws, group):
    """All contrasts pair seed, read, layout and timing rule as specified."""
    for metric, array in draws.items():
        for key, weights in CONTRASTS.items():
            index = [VARIANTS.index(k) for k in weights]
            vector = np.array(list(weights.values()))
            change = vector @ estimate[metric][index]
            samples = vector @ array[index]
            lo, hi = np.quantile(samples, [0.025, 0.975])
            yield dict(
                group=group,
                contrast=key,
                metric=metric,
                delta=change.mean(),
                lo=lo,
                hi=hi,
                negative=(change < 0).sum(),
                positive=(change > 0).sum(),
                **{str(seed): d for seed, d in zip(CFG["seeds"], change, strict=True)},
            )


def monitor(p, ok):
    """Track per-frame behavior by thirds and matched layout on the same reads."""
    for group, mask in groups(ok):
        for label, idx in variant_map().items():
            v = p[idx][:, mask.to_numpy()]
            for pos, name in enumerate(POSITIONS):
                frame = v[:, :, pos]
                speed = ok.loc[mask, "s_local"].to_numpy()
                factor = (
                    speed.clip(4, 60) / np.sqrt(speed * CFG["s0"]).clip(4, 60)
                    if half_variant(label)
                    else np.ones_like(speed)
                )
                yield dict(
                    group=group,
                    variant=label,
                    layout=name,
                    n=len(speed),
                    predicted=frame[:, :, int(half_variant(label))].mean(),
                    status_change=(frame[:, :, 2] != v[:, :, 0, 2]).mean(),
                    zero=(frame[:, :, 2] == 1).mean(),
                    **{
                        field: frame[:, :, FIELDS.index(field)].mean()
                        for field in FIELDS[3:-2]
                    },
                    gate_abs_nt=(np.abs(frame[:, :, -2]) * factor).mean(),
                    rate_abs_nt=(np.abs(frame[:, :, -1]) * factor).mean(),
                )


def individual(all_reads, ok, p):
    """Retain the raw layout responses and the failure records on the same key."""
    frames = []
    fixed = all_reads[
        [
            UID,
            "file",
            "start",
            "end",
            NT,
            "label_source",
            "s_local",
            "timing",
            "is_long",
            "mean_q",
        ]
    ].copy()
    fixed = fixed.rename(columns={"start": "start_sample", "end": "end_sample"})
    fixed["status"] = np.where(fixed.timing.eq("ok"), "ok", "failure")
    fixed["failure_reason"] = fixed.timing.where(fixed.timing.ne("ok"), "")
    for i, run in enumerate(RUNS):
        half = int(run.endswith(("_C", "_D")))
        part = pd.DataFrame(
            {
                UID: ok[UID],
                "original_nt": p[i, :, 0, 0],
                "half_nt": p[i, :, 0, 1],
                "predicted_length_nt": p[i, :, 0, half],
                "shared_status": p[i, :, 0, 2],
                "grid_sd": p[i, :, :5, half].std(-1),
                "grid_range": np.ptp(p[i, :, :5, half], axis=-1),
                **{name + "_nt": p[i, :, j, half] for j, name in enumerate(POSITIONS)},
            }
        )
        frame = fixed.merge(part, on=UID, how="left", validate="1:1")
        frame["run"] = run
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def run(root, label, src):
    """Compute group and seed metrics, then pooled matched CIs using fixed seed."""
    started = now()
    folder = root / label
    all_reads, ok, p = predictions(folder, src)
    dest = check_output(folder / "tables")
    assert not dest.exists()
    y, status = arrange(p)
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    seed_weights = rng.multinomial(5, [0.2] * 5, size=NBOOT) / 5
    metrics, contrasts, results = [], [], {}
    totals = {g: int(mask.sum()) for g, mask in groups(all_reads)}
    totals["macro"] = totals["positive"]
    for group, mask in [*groups(ok), ("macro", ok[NT].gt(0))]:
        which = mask.to_numpy()
        part = ok.loc[mask].reset_index(drop=True)
        v = y[:, :, which, :]
        s = status[:, :, which]
        if group == "macro":
            sample = [results[str(n)] for n in CFG["nt"] if n > 0]
            estimate = {k: np.mean([g[k] for g in sample], axis=0) for k in sample[0]}
        else:
            estimate = summaries(v, s, part[NT].to_numpy())
        results[group] = estimate
        for i, name in enumerate(VARIANTS):
            for j, seed in enumerate([*CFG["seeds"], "mean"]):
                metrics.append(
                    dict(
                        group=group,
                        variant=name,
                        seed=seed,
                        n=len(part),
                        missing=totals[group] - len(part),
                        **{
                            k: (x[i, j] if seed != "mean" else x[i].mean())
                            for k, x in estimate.items()
                        },
                    )
                )
        draws = bootstrap(v, s, part, rng, seed_weights, group == "macro")
        contrasts.extend(comparisons(estimate, draws, group))
    stratified = []
    for field, bins in [("mean_q", [0, 30, 40, np.inf]), ("file", None)]:
        keys = pd.cut(ok[field], bins, right=False) if bins else ok[field]
        for key, part in ok.groupby(keys, observed=True):
            for group, sub in [
                ("positive", part.loc[part[NT] > 0]),
                ("0", part[part[NT] == 0]),
            ]:
                if not len(sub):
                    continue
                estimates = summaries(
                    y[:, :, sub.index, :], status[:, :, sub.index], sub[NT].to_numpy()
                )
                for i, name in enumerate(VARIANTS):
                    stratified.append(
                        dict(
                            field=field,
                            stratum=str(key),
                            group=group,
                            n=len(sub),
                            variant=name,
                            **{k: a[i].mean() for k, a in estimates.items()},
                        )
                    )
    dest.mkdir()
    for name, values in [
        ("metrics", metrics),
        ("contrasts", contrasts),
        ("mechanism", list(monitor(p, ok))),
        ("strata", stratified),
        ("predictions", individual(all_reads, ok, p)),
    ]:
        write(dest / (name + ".tsv"), values)
    with (dest / "stats.json").open("x") as f:
        json.dump(
            dict(
                start=started,
                end=now(),
                command=sys.argv,
                code=digest(__file__),
                source=digest(folder / "complete.json"),
                draws=NBOOT,
                seed=CFG["bootstrap_seed"],
                tables={x.name: digest(x) for x in dest.glob("*.tsv")},
            ),
            f,
            indent=2,
        )
    print(now(), "statistics", label, len(ok), flush=True)


if __name__ == "__main__":
    output, previous = [check_output(Path(x)) for x in sys.argv[1:3]]
    for tag, source in [("final", output / "reserve"), ("review", previous)]:
        sealed = output / tag / "tables/stats.json"
        if sealed.is_file():
            meta = read(sealed)
            assert meta["source"] == digest(output / tag / "complete.json")
            assert meta["code"] == digest(__file__)
            for name, sha in meta["tables"].items():
                assert digest(sealed.parent / name) == sha
        elif (output / tag / "complete.json").is_file():
            run(output, tag, source)

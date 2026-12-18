"""Paired position sensitivity and group-specific laws of total variance."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from collect import ARCHIVE, check_output, now, write
from holdout import LOCK
from locked import digest, fixed_config, read
from position_probe import GRID, HERE, MORE, offsets
from position_stats import model_frame
from stats import NT, PRED
from summaries import strata_indices


def load(path, mode):
    """Require exact script/input identities before looking at nominal groups."""
    meta = read(path / "run.json")
    assert meta["mode"] == mode and meta["code"] == digest(HERE / "position_probe.py")
    assert meta["protocol"] == digest(HERE / "PROTOCOL.md")
    assert meta["archive"] == digest(ARCHIVE / "provenance.json")
    data = {}
    for name, value in meta["tables"].items():
        file = path / (name + ".tsv")
        assert digest(file) == value
        data[name] = pd.read_csv(file, sep="\t", float_precision="round_trip")
    return data, meta


def ratio(num, den):
    """Avoid silently labelling a zero-variance stratum as insensitive."""
    return np.divide(
        num,
        den,
        out=np.full_like(np.asarray(num, dtype=float), np.nan),
        where=np.asarray(den) > 0,
    )


def decomposition(y, indices=None):
    """Exact population variances on a [reads,placements] panel or bootstrap."""
    baseline = y[:, 0]
    avg = y.mean(1)
    within = y.var(1)
    if indices is not None:
        baseline, avg, within = (x[indices] for x in (baseline, avg, within))
    diff = baseline - avg
    var0 = baseline.var(-1)
    w = within.mean(-1)
    b = avg.var(-1)
    vdiff = diff.var(-1)
    twice_cov = 2 * (
        (avg - avg.mean(-1, keepdims=True)) * (diff - diff.mean(-1, keepdims=True))
    ).mean(-1)
    assert np.allclose(b + vdiff + twice_cov, var0)
    return dict(
        left_sd=np.sqrt(var0),
        position_rms=np.sqrt(w),
        mean_sd=np.sqrt(b),
        W=w,
        B=b,
        share=ratio(w, w + b),
        left_relative_change=ratio(var0 - b, var0),
        left_minus_average_var=vdiff,
        twice_cov=twice_cov,
    )


def intervals(values, fields):
    """Paired 95% within-file percentile ranges on the original read units."""
    result = {}
    for key in fields:
        x = np.asarray(values[key])
        if np.isfinite(x).any():
            result[key + "_lo"], result[key + "_hi"] = np.nanquantile(x, [0.025, 0.975])
    return result


def summarize_grid(v, idx):
    """Separate interior translation from moving to either edge of the input."""
    measures = decomposition(v)
    assert np.isclose(v.var(), measures["W"] + measures["B"])
    ranges = np.ptp(v, axis=1)
    interior = v[:, 1:-1]
    inner = decomposition(interior)
    assert np.isclose(interior.var(), inner["W"] + inner["B"])
    boot = decomposition(v, idx)
    iboot = decomposition(interior, idx)
    ci = intervals(
        boot, ["position_rms", "share", "left_relative_change", "left_sd", "mean_sd"]
    )
    ci.update(
        {
            "inner_" + k: v
            for k, v in intervals(iboot, ["position_rms", "share"]).items()
        }
    )
    return dict(
        **measures,
        **ci,
        inner_share=inner["share"],
        inner_rms=inner["position_rms"],
        range_med=np.median(ranges),
        range_mean=ranges.mean(),
        range_p90=np.quantile(ranges, 0.9),
        range_gt10=(ranges > 10).mean(),
        inner_range_gt10=(np.ptp(interior, axis=1) > 10).mean(),
        max_range=ranges.max(),
        center_sd=v[:, 2].std(),
        right_sd=v[:, -1].std(),
        mean_spread=v.mean(0).var(),
        intersection=measures["W"] - v.mean(0).var(),
    )


def compare(frame, reference):
    """Summarize signed and absolute effects without assigning truth to a read."""
    diff = frame[PRED] - reference[PRED]
    return dict(
        n=len(frame),
        delta=diff.mean(),
        abs_nt=diff.abs().mean(),
        median_abs=diff.abs().median(),
        p90_abs=diff.abs().quantile(0.9),
        max_abs=diff.abs().max(),
        gt10=(diff.abs() > 10).mean(),
        up10=(diff > 10).sum(),
        down10=(diff < -10).sum(),
        status_flip=(frame.shared_status != reference.shared_status).sum(),
    )


def positions(paired, labels):
    """Sign and magnitude of changes, including the symmetric integral split."""
    groups = {
        "positive": labels[NT].gt(0),
        "long": labels.is_long.eq(True) & labels[NT].gt(0),
        "positive_no150": labels[NT].between(1, 149),
        **{str(int(g)): labels[NT].eq(g) for g in labels[NT].unique()},
    }
    for name, mask in groups.items():
        ind = labels.index[mask]
        ref = paired["left"].loc[ind]
        for arm, v in paired.items():
            a = v.loc[ind]
            yield dict(
                group=name,
                arm=arm,
                **compare(a, ref),
                offset_median=a.offset_sample.median(),
                **{
                    key: a[key].mean()
                    for key in (
                        "gate",
                        "rate",
                        "dg",
                        "dr",
                        "abs_dg",
                        "abs_dr",
                        "gate_nt",
                        "rate_nt",
                        "dg0",
                        "dg1",
                        "dg2",
                        "dr0",
                        "dr1",
                        "dr2",
                    )
                },
                abs_gate_nt=a.gate_nt.abs().mean(),
                abs_rate_nt=a.rate_nt.abs().mean(),
                max_dg=a.max_dg.max(),
                max_dr=a.max_dr.max(),
                zero_predicted=a.shared_status.eq(1).sum(),
                failure_predicted=a.shared_status.eq(2).sum(),
            )
        for arm, refarm in [
            ("center", "conv_fixed"),
            ("q3", "q1"),
            ("center", "q1"),
            ("center", "q3"),
        ]:
            yield dict(
                group=name,
                arm=arm + "_minus_" + refarm,
                **compare(paired[arm].loc[ind], paired[refarm].loc[ind]),
            )


def evaluation(y, nom):
    """Weak-label agreement using ungated, pre-status lengths."""
    err = y - nom
    ae = np.abs(err)
    return dict(
        n=len(err),
        bias=err.mean(),
        sd=err.std(),
        iqr=np.ptp(np.quantile(err, [0.25, 0.75])),
        mae=ae.mean(),
        median_ae=np.median(ae),
        rmse=np.sqrt((err * err).mean()),
        within1=(ae <= 1).mean(),
        within5=(ae <= 5).mean(),
        within10=(ae <= 10).mean(),
        high10=(err > 10).sum(),
        low10=(err < -10).sum(),
    )


def by_length(data, y, all_labels):
    """Stratified pairing preserves the same read IDs, timing and frame counts."""
    _, s0, clamp = fixed_config(ARCHIVE)
    raw = data.s_local.to_numpy()
    scale = np.clip(raw, *clamp) / np.clip(np.sqrt(s0 * raw), *clamp)
    positions_table = []
    performance = []
    files = []
    for name, g in [("positive", data[data[NT] > 0]), *data.groupby(NT)]:
        ids = data.index.get_indexer(g.index)
        nominal = g[NT].to_numpy()
        idx = strata_indices(g)
        for rule, v in [
            ("original", y[ids]),
            ("half_posthoc", y[ids] * scale[ids, None]),
        ]:
            if name != "positive":
                total = int(all_labels[NT].eq(name).sum())
                positions_table.append(
                    dict(
                        group=name,
                        rule=rule,
                        n=len(g),
                        failed=total - len(g),
                        **summarize_grid(v, idx),
                    )
                )
                if rule == "original":
                    for file, part in g.groupby("file"):
                        block = y[data.index.get_indexer(part.index)]
                        files.append(
                            dict(
                                group=name,
                                file=file,
                                n=len(block),
                                **decomposition(block),
                                abs_center=np.abs(block[:, 2] - block[:, 0]).mean(),
                            )
                        )
            choices = {arm: v[:, j] for j, arm in enumerate(GRID)}
            choices.update(average=v.mean(1), inner=v[:, 1:-1].mean(1))
            for arm, values in choices.items():
                performance.append(
                    dict(group=name, rule=rule, arm=arm, **evaluation(values, nominal))
                )
    return positions_table, performance, files


def variance_terms(paired, data):
    """Decompose W into frame gate, rate and interaction, and check tail leverage."""
    gate = np.column_stack([paired[k].gate_nt for k in GRID])
    rate = np.column_stack([paired[k].rate_nt for k in GRID])
    y = np.column_stack([paired[k][PRED] for k in GRID])
    assert np.max(abs(y - y[:, 0:1] - gate - rate)) < 0.002
    for group, part in data.groupby(NT):
        idx = data.index.get_indexer(part.index)
        g = gate[idx]
        r = rate[idx]
        v = y[idx]
        w = v.var(1)
        wg = g.var(1).mean()
        wr = r.var(1).mean()
        cov2 = (
            2 * ((g - g.mean(1, keepdims=True)) * (r - r.mean(1, keepdims=True))).mean()
        )
        top = max(1, int(np.ceil(len(idx) * 0.01)))
        reduced = v[np.argsort(w)[:-top]]
        yield dict(
            group=group,
            n=len(idx),
            W=w.mean(),
            gate_var=wg,
            rate_var=wr,
            twice_cov=cov2,
            roundoff=w.mean() - wg - wr - cov2,
            common_shift=v.mean(0).var(),
            read_position=w.mean() - v.mean(0).var(),
            top_n=top,
            top_share=ratio(np.sort(w)[-top:].sum(), w.sum()),
            reduced_share=decomposition(reduced)["share"],
            reduced_rms=np.sqrt(reduced.var(1).mean()),
        )


def layer_stats(features, labels):
    """Feature alignment by layer, retaining separate estimates for long platforms."""
    joined = features.join(labels[[NT, "is_long"]], on="read_id", validate="m:1")
    for group, sub in [
        ("positive", joined[joined[NT] > 0]),
        ("long", joined[joined[NT].gt(0) & joined.is_long.eq(True)]),
        *joined.groupby(NT),
    ]:
        for (arm, layer), g in sub.groupby(["arm", "layer"]):
            yield dict(
                group=group,
                arm=arm,
                layer=layer,
                n=len(g),
                inner_n=g.inner.notna().sum(),
                **{k: g[k].mean() for k in ["cosine", "front", "back", "inner"]},
                median=g.cosine.median(),
                p90=g.cosine.quantile(0.9),
            )


def main():
    """Write anonymous tables and store the per-read variability separately."""
    start = now()
    src, root = [check_output(Path(x)) for x in sys.argv[1:3]]
    dest = check_output(root / "analysis")
    assert not dest.exists()
    tables, meta = load(root, "positions")
    assert meta["source"] == digest(src / "holdout.json") and meta["prior"] == digest(
        src / "02.json"
    )
    all_labels = model_frame(src).set_index("read_id")
    cohort = tables["cohort"].set_index("read_id")
    assert cohort.index.equals(all_labels.index)
    assert cohort.timing.equals(all_labels.timing)
    data = all_labels[all_labels.timing.eq("ok")].copy()
    wide = tables["paired"]
    assert len(wide) == len(data) * (len(GRID) + len(MORE))
    assert not wide.duplicated(["read_id", "arm"]).any()
    plan = offsets(data.raw_samples.to_numpy(), meta["width"])
    paired = {}
    for arm, g in wide.groupby("arm"):
        frame = g.set_index("read_id")
        assert frame.index.equals(data.index)
        steps = plan.get(arm, plan["center"])
        assert np.array_equal(frame.offset_sample.to_numpy(), 12 * steps)
        assert np.array_equal(
            frame.n_frames.to_numpy(), (data.raw_samples.to_numpy() + 5) // 6
        )
        assert np.isfinite(frame[PRED]).all()
        paired[arm] = frame
    layers = tables["layers"]
    assert not layers.duplicated(["read_id", "arm", "layer"]).any()
    assert len(layers) == len(data) * 40 and set(layers.read_id) == set(data.index)
    y = np.column_stack([paired[arm][PRED] for arm in GRID])
    archive = np.abs(y[:, 0] - data[PRED].to_numpy())
    status_codes = data.shared_status.map(
        {"poly_present": 0, "zero_nt": 1, "failure": 2}
    )
    flip = int((status_codes != paired["left"].shared_status).sum())
    print("archive", archive.max(), archive.mean(), flip, flush=True)
    assert archive.max() < 0.01 and flip == 0
    dest.mkdir()
    variance, performance, files = by_length(data, y, all_labels)
    results = dict(
        variance=variance,
        components=list(variance_terms(paired, data)),
        by_file=files,
        agreement=performance,
        effects=list(positions(paired, data)),
        layers=list(layer_stats(layers, data)),
    )
    individual = data[
        ["file", NT, "label_source", "is_long", "raw_samples", "s_local"]
    ].copy()
    individual["grid_sd"] = y.std(1)
    individual["span_nt"] = np.ptp(y, axis=1)
    individual["interior_sd"] = y[:, 1:-1].std(1)
    for j, arm in enumerate(GRID):
        individual[arm] = y[:, j]
    results["per_read"] = individual.reset_index()
    for name, values in results.items():
        write(dest / (name + ".tsv"), values)
    with (dest / "analysis.json").open("x") as f:
        json.dump(
            dict(
                start=start,
                end=now(),
                command=sys.argv,
                code=digest(__file__),
                infer=digest(root / "run.json"),
                seed=LOCK["seed"],
                bootstrap=LOCK["bootstrap"],
                archive_abs_max=archive.max(),
                archive_abs_mean=archive.mean(),
                status_flips=flip,
                output={p.name: digest(p) for p in dest.glob("*.tsv")},
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

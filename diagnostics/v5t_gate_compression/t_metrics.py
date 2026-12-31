"""V5-T. Descriptive trajectories, Gate/Rate interventions, and paired regressions."""

import numpy as np
import pandas as pd
from cohort import FILE, NT, check
from measures import save_table
from t_controls import (
    KEYS,
    binary,
    paired,
    rate_controls,
    replacements,
    summarize,
    sweep,
    tradeoff,
)


def masks(rows, detailed=False):
    """Keep zeros, short lengths, long reads and the historical subset distinct."""
    nt = rows[NT].to_numpy()
    groups = {
        "all": nt >= 0,
        "positive": nt > 0,
        "nt_20_100": (nt >= 20) & (nt <= 100),
        "prior_short": rows.focus.to_numpy(),
    }
    groups.update({f"nt_{int(k)}": nt == k for k in np.unique(nt)})
    if detailed:
        for key in ("quality_tier", "speed_reliability", FILE):
            for label, idx in rows.groupby(key, dropna=False).indices.items():
                keep = np.zeros(len(nt), dtype=bool)
                keep[idx] = True
                groups[f"{key}={label}"] = keep
    return {k: v for k, v in groups.items() if v.any()}


def gate_profile(snap):
    """Average frame statistics within each read before aggregating across reads."""
    rows = snap.rows
    gate = snap.gate
    low = snap.total(gate < 0.1)
    high = snap.total(gate > 0.9)
    mid = rows.valid_frames - low - high
    entropy = -(
        gate * np.log2(np.maximum(gate, 1e-30))
        + (1 - gate) * np.log2(np.maximum(1 - gate, 1e-30))
    )
    return rows[
        [
            *KEYS,
            "valid_frames",
            "gate_coverage",
            "flip1",
            "flip2",
            "even_gate",
            "odd_gate",
            "absolute_gap",
            "frequent_flips",
            "duration_equiv_nt",
            "predicted_nt",
        ]
    ].assign(
        low=low / rows.valid_frames,
        mid=mid / rows.valid_frames,
        high=high / rows.valid_frames,
        mid_20_80=snap.total((gate >= 0.2) & (gate <= 0.8)) / rows.valid_frames,
        entropy_bits=snap.total(entropy) / rows.valid_frames,
        binary_coverage=snap.total(gate >= 0.5) / rows.valid_frames,
    )


def compensation(rows):
    """Relate duration to coverage within each nominal group, excluding failures."""
    usable = rows.loc[rows.status.ne("failure")]
    d = usable.duration_equiv_nt.to_numpy()
    g = usable.gate_coverage.to_numpy()
    y = usable.predicted_nt.to_numpy()
    keep = (d > 0) & (g > 0) & (y > 0)
    log_d = np.log(d[keep])

    def slope(v):
        """Fit a descriptive log-log slope on identical strictly positive triples."""
        if len(log_d) < 3 or np.ptp(log_d) == 0:
            return np.nan
        x = log_d - log_d.mean()
        val = np.log(v[keep])
        return float(x @ (val - val.mean()) / (x @ x))

    def spearman(v):
        """Use average ranks for ties. Constant inputs have undefined correlation."""
        if len(d) < 3 or np.ptp(d) == 0 or np.ptp(v) == 0:
            return np.nan
        return pd.Series(d).rank().corr(pd.Series(v).rank())

    return dict(
        n_usable=len(d),
        n_log=int(keep.sum()),
        rho_duration_gate=spearman(g),
        rho_duration_predicted=spearman(y),
        log_gate_slope=slope(g),
        log_mass_nt_slope=slope(d * g),
        log_prediction_slope=slope(y),
    )


def duration_bins(rows):
    """Describe within-length duration quintiles without splitting equal durations."""
    out = rows[
        [
            *KEYS,
            "valid_frames",
            "s_used",
            "duration_equiv_nt",
            "gate_coverage",
            "constant_rate_nt",
            "rate_correction_nt",
            "predicted_nt",
            "alpha",
        ]
    ].copy()
    ranks = out.groupby(NT).duration_equiv_nt.rank(method="average", pct=True)
    out["quintile"] = np.ceil(ranks * 5).astype(int)
    out["gate_equiv_nt"] = out.duration_equiv_nt * out.gate_coverage
    return out


class Reports:
    """Stream the read tables by arm and keep only small summaries in memory."""

    def __init__(self, job):
        self.job = job
        self.tables = {stage: [] for stage in job.stages}
        self.started = set()
        self.bins = []
        self.details = []

    def write(self, stage, frame):
        """Append only to a table this run has already created exclusively."""
        new = stage not in self.started
        path = self.job.out / f"{stage}_reads.tsv"
        check(path.resolve() == path and (new or path.is_file()), "unsafe output table")
        frame.to_csv(
            path,
            mode="x" if new else "a",
            header=new,
            index=True,
            sep="\t",
            na_rep="NA",
        )
        self.started.add(stage)

    def descriptive(self, snap, info, groups):
        """P0 profiles probabilities. P1 measures associations across reads."""
        if "p0" in self.tables:
            data = gate_profile(snap)
            self.write("p0", data.assign(**info))
            fields = [
                "low",
                "mid",
                "high",
                "mid_20_80",
                "entropy_bits",
                "binary_coverage",
                "gate_coverage",
                "even_gate",
                "odd_gate",
                "absolute_gap",
                "flip1",
                "flip2",
            ]
            for name, keep in groups.items():
                part = data.loc[keep]
                self.tables["p0"].append(
                    dict(
                        **info,
                        group=name,
                        n=len(part),
                        failures=part.status.eq("failure").sum(),
                        frequent_flips=part.frequent_flips.sum(),
                        **part[fields].mean().to_dict(),
                    )
                )
        if "p1" in self.tables:
            data = duration_bins(snap.rows)
            self.write("p1", data.assign(**info))
            for name, keep in groups.items():
                self.tables["p1"].append(
                    dict(
                        **info, group=name, n=keep.sum(), **compensation(data.loc[keep])
                    )
                )
            valid = data[data.status.ne("failure")]
            agg = valid.groupby([NT, "quintile"]).agg(
                n=("valid_frames", "size"),
                duration_median_nt=("duration_equiv_nt", "median"),
                gate_median=("gate_coverage", "median"),
                prediction_median_nt=("predicted_nt", "median"),
            )
            self.bins.append(agg.reset_index().assign(**info))

    def compare(self, stage, snap, scope, controls, groups):
        """Separate native and fixed-alpha comparisons for every intervention."""
        for control in controls:
            meta, data = paired(snap.rows, control)
            meta["scope"] = scope
            self.write(stage, data.assign(scope=scope))
            if stage == "p5":
                self.tables[stage].append(dict(**meta, **tradeoff(data, groups)))
                keys = ("nt_0", "nt_20_100", "nt_150", "prior_short")
                selected = {key: groups[key] for key in keys}
                for mode in (False, True):
                    for record in summarize(data, mode, selected):
                        self.details.append(dict(**meta, **record))
            else:
                for mode in (False, True):
                    for record in summarize(data, mode, groups):
                        self.tables[stage].append(dict(**meta, **record))

    def arm(self, tag, panel, end):
        """Compute every requested contrast independently of other CLI stages."""
        stride = self.job.stride
        initial = panel[self.job.steps[0]].rows.alpha.iloc[0]
        last = panel[self.job.steps[-1]]
        for scope, snap in [*(("panel", v) for v in panel.values()), ("endpoint", end)]:
            groups = masks(snap.rows, detailed=scope == "endpoint")
            info = dict(model=tag, step=int(snap.rows.step.iloc[0]), scope=scope)
            self.descriptive(snap, info, groups)
            if "p2" in self.tables:
                self.compare("p2", snap, scope, binary(snap, stride), groups)
            if "p3" in self.tables:
                self.compare(
                    "p3", snap, scope, rate_controls(snap, initial, stride), groups
                )
            if "p5" in self.tables and scope == "endpoint":
                self.compare("p5", snap, scope, sweep(snap, stride), groups)
        if "p4" in self.tables or "p5" in self.tables:
            groups = masks(last.rows)
            for step in self.job.steps[:-1]:
                early = panel[step]
                if "p4" in self.tables:
                    for dest, source in ((last, early), (early, last)):
                        swap = replacements(dest, source, stride)
                        self.compare("p4", dest, "panel", [swap], groups)
                if "p5" in self.tables:
                    self.compare(
                        "p5", last, "panel", [replacements(last, early, stride)], groups
                    )
        print("Analyzed", tag)

    def finish(self):
        """Provide compact lookups without duplicating reads between scopes."""
        overview = []
        for stage, records in self.tables.items():
            result = pd.DataFrame(records).assign(smoke=self.job.smoke)
            save_table(result, self.job.out / f"{stage}_summary.tsv")
            if stage == "p5":
                save_table(pd.DataFrame(self.details), self.job.out / "p5_metrics.tsv")
            else:
                take = result.group.isin(["nt_0", "nt_20_100", "nt_150", "prior_short"])
                if "mode" in result:
                    take &= result["mode"].eq("early_zero")
                result = result[take]
            overview.append(result.assign(stage=stage))
        if self.bins:
            save_table(
                pd.concat(self.bins, ignore_index=True),
                self.job.out / "p1_quintiles.tsv",
            )
        save_table(
            pd.concat(overview, ignore_index=True), self.job.out / "overview.tsv"
        )

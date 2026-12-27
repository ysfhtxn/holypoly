"""Archived endpoint coordinates and identifiable Gate integrals during training."""

import numpy as np
import pandas as pd
from cohort import NT, check
from curves import summarize
from insertions import DOSES, GRID, PREFIX, with_margins
from measures import save_table
from repeat_probe import DONOR_FRAMES

BIN = 20
ID = "read_id"
ARM = ["model", "encoder"]
TRACE = [*ARM, "step"]


def publish(out, stage, df, keys, metrics):
    """Publish equal-read means only for unique, paired observations."""
    check(len(df) and not df.duplicated([*keys, ID]).any(), f"duplicate {stage} row")
    save_table(df, out / f"{stage}_reads.tsv")
    save_table(summarize(df, keys, metrics), out / f"{stage}_summary.tsv")
    save_table(summarize(df, [*keys, NT], metrics), out / f"{stage}_by_length.tsv")


def distance_curve(frame, panel):
    """Pair retained frames in original coordinates, then bin by edited end distance."""
    frame = frame.copy()
    size = frame[ID].map(panel.valid_frames)
    cut = frame[ID].map(panel.center) // GRID
    extra = frame.copies * DONOR_FRAMES
    prefix = frame.frame.lt(cut)
    keys = ["model", ID, "copies"]
    group = frame.groupby(keys, sort=False)
    check(
        size.notna().all()
        and frame[NT].equals(frame[ID].map(panel[NT]))
        and frame.frame.eq(group.cumcount()).all()
        and group.size().eq(group[ID].first().map(panel.valid_frames)).all()
        and frame.cut_frame.eq(cut).all()
        and frame.changed_frame.eq(frame.frame + extra * ~prefix).all()
        and np.allclose(frame.native_gate - frame.changed_gate, frame.gate_drop)
        and frame.changed_gate.between(0, 1).all()
        and frame.native_gate.between(0, 1).all(),
        "bad aligned frames",
    )
    # Distance counts the current frame as one. The last partial frame is one slot.
    end = size + extra - frame.changed_frame
    frame["end_bin_hi"] = ((end - 1) // BIN + 1) * BIN
    frame["side"] = np.where(prefix, "prefix", "suffix")
    frame["phase"] = np.where(frame.frame.mod(2).eq(0), "even", "odd")
    keys = ["model", "copies", "side", "end_bin_hi", "phase"]
    metrics = ["native_gate", "changed_gate", "gate_drop", "delta_nt"]
    frame["frames"] = 1
    records = []
    for g in (frame, frame.assign(phase="both")):
        records.append(
            g.groupby([*keys, NT, ID], as_index=False, observed=True).agg(
                {**dict.fromkeys(metrics, "mean"), "frames": "sum"}
            )
        )
    return pd.concat(records, ignore_index=True), keys, [*metrics, "frames"]


def equivalent_width(trace, panel):
    """At beta=0, length/(alpha * nt_per_unit) exactly equals sum(Gate)."""
    df = trace.copy()
    unit = df[ID].map(panel.nt_per_unit) * df.alpha
    added = df.copies * DONOR_FRAMES
    check(
        unit.gt(0).all()
        and df.valid_frames.eq(df[ID].map(panel.valid_frames)).all()
        and df.cut_frame.eq(df[ID].map(panel.center) // GRID).all(),
        "invalid scale or cut",
    )
    df["native_gate_frames"] = df.native_nt / unit
    df["gate_frames"] = df.predicted_nt / unit
    df["native_open_fraction"] = df.native_gate_frames / df.valid_frames
    df["edited_open_fraction"] = df.gate_frames / (df.valid_frames + added)
    df["inserted_gate"] = df.inserted_nt / unit / added
    df["even_inserted_gate"] = 2 * df.inserted_gate - df.odd_inserted_gate
    df["prefix_gate_drop"] = -df.prefix_delta_nt / unit / df.cut_frame
    df["first24_distance"] = df.valid_frames + added - (PREFIX - 1) / 2
    df["end_bin_hi"] = (np.ceil(df.first24_distance / BIN) * BIN).astype(int)
    df["native_zero"] = df.native_status.eq("zero_nt")
    df["native_failure"] = df.native_status.eq("failure")
    df["gate_gain_per_added_frame"] = df.marginal_response / df.alpha
    for col in (
        "native_open_fraction",
        "edited_open_fraction",
        "inserted_gate",
        "even_inserted_gate",
        "odd_inserted_gate",
    ):
        check(df[col].between(-1e-5, 1 + 1e-5).all(), "invalid inferred Gate: " + col)
    paired = df.sort_values([*TRACE, ID, "copies"]).groupby([*TRACE, ID])
    check(
        paired.alpha.nunique().eq(1).all()
        and paired.native_nt.nunique().eq(1).all()
        and paired.size().eq(2).all()
        and set(df.copies) == set(DOSES)
        and np.allclose(
            paired.gate_frames.last() - paired.gate_frames.first(),
            paired.gate_gain_per_added_frame.last()
            * DONOR_FRAMES
            * (DOSES[1] - DOSES[0]),
            atol=1e-4,
            rtol=0,
        ),
        "unpaired Gate trajectory",
    )
    return df


def trajectory_tables(out, trace, panel):
    """Report effective width, phase shifts and measured drop at fixed prefix."""
    df = equivalent_width(trace, panel)
    keys = [*TRACE, "copies"]
    fields = [
        "alpha",
        "native_gate_frames",
        "gate_frames",
        "native_open_fraction",
        "edited_open_fraction",
        "inserted_gate",
        "odd_inserted_gate",
        "even_inserted_gate",
        "prefix_gate_drop",
        "fixed_prefix_gate_drop",
        "gate_gain_per_added_frame",
        "marginal_response",
        "step_delta_nt",
        "decreased",
        "new_zero",
        "new_failure",
        "native_zero",
        "native_failure",
        "native_abs_drift_nt",
        "extended_abs_drift_nt",
    ]
    publish(out, "p4", df, keys, fields)
    save_table(
        summarize(
            df, [*keys, "end_bin_hi"], ["fixed_prefix_gate_drop", "first24_distance"]
        ),
        out / "p4_first24.tsv",
    )


def crossed_tables(out, df):
    """Compare each combination with the original encoder of the same Poly heads."""
    axes = ["encoder_from", "heads_from"]
    df = with_margins(df, [*axes, ID])
    keys = [*axes, "copies"]
    pairs = ["heads_from", ID, "copies"]
    ref = df[df.encoder_from.eq(df.heads_from)].set_index(pairs)
    for field in ("marginal_response", "native_nt", "predicted_nt"):
        df["change_" + field] = (
            df[field]
            - df.join(
                ref[[field]].add_prefix("ref_"), on=pairs, validate="many_to_one"
            )["ref_" + field]
        )
    df["gate_gain_per_added_frame"] = df.marginal_response / df.alpha
    df["native_zero"] = df.native_status.eq("zero_nt")
    df["native_failure"] = df.native_status.eq("failure")
    metrics = [
        "alpha",
        "native_nt",
        "predicted_nt",
        "step_delta_nt",
        "marginal_response",
        "gate_gain_per_added_frame",
        "decreased",
        "prefix_delta_nt",
        "inserted_nt",
        "change_marginal_response",
        "change_native_nt",
        "change_predicted_nt",
        "native_zero",
        "native_failure",
        "new_zero",
        "new_failure",
    ]
    check(
        np.isfinite(df[metrics].to_numpy(dtype=float)).all(), "invalid crossed readout"
    )
    publish(out, "p5", df, keys, metrics)
    swap_effects(out, df)


def swap_effects(out, df):
    """Pair four possible paths between two endpoints at the same read and dose."""
    selected = df[df.copies.eq(DOSES[-1])]
    keys = [ID, NT]
    table = selected.pivot(
        index=keys, columns=["encoder_from", "heads_from"], values="marginal_response"
    )
    check(not table.isna().any().any(), "incomplete swap grid")
    effects = []
    for a, b in (
        ("c2_tuned", "c5_tuned"),
        ("c2_frozen", "c5_frozen"),
        ("c2_tuned", "c2_frozen"),
        ("c5_tuned", "c5_frozen"),
    ):
        base = table[a, a]
        net = table[b, b] - base
        encoder = table[b, a] - base
        heads = table[a, b] - base
        effects.append(
            pd.DataFrame(
                dict(
                    origin=a,
                    target=b,
                    net=net,
                    encoder_only=encoder,
                    heads_only=heads,
                    interaction=net - encoder - heads,
                )
            ).reset_index()
        )
    publish(
        out,
        "p5_effects",
        pd.concat(effects, ignore_index=True),
        ["origin", "target"],
        ["net", "encoder_only", "heads_only", "interaction"],
    )

"""Per-read Gate phase metrics and algebraic duration controls, without fitting."""

import numpy as np
from cohort import NT, check

HALF_ATOL = 0.001
SHIFTS = (6, 12, 18, 24)


def units(frame, head):
    """Convert one unit of Gate × Rate into nt at the model's clipped local speed."""
    return head["poly_stride"] / frame.s_local.clip(*head["s_local_clamp"])


def phase_gap(gate):
    """Signed odd minus even Gate over complete pairs, starting at chunk frame 0."""
    return (gate[1::2] - gate[: 2 * (len(gate) // 2) : 2]).mean()


def split_gate(gate, rate, unit):
    """Keep a final unpaired even frame in all integrals and template errors."""
    n = len(gate)
    even, odd = gate[::2], gate[1::2]
    diff = odd - even[: len(odd)]
    nt = gate * rate * unit
    template = np.arange(n) % 2
    err = abs(gate - template)
    return dict(
        even_mean=even.mean(),
        odd_mean=odd.mean(),
        even_sum=even.sum(),
        odd_sum=odd.sum(),
        even_nt=nt[::2].sum(),
        odd_nt=nt[1::2].sum(),
        odd_minus_even=diff.mean(),
        pair_contrast=abs(diff).mean(),
        open_odd_pairs=((odd >= 0.99) & (even[: len(odd)] <= 0.01)).mean(),
        open_even_pairs=((odd <= 0.01) & (even[: len(odd)] >= 0.99)).mean(),
        mae_0101=err.mean(),
        mae_1010=(1 - err).mean(),
        all_0101=err.max() <= 0.01,
        all_1010=err.min() >= 0.99,
        unpaired_gate=gate[-1] if n % 2 else np.nan,
        half_match=abs(gate.sum() - n // 2) <= HALF_ATOL,
    )


def periodicity(gate):
    """Separate flat, alternating and contiguous Gate patterns without an FFT."""
    opened = gate >= 0.5
    edges = np.flatnonzero(np.diff(np.r_[False, opened, False]))
    lengths = edges[1::2] - edges[::2]
    return dict(
        lag1_abs=abs(np.diff(gate)).mean(),
        lag2_abs=abs(gate[2:] - gate[:-2]).mean(),
        flip_fraction=np.mean(opened[1:] != opened[:-1]),
        near_half=(abs(gate - 0.5) <= 0.05).mean(),
        near_open=(gate >= 0.99).mean(),
        near_closed=(gate <= 0.01).mean(),
        open_runs=len(lengths),
        longest_open=lengths.max(initial=0),
        longest_fraction=lengths.max(initial=0) / len(gate),
    )


def changes(before, after):
    """Quantify paired Gate change relative to the original candidate coordinates."""
    old, new = phase_gap(before), phase_gap(after)
    return dict(
        native_gap=old,
        new_gap=new,
        strong_reversal=(old * new < 0 and min(abs(old), abs(new)) >= 0.5),
        gate_mae=abs(after - before).mean(),
        complement_mae=abs(after + before - 1).mean(),
        delta_gate_sum=after.sum() - before.sum(),
    )


def means(df, keys, fields):
    """Compute read-weighted means and preserve counts per comparison cell."""
    groups = df.groupby(keys, sort=True, dropna=False)
    return groups[fields].mean().join(groups.size().rename("n")).reset_index()


def duration_controls(scores, head):
    """Compare archived predictions to fixed-scale proxies on the same reads."""
    df = scores.copy()
    n = df.valid_frames
    raw = df.chunk_end_sample - df.chunk_start_sample
    stride = head["poly_stride"]
    check(
        not head.get("use_exit_bias", False)
        and df.s_local.gt(0).all()
        and df.alpha.gt(0).all()
        and df.groupby("model").alpha.nunique().eq(1).all()
        and (n > 0).all()
        and n.eq((raw + stride - 1) // stride).all(),
        "incompatible duration, scale or bias",
    )
    unit = units(df, head)
    df["parity"] = np.where(n % 2, "odd", "even")
    df["half_match"] = abs(df.gate_sum - n // 2) <= HALF_ATOL
    df["effective_alpha"] = df.alpha * df.gate_sum / n
    df["gate_only_nt"] = unit * df.alpha * df.gate_sum
    df["rebuild_abs_nt"] = abs(
        df.gate_only_nt + df.rate_correction_nt - df.predicted_nt
    )
    check(df.rebuild_abs_nt.le(0.01).all(), "archived integral mismatch")
    df["raw_duration_nt"] = raw * unit / stride
    df["open_nt"] = n * unit * df.alpha
    df["half_nt"] = df.open_nt / 2
    df["floor_nt"] = (n // 2) * unit * df.alpha
    fields = ["alpha", "effective_alpha", "predicted_nt", "rebuild_abs_nt"]
    for method in ("raw_duration", "open", "half", "floor", "gate_only"):
        field = method + "_abs_nt"
        df[field] = abs(df[method + "_nt"] - df.predicted_nt)
        fields.append(field)
    for method in ("raw_duration", "open", "half", "floor"):
        field = method + "_within1"
        df[field] = df[method + "_abs_nt"].le(1)
        fields.append(field)
    df["floor_abs_matched_nt"] = df.floor_abs_nt.where(df.half_match)
    fields.append("floor_abs_matched_nt")

    def summarize(keys):
        """Report counts and the large residuals that averages can obscure."""
        group = df.groupby(keys)
        summary = (
            means(df, keys, fields)
            .merge(
                group.agg(
                    half_matches=("half_match", "sum"),
                    failures=("failure", "sum"),
                    zero_calls=("zero", "sum"),
                    floor_p95_nt=("floor_abs_nt", lambda x: x.quantile(0.95)),
                    max_rebuild_abs_nt=("rebuild_abs_nt", "max"),
                ).reset_index(),
                on=keys,
                validate="one_to_one",
            )
            .set_index(keys)
        )
        # Fixed formulas, no scale or intercept fitted on these predictions.
        variance = group.predicted_nt.var(ddof=0)
        for method in ("raw_duration", "open", "half", "floor"):
            mse = df[method + "_abs_nt"].pow(2).groupby([df[k] for k in keys]).mean()
            summary[method + "_r2"] = 1 - mse / variance.where(variance > 0)
        return summary.reset_index()

    return dict(
        p5_reads=df,
        p5_summary=summarize(["model"]),
        p5_by_length=summarize(["model", NT]),
        p5_by_parity=summarize(["model", NT, "parity"]),
    )

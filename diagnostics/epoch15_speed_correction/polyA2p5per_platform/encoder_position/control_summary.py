"""Contrast paired rotary, attention and feature-replacement interventions."""

import json
import sys
from pathlib import Path

import numpy as np
from collect import check_output, now, write
from dispersion import compare, load
from locked import digest
from position_probe import HERE
from position_stats import model_frame
from stats import NT, PRED
from summaries import interval, strata_indices


def contrasts():
    """Define changes so that each row has the same physically aligned reference."""
    for name in ["center", "rope128", "left_masked", "center_masked"]:
        yield name, "left"
    yield "center_masked", "center"
    yield "center_masked", "left_masked"
    yield "fixed_masked", "left_masked"
    for k in range(19):
        yield f"restore{k}", "left"


def summarize(panel, arms):
    """Report effects separately for the hash panel and legacy long positives."""
    masks = {
        "random": panel.random_panel,
        "long": panel.is_long.eq(True) & panel[NT].gt(0),
        "random_positive": panel.random_panel & panel[NT].gt(0),
    }
    for label, mask in masks.items():
        sub = panel.loc[mask]
        idx = strata_indices(sub)
        base = arms["left"].loc[sub.index]
        full = arms["center"].loc[sub.index]
        total = (full[PRED] - base[PRED]).abs()
        for arm, reference in contrasts():
            v = arms[arm].loc[sub.index]
            ref = arms[reference].loc[sub.index]
            diff = v[PRED] - ref[PRED]
            absdiff = diff.abs()
            _, lo, hi = interval(absdiff, idx)
            change = absdiff - total
            delta, dlo, dhi = interval(change, idx)
            yield dict(
                group=label,
                arm=arm,
                ref=reference,
                **compare(v, ref),
                abs_lo=lo,
                abs_hi=hi,
                diff_from_unmasked=delta,
                diff_lo=dlo,
                diff_hi=dhi,
                abs_gate_mean_shift=(v.gate - ref.gate).abs().mean(),
                abs_rate_mean_shift=(v.rate - ref.rate).abs().mean(),
                frame_abs_gate=v.abs_dg.mean() if reference == "left" else np.nan,
                frame_abs_rate=v.abs_dr.mean() if reference == "left" else np.nan,
                abs_fraction=absdiff.mean() / total.mean(),
                change_vs_center=(v[PRED] - full[PRED]).abs().mean(),
            )


def main():
    """Confirm independent passes agree and keep anonymous aggregate outputs."""
    start = now()
    src, root = [check_output(Path(x)) for x in sys.argv[1:3]]
    folder = check_output(root / "controls")
    tables, meta = load(folder, "padding")
    assert digest(HERE / "padding_probe.py") == meta["driver"]
    assert digest(HERE / "CONTROLS.md") == meta["controls"]
    assert meta["source"] == digest(src / "holdout.json")
    assert meta["prior"] == digest(src / "02.json")
    total, _ = load(root, "positions")
    data = model_frame(src).set_index("read_id")
    panel = (
        tables["panel"].set_index("read_id").join(data[["file", NT]], validate="1:1")
    )
    assert (
        panel.index.is_unique and len(panel) == 306 and panel.random_panel.sum() == 216
    )
    assert panel.loc[panel.random_panel].groupby("file").size().eq(72).all()
    arms = {}
    for key, x in tables["controls"].groupby("arm"):
        arms[key] = x.set_index("read_id")
        assert arms[key].index.equals(panel.index)
    assert len(arms) == 25
    repeated = {}
    all_rows = total["paired"]
    for key, alias in [
        ("left", "left"),
        ("center", "center"),
        ("restore0", "conv_fixed"),
    ]:
        v = all_rows[all_rows.arm.eq(alias)].set_index("read_id").loc[panel.index]
        diff = (v[PRED] - arms[key][PRED]).abs()
        repeated[key] = dict(mean=diff.mean(), maximum=diff.max())
    print("repeat differences", repeated, flush=True)
    path = folder / "summary.tsv"
    write(path, list(summarize(panel, arms)))
    with (folder / "summary.json").open("x") as f:
        json.dump(
            dict(
                start=start,
                end=now(),
                code=digest(__file__),
                command=sys.argv,
                sources=[digest(x / "run.json") for x in [root, folder]],
                repeat=repeated,
                table=digest(path),
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

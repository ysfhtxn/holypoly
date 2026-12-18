"""Read-only consistency checks on the delivered validation-only artifacts."""

import argparse
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from cohort import HERE, ID, NT, PRED, RISKS, check, digest, load, paths


def verify(name):
    """Recalculate denominators, signs, weighted contrasts and file fingerprints."""
    _, parent = paths()
    out = (parent / name).resolve(strict=True)
    check(
        out.parent == parent and out.name == name and name.startswith("v5a_epoch15_"),
        "bad path",
    )
    meta = load(out / "analysis.json")
    check(meta["status"] == "complete" and meta["split"] == "validation", "bad run")
    for base, hashes in ((HERE, meta["code_sha256"]), (out, meta["sha256"])):
        for file, sha in hashes.items():
            check(digest(base / file) == sha, "mismatch " + file)
    df = pd.read_csv(
        out / "validation_join.tsv", sep="\t", float_precision="round_trip"
    )
    check(
        df[ID].is_unique and df.split.eq("validation").all() and len(df) == meta["n"],
        "IDs",
    )
    valid = df[df[PRED].notna()]
    check(
        len(valid) == meta["matched"]
        and df.loc[df[PRED].isna(), "prediction_failure_reason"].notna().all(),
        "lost reads",
    )
    diff = valid[PRED] - valid[NT]
    np.testing.assert_allclose(diff, valid.signed_nt)
    np.testing.assert_array_equal(diff.abs() <= 10, valid.within10)
    np.testing.assert_allclose(diff.abs(), valid.abs_nt)
    check(valid.replay_diff_nt.abs().max() < 0.001, "frames")

    def table(key):
        """Load only this run's aggregate result."""
        return pd.read_csv(out / "tables" / (key + ".tsv"), sep="\t")

    tier = table("tiers")
    arms = table("groups")
    pos = valid[valid[NT] > 0]
    # Post hoc description, distinct from the five prespecified comparisons.
    split_keys = ["tier3", "variable_speed"]
    observed = pos.groupby(split_keys + [NT])[["abs_nt", "within10", "signed_nt"]]
    means = observed.mean().groupby(level=[0, 1]).mean()
    means.insert(0, "n", pos.groupby(split_keys).size())
    check(
        observed.size().min() >= meta["min_n"]
        and observed.size().groupby(level=[0, 1]).size().eq(pos[NT].nunique()).all()
        and means.n.sum() == len(pos),
        "unexpected tier and speed subgroups",
    )
    print("Exploratory tier and timing groups, equal length weights")
    print(means.to_string())
    for nt, group in df.groupby(NT):
        cells = tier[
            (tier.scope == str(nt)) & tier.group.isin(["tier_1", "tier_2", "tier_3"])
        ]
        check(
            cells.total.sum() == len(group) and cells.n.sum() == group[PRED].count(),
            "tiers",
        )
        for key in ["tier3"] + RISKS if nt else ["tier3"]:
            split = arms[(arms.nt == nt) & (arms.flag == key)]
            check(
                split.total.sum() == len(group)
                and split.n.sum() == group[PRED].count(),
                "flag coverage",
            )
    for row in table("contrasts").query("scope=='eligible'").itertuples():
        x = pos[pos[NT].isin(map(int, row.lengths.split(",")))]
        stats = x.groupby([NT, row.flag])[["abs_nt", "within10", "signed_nt"]].mean()
        expected = stats.xs(1, level=1).mean() - stats.xs(0, level=1).mean()
        np.testing.assert_allclose(expected, [row.abs_nt, row.within10, row.signed_nt])
    zero = valid[valid[NT] == 0]
    for r in table("zero_tests").itertuples():
        for code in (0, 1):
            z = zero[zero.level_supported == code]
            event = (
                z.wrong_status
                if r.endpoint == "wrong"
                else z[PRED] > int(r.endpoint[5:])
            )
            check(
                len(z) == getattr(r, "n" + str(code))
                and event.sum() == getattr(r, "k" + str(code)),
                "zero counts",
            )
    y = table("curves")
    for r in table("correlations").itertuples():
        x = pos[pos[NT] == r.nt]
        check(x[r.metric].count() == r.n, "continuous coverage")
        check(y[(y.nt == r.nt) & (y.metric == r.metric)].n.sum() == r.n, "ties")
    reg = table("coefficients")
    check(
        reg.q_bh.count() == 24 and reg.query("spec=='main'").n.eq(len(pos)).all(),
        "coefficients",
    )
    figures = out / "charts"
    charts = load(figures / "figures.json")
    check(
        charts["code"] == digest(HERE / "plot.py")
        and charts["analysis"] == digest(out / "analysis.json"),
        "render inputs",
    )
    check(len(charts["sha256"]) == 16, "missing figures")
    for key, sha in charts["sha256"].items():
        path = figures / key
        check(digest(path) == sha, "figure hash")
        if path.suffix == ".svg":
            check(ET.parse(path).find(".//{*}text") is not None, "missing text")
        if path.suffix == ".pdf":
            check(path.read_bytes().rstrip().endswith(b"%%EOF"), "incomplete PDF")
    print(
        f"Verified {len(df)} validation rows, {len(valid)} predictions, "
        f"{len(meta['sha256']) - 1} aggregate tables and "
        f"{len(charts['sha256'])} figure exports."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-name", required=True)
    verify(parser.parse_args().output_name)

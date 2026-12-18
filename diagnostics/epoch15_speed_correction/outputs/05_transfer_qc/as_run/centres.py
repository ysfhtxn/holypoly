"""Additional calibration sensitivity with no reuse of evaluation IDs."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pod5
from locked import digest, fixed_config, load_rows, read
from transfer import LIMIT, SEED, key, now

from holypoly.datasets.prepare_timing_reference import scan_timing_references
from holypoly.training.data import _parse_manifest_row


def main():
    """Use B legacy train for a selection-matched centre and A train by file."""
    out = Path(sys.argv[1]).resolve(strict=True)
    assert not out.is_relative_to(
        Path(os.environ["HOLYPOLY_DATA_ROOT"]).resolve(strict=True)
    )
    alt = Path(sys.argv[2])
    prov, _, _ = fixed_config(out.parent / "01_validation")
    info = read(out / "collection.json")
    assert digest(alt) == info["source_sha"]
    start = now()
    rows = sorted(
        (r for r in load_rows(alt) if r["split"] == "train"),
        key=lambda r: key(r["read_id"]),
    )[:1400]
    recs = {
        r["read_id"]: _parse_manifest_row(r, i + 2, alt) for i, r in enumerate(rows)
    }
    assert len(recs) == 1400
    (bam,) = {r.bam_path for r in recs.values()}
    assert bam == Path(info["B"]["bam"])
    if (out / "B_time.tsv").exists():
        df = pd.read_csv(out / "B_time.tsv", sep="\t")
        legacy = df[df.cohort.eq("legacy_train")]
        assert set(legacy.read_id) == set(recs)
        assert df.read_id.is_unique and len(df) == 2940 and df.start_sec.notna().all()
        assert set(df[df.cohort.ne("legacy_train")].read_id) == {
            r["read_id"]
            for r in load_rows(out / "B_audit.tsv")
            if r["cohort"] != "calibration"
        }
        count = LIMIT
        found = sum(legacy.timing.ne("missing"))
    else:
        data, _, count, _ = scan_timing_references(bam, recs, max_records=LIMIT)
        assert count == LIMIT
        legacy = pd.DataFrame(
            [
                dict(
                    read_id=uid,
                    cohort="legacy_train",
                    nominal_length_nt=rec.nominal_length_nt,
                    s_local=data.get(uid, {}).get("reference_samples_per_base", np.nan),
                    timing=data.get(uid, {}).get("reference_status", "missing"),
                )
                for uid, rec in recs.items()
            ]
        )
        b = pd.read_csv(out / "B_audit.tsv", sep="\t")
        df = pd.concat(
            [legacy, b.loc[b.cohort.ne("calibration"), legacy.columns]],
            ignore_index=True,
        )
        assert df.read_id.is_unique and len(df) == 2940
        (pod,) = {r.pod5_path for r in recs.values()}
        assert set(b.pod5_file_id.dropna()) == {pod.name}
        with pod5.Reader(pod) as stream:
            times = pd.DataFrame(
                [
                    dict(
                        read_id=str(r.read_id),
                        start_sec=r.start_sample / r.run_info.sample_rate,
                        channel=r.pore.channel,
                        well=r.pore.well,
                        termination=r.end_reason.reason.name,
                    )
                    for r in stream.reads(
                        selection=df.read_id.tolist(), missing_ok=False
                    )
                ]
            )
        df = df.merge(times, on="read_id", validate="1:1", how="left")
        assert df.start_sec.notna().all()
        dest = out / "B_time.tsv"
        if dest.exists():
            pd.testing.assert_frame_equal(
                df, pd.read_csv(dest, sep="\t"), check_dtype=False
            )
        else:
            df.to_csv(dest, sep="\t", index=False, mode="x")
        found = len(data)
    path = prov["files"]["length_manifest"]
    assert digest(path) == prov["sha256"]["length_manifest"]
    a = pd.read_csv(
        path, sep="\t", usecols=["pod5_file_id", "s_local", "split", "read_id"]
    )
    assert a.read_id.is_unique and not set(a.read_id).intersection(df.read_id)
    train = a[a.split.eq("train")]
    assert len(train) == 55990 and np.isclose(
        train.s_local.median(), 11.9375, atol=1e-12, rtol=0
    )
    af = train.groupby("pod5_file_id").s_local.agg(["size", "median"])
    af.to_csv(out / "A_train_centres.tsv", sep="\t", mode="x")
    info = dict(
        start=start,
        end=now(),
        seed=SEED,
        timing_sha=digest(out / "B_time.tsv"),
        script=digest(__file__),
        command=sys.argv,
        scan=count,
        input_sha=digest(alt),
        found=int(found),
        usable=int(legacy.timing.eq("ok").sum()),
        b_train_centre=float(legacy.loc[legacy.timing.eq("ok"), "s_local"].median()),
    )
    print(
        info,
        af,
        df[df.nominal_length_nt.eq(60)]
        .groupby("cohort")[["start_sec", "s_local", "channel"]]
        .median(),
        flush=True,
    )
    with (out / "centres.json").open("x") as stream:
        json.dump(info, stream, indent=2)


if __name__ == "__main__":
    main()

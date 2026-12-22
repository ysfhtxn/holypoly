"""Read-only provenance, case selection and matched timing for the stability winner."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import (
    CLASSES,
    FILE,
    FLAGS,
    LABEL,
    NT,
    PROJECT,
    check,
    local_files,
    local_roots,
    read_json,
    relocated,
    sha,
    table,
)

from holypoly.training.v5b_sampling import fingerprint

TAG = "lr3e-4_e6_2048"
NAME = re.compile("[a-zA-Z0-9][a-zA-Z0-9._-]*")


def select_pages(df, seed, per_group):
    """Sample independent error strata and pair controls by file and log speed."""
    rng = np.random.default_rng(seed)
    pages = []
    for nt, group in df.loc[df[TAG + "_status"].ne("failure")].groupby(NT):
        delta = group[TAG] - nt
        count = per_group if nt else per_group * 3 // 2
        controls = group[delta.abs().le(10)]
        cases = []
        for band, mask in (("under", delta.lt(-10)), ("over", delta.gt(10))):
            for uid in rng.permutation(group.index[mask])[:count]:
                cases.append(
                    dict(read_id=uid, band=band, paired_id="", nominal_length_nt=nt)
                )
        pages.extend(cases)
        selected = {}
        # Share the control quota fairly between the two tails.
        for i in rng.permutation(len(cases)):
            if len(selected) >= count:
                break
            case = cases[i]
            row = group.loc[case["read_id"]]
            pool = controls[
                controls[FILE].eq(row[FILE]) & ~controls.index.isin(selected)
            ]
            if len(pool):
                partner = np.log(pool.s_local / row.s_local).abs().idxmin()
                selected[partner] = case["read_id"]
                case["paired_id"] = partner
        remaining = controls.index[~controls.index.isin(selected)]
        for uid in rng.permutation(remaining)[: count - len(selected)]:
            selected[uid] = ""
        for uid, other in selected.items():
            pages.append(
                dict(read_id=uid, band="within", paired_id=other, nominal_length_nt=nt)
            )
    check(pages, "no reviewable validation records")
    result = pd.DataFrame(pages).set_index("read_id")
    check(result.index.is_unique, "duplicate atlas page")
    result["page"] = np.arange(1, len(result) + 1)
    return result


def prepare(args):
    """Resolve the exact C5 fork. Preflight only opens small validation archives."""
    paths, work, data = local_roots(args.config)
    check(NAME.fullmatch(args.source) and NAME.fullmatch(args.name), "invalid run name")
    results = work / paths.results_dir
    source = results / "v5b_stability" / args.source
    check(source.resolve() == source and source.is_relative_to(work), "invalid source")
    info = read_json(source / "complete.json")
    folder = source / "p0" / "lr3e-4_e6"
    stage = read_json(source / "p0/complete.json")
    schedule = read_json(folder / "schedule.json")
    trained = read_json(folder / "training.json")
    ckpt = folder / "step_2048.pt"
    pred = folder / "validation_2048" / "reads.tsv"
    digest = info["predictions"]["p0"][TAG]
    check(
        info["status"] == stage["status"] == "complete"
        and stage["stage"] == "p0"
        and not info["test_evaluated"]
        and info["label_source"] == LABEL
        and schedule["run_id"] == args.source
        and schedule["pooling"] == "sum"
        and schedule["status_policy"] == "shared"
        and schedule["epoch"] == 6
        and schedule["head_learning_rate"] == 3e-4
        and schedule["encoder_learning_rate"] == 1e-5
        and schedule["streams"]["length_validation"]["order"] == info["order"]
        and trained["frozen_verified"]
        and trained["origin"]["sha256"] == info["checkpoint_sha256"]
        and trained["origin"]["global_step"] == 17500
        and trained["global_step"] == 21000
        and ckpt.resolve() == ckpt
        and ckpt.is_file()
        and ckpt.stat().st_size > 0
        and pred == source / digest["path"]
        and pred.resolve() == pred
        and sha(pred) == digest["sha256"],
        "wrong stability source, schedule or archived predictions",
    )
    parent_name = Path(trained["origin"]["checkpoint"]).parent.name
    check(NAME.fullmatch(parent_name), "invalid C5 parent")
    evaluation = results / "training_evaluation"
    parent = read_json(evaluation / parent_name / "run_summary.json")
    old_raw = Path(parent["pod5_root"])
    raw = paths.resolve_pod5_root() or old_raw.resolve(strict=True)
    out = results / "v5b_length_mechanism" / args.name
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and all(
            not out.is_relative_to(r)
            for r in (
                PROJECT,
                data,
                raw,
                work / "metadata",
                work / "inputs",
                work / "models",
            )
        )
        and not out.exists()
        and not out.is_symlink(),
        f"unsafe or existing output {out}",
    )
    hashes = info["model_source"]
    archive = args.archive
    quality = evaluation / "v5a_epoch15_validation"
    audit = read_json(quality / "analysis.json")
    qfile = quality / "validation_join.tsv"
    check(
        sha(archive / "provenance.json") == hashes["provenance"]
        and sha(archive / "validation.tsv") == audit["source_hashes"]["validation.tsv"]
        and sha(archive / "analysis_check.json")
        == audit["source_hashes"]["analysis_check.json"]
        and sha(qfile) == audit["sha256"][qfile.name]
        and audit["source_hashes"]["quality"] == hashes["quality"],
        "changed validation or timing source",
    )
    meta = local_files(read_json(archive / "provenance.json"), parent, work, data)
    cfg = parent["joint_config"]
    check(
        parent["checkpoint_sha256"] == info["checkpoint_sha256"]
        and cfg["v5b"]["inputs"] == hashes
        and meta["head"] == info["model"]
        and info["model"]["length_head_type"] == "gated_rate_integral"
        and not info["model"]["use_exit_bias"]
        and meta["manifest_schema"] == info["manifest_schema"]
        and all(
            meta["sha256"][k] == hashes[k]
            for k in ("length_manifest", "bonito_weights", "model_config")
        ),
        "C5 metadata mismatch",
    )
    dataset = work / args.dataset_dir
    check(
        dataset.resolve() == dataset
        and dataset.is_relative_to(work)
        and sha(dataset / "v5_a_dataset.json") == hashes["v5_a_dataset"],
        "different V5-A dataset",
    )
    v5 = read_json(dataset / "v5_a_dataset.json")
    timing = read_json(archive / "analysis_check.json")
    previous = Path(v5["output_dir"]).parents[1]
    windows = relocated(Path(timing["timing_dir"]) / "window_audit.tsv", previous, work)
    qpath = dataset / "quality.tsv"
    check(
        qpath.resolve() == qpath
        and qpath.is_file()
        and timing["timing_sha"] == hashes["timing_table_sha256"]
        and (PROJECT / ".venv/bin/python").is_file(),
        "missing quality, timing or plotting environment",
    )
    saved = table(pred)
    df = table(archive / "validation.tsv")
    qc = table(qfile).loc[df.index]
    check(
        fingerprint(df.index) == info["order"]
        and saved.index.equals(df.index)
        and saved.model.eq(TAG).all()
        and saved.active_status.isin(CLASSES).all()
        and saved.active_status.equals(saved.shared_status)
        and saved.active_prob_zero_nt.equals(saved.prob_zero_nt)
        and saved.active_prob_zero_nt.between(0, 1).all()
        and saved.predicted_nt.equals(saved.saved_nt)
        and np.isfinite(saved.predicted_nt).all()
        and df.split.eq("validation").all()
        and df.label_source.eq(LABEL).all()
        and df.valid_frames.equals(saved.valid_frames)
        and all(
            saved[k].eq(qc[k]).all()
            for k in (
                NT,
                FILE,
                "split",
                "label_source",
                "label_status",
                "quality_tier",
                "speed_reliability",
            )
        )
        and all(
            saved[k].eq(df[k]).all()
            for k in (NT, FILE, "split", "label_source", "label_status")
        )
        and np.allclose(qc.s_local, df.s_local)
        and df.s_local.gt(0).all(),
        "validation identity, split or timing mismatch",
    )
    df = df[
        [
            NT,
            FILE,
            "label_source",
            "label_status",
            "split",
            "valid_frames",
            "chunk_start_sample",
            "chunk_end_sample",
            "raw_signal_length",
            "s_local",
        ]
    ].join(
        qc[
            [
                *FLAGS,
                "matching_spans",
                "speed_log_sd",
                "platform_stability",
                "platform_coverage",
                "head_gap_ms",
                "tail_gap_ms",
                "move_anomaly_fraction",
                "evidence_reason",
            ]
        ]
    )
    df[TAG] = saved.predicted_nt
    df[TAG + "_status"] = saved.active_status
    df["saved_prob_zero"] = saved.active_prob_zero_nt
    pages = select_pages(df, args.seed, args.per_group)
    if not args.full:
        df = df[df.index.isin(pages.index)].copy()
    plan = dict(
        mode="full" if args.full else "smoke",
        output=str(out),
        source=str(source),
        model=TAG,
        checkpoint=str(ckpt),
        checkpoint_sha256=trained["sha256"][ckpt.name],
        origin_sha256=info["checkpoint_sha256"],
        global_step=19548,
        epoch=6,
        step_in_epoch=2048,
        seed=args.seed,
        training_seed=info["seed"],
        selected=len(df),
        pages=len(pages),
        order=fingerprint(df.index),
        signal_mib=round(4 * int(df.raw_signal_length.sum()) / 2**20, 2),
        model_mib=round(
            (ckpt.stat().st_size + Path(meta["files"]["bonito_weights"]).stat().st_size)
            / 2**20,
            2,
        ),
        metadata_mib=round(
            sum(
                v.stat().st_size
                for v in (Path(meta["files"]["length_manifest"]), qpath, windows)
            )
            / 2**20,
            2,
        ),
        raw_root=str(raw),
        original_raw=str(old_raw),
        settings=v5["settings"],
        model_config=meta["head"],
        files=meta["files"],
        standardisation=meta["standardisation"],
        manifest_schema=info["manifest_schema"],
        label_source=LABEL,
        coordinates=info["coordinates"],
        prediction_sha256=digest["sha256"],
        source_sha256=sha(source / "complete.json"),
        hashes=hashes,
        schedule=schedule,
        loss=info["loss"],
        lambda_basecall=info["lambda_basecall"],
        batch=cfg["length_batch_size"],
        train_median=timing["s0"],
        windows=str(windows),
        windows_sha256=timing["audit_sha"],
        quality=str(qpath),
        test_evaluated=False,
    )
    return df, pages, plan


def selected_rows(path, ids):
    """Stream mixed metadata, decoding only requested read IDs."""
    wanted = {uid.encode() for uid in ids}
    with path.open("rb") as stream:
        fields = stream.readline().decode().rstrip("\r\n").split("\t")
        check(fields[0] == "read_id", "missing ID key")
        for line in stream:
            if line.partition(b"\t")[0] in wanted:
                yield dict(
                    zip(fields, line.decode().rstrip("\r\n").split("\t"), strict=True)
                )


def enrich(df, plan):
    """Attach quality regions and ordinary timing windows without loading BAM."""
    from timing import alternatives

    qpath, win = Path(plan["quality"]), Path(plan["windows"])
    check(
        sha(qpath) == plan["hashes"]["quality"] and sha(win) == plan["windows_sha256"],
        "quality or window audit changed",
    )
    extra = pd.DataFrame(selected_rows(qpath, df.index)).set_index("read_id")
    check(extra.index.is_unique and len(extra) == len(df), "incomplete V5-A audit")
    extra = extra.loc[df.index]
    check(
        extra.status.eq("ok").all()
        and np.allclose(extra.s_local.astype(float), df.s_local)
        and extra.start_sample.astype(int).eq(df.chunk_start_sample).all()
        and extra.end_sample.astype(int).eq(df.chunk_end_sample).all(),
        "quality coordinates or s_local changed",
    )
    by_id = {uid: [] for uid in df.index}
    for row in selected_rows(win, df.index):
        by_id[row["read_id"]].append(row)
    speed = pd.DataFrame(
        [alternatives(by_id[uid], df.loc[uid], plan) for uid in df.index],
        index=df.index,
    )
    extra["sample_rate_hz"] = extra.sample_rate_hz.astype(float)
    return df.join(
        extra[
            [
                "sample_rate_hz",
                "move_anomaly_spans",
                "crossings",
                "unstable_runs_ms",
                "left_transition",
                "right_transition",
                "endpoint",
            ]
        ]
    ).join(speed)

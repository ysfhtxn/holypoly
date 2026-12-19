"""Validation archives, safe output paths and fixed case-control selection."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from holypoly.core.config import ConfigError, load_config

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ARCHIVE = HERE.parent / "epoch15_speed_correction/outputs/01_validation"
NT = "nominal_length_nt"
FILE = "pod5_file_id"
PRED = "regression_length_nt"
LABEL = "construct_nominal_weak_supervision"
CLASSES = ["poly_present", "zero_nt", "failure"]
FLAGS = [
    "quality_tier",
    "speed_reliability",
    "cross_head_platform",
    "internal_interruption",
    "multiple_platforms",
    "move_anomaly",
    "right_edge_unknown",
    "uncertain_boundary",
]
GROUPS = [
    "zero_conflict",
    "zero_improved",
    "positive_drop",
    "positive_control",
    "long_under",
]


def check(condition, reason):
    """Never disable validation when Python optimizations are enabled."""
    if not condition:
        raise ValueError(reason)


def local_roots(config):
    """Report the full effective path and the setting to fix on this host."""
    paths = load_config(config).paths
    roots = []
    for key in ("work_root", "data_root"):
        value = getattr(paths, key)
        if value is None or not value.is_dir():
            raise ConfigError(
                f"paths.{key}={value} 不是可访问的目录。"
                f"请设置 HOLYPOLY_{key.upper()} 或修改 {config} 中的 paths.{key}。"
                "环境变量优先于 YAML。"
            )
        roots.append(value.resolve(strict=True))
    return paths, *roots


def relocated(source, previous, current):
    """Translate only a recorded root, without needing access to the old mount."""
    original = Path(source)
    check(
        previous.is_absolute()
        and previous != Path(previous.anchor)
        and original.is_relative_to(previous)
        and ".." not in original.parts,
        f"archived path outside {previous}: {source}",
    )
    target = current / original.relative_to(previous)
    check(target.is_file(), f"missing local input: {target}")
    resolved = target.resolve(strict=True)
    check(resolved.is_relative_to(current), f"input escapes {current}: {target}")
    return resolved


def local_files(meta, summary, work, data):
    """Bind archived inputs to the same layout on the host, keeping hashes intact."""
    source = Path(summary["result_dir"])
    check(
        source.name == summary["run_id"]
        and source.parent.name == "training_evaluation",
        "unexpected training result layout",
    )
    previous = source.parents[2]
    files = dict(meta["files"])
    check(
        Path(files["model_config"]).parent == Path(meta["joint_config"]["model_dir"]),
        "unexpected archived model config",
    )
    for key in ("length_manifest", "model_config", "bonito_weights"):
        path = relocated(files[key], previous, work)
        check(not path.is_relative_to(data), f"invalid {key} in data_root")
        files[key] = str(path)
    return dict(meta, files=files)


def sha(path):
    """Digest an artifact without copying it."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    """Read a local JSON document."""
    return json.loads(path.read_text())


def table(path):
    """Reject duplicate or missing IDs before any alignment."""
    frame = pd.read_csv(
        path, sep="\t", float_precision="round_trip", dtype={FILE: str, "read_id": str}
    ).set_index("read_id")
    check(
        len(frame) and frame.index.is_unique and not frame.index.hasnans,
        f"invalid ID list in {path}",
    )
    return frame


def output_path(work, data, raw, results, name):
    """Keep new runs under results, excluding inputs and symlink redirects."""
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name), "invalid output name")
    parent = results / "v5b_gate_diagnostic"
    out = parent / name
    check(
        out == out.resolve()
        and out.is_relative_to(work)
        and all(
            not out.is_relative_to(p)
            for p in (
                data,
                raw,
                PROJECT,
                work / "metadata",
                work / "models",
                work / "inputs",
            )
        ),
        "unsafe diagnostic destination",
    )
    check(not out.exists() and not out.is_symlink(), f"output already exists: {out}")
    return out


def cases(df, threshold):
    """Masks can overlap. Keep all memberships for population summaries."""
    zero = df[NT].eq(0)
    dropped = df.C2.gt(threshold) & df.C3.le(threshold)
    control = (~zero) & df.C2.gt(threshold) & df.C3.gt(threshold)
    for key in ["C2", "C3"]:
        control &= (df[key] - df[NT]).abs().le(threshold)
    return pd.DataFrame(
        dict(
            zero_conflict=zero & df.A3_status.eq("zero_nt") & df.A3.gt(threshold),
            zero_improved=zero & dropped,
            positive_drop=(~zero) & dropped,
            positive_control=control,
            long_under=df[NT].isin([80, 100, 150]) & (df[NT] - df.C3).gt(threshold),
        )
    )


def shortlist(df, masks, seed, unit=30):
    """Pick unique review pages, matching drop/control pairs without replacement."""
    rng = np.random.default_rng(seed)
    chosen = {}

    def take(name, n):
        """Shuffle within nominal groups and rotate to include rare lengths."""
        eligible = df.loc[masks[name] & ~df.index.isin(chosen)]
        pools = [list(rng.permutation(g.index)) for _, g in eligible.groupby(NT)]
        for _ in range(n):
            if not pools:
                break
            pool = pools.pop(0)
            uid = pool.pop()
            chosen[uid] = (name, "")
            if pool:
                pools.append(pool)

    take("zero_conflict", unit)
    take("zero_improved", unit)
    take("positive_drop", unit * 2)
    controls = df.loc[masks.positive_control]
    for uid in list(chosen):
        if chosen[uid][0] != "positive_drop":
            continue
        row = df.loc[uid]
        pool = controls[(controls[NT] == row[NT]) & (controls[FILE] == row[FILE])]
        if pool.empty:
            continue
        match = np.log(pool.s_local / row.s_local).abs().idxmin()
        chosen[uid] = ("positive_drop", match)
        chosen[match] = ("positive_control", uid)
        controls = controls.drop(match)
    take(
        "positive_control",
        unit * 2 - sum(x[0] == "positive_control" for x in chosen.values()),
    )
    take("long_under", unit)
    review = pd.DataFrame.from_dict(
        chosen, orient="index", columns=["review_group", "paired_id"]
    )
    review.index.name = "read_id"
    check(len(review) > 0 and review.index.is_unique, "empty or duplicate review")
    review["page"] = np.arange(1, len(review) + 1)
    return review


def prepare(args):
    """Read only saved validation tables. Stat but do not load the checkpoints."""
    paths, work, data = local_roots(args.config)
    results = (work / paths.results_dir).resolve(strict=True)
    root = results / "training_evaluation"
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.prefix), "invalid prefix")
    run = {a: f"{args.prefix}-s{args.seed}-{a}" for a in "AC"}
    archive = args.archive.resolve(strict=True)
    quality = root / "v5a_epoch15_validation"
    ref = read_json(quality / "analysis.json")
    meta = read_json(archive / "provenance.json")
    hashes = {}
    for name in ("validation.tsv", "frames.npz", "provenance.json"):
        hashes[name] = sha(archive / name)
        check(hashes[name] == ref["source_hashes"][name], "changed archive " + name)
    join = quality / "validation_join.tsv"
    hashes[join.name] = sha(join)
    check(
        ref["status"] == "complete" and hashes[join.name] == ref["sha256"][join.name],
        "invalid quality archive",
    )
    cohort = table(archive / "validation.tsv")
    q = table(join)
    check(
        meta["epoch"] == 15
        and meta["split"] == "validation"
        and meta["labels"] == LABEL
        and meta["scalars"]["b_exit"] == 0
        and cohort.split.eq("validation").all()
        and cohort.label_source.eq(LABEL).all()
        and cohort.prediction_status.eq("ok").all()
        and len(cohort) == ref["matched"]
        and q.split.eq("validation").all()
        and set(q.index[q.prediction_status == "ok"]) == set(cohort.index),
        "unexpected validation cohort",
    )
    q = q.loc[cohort.index]
    for key in (FILE, NT, "label_status", "label_source"):
        check(cohort[key].eq(q[key]).all(), f"quality mismatch {key}")
    for k, v in [
        ("start_sample", "chunk_start_sample"),
        ("end_sample", "chunk_end_sample"),
        ("s_local", "s_local"),
    ]:
        check(np.allclose(q[k], cohort[v], atol=1e-7, rtol=1e-7), f"mismatched {k}")
    order = hashlib.sha256(("\n".join(cohort.index) + "\n").encode()).hexdigest()
    check(
        order == meta["order_sha256"] and cohort.s_local.gt(0).all(),
        "invalid ordering or speed",
    )
    cohort = cohort.join(q[FLAGS + ["matching_spans", "zero_control"]])
    cohort["E15"] = cohort[PRED]
    cohort["E15_status"] = cohort.shared_status
    names = (
        ["A3", "C2", "C3"] if not args.full else ["A1", "A2", "A3", "C1", "C2", "C3"]
    )
    checkpoints = {}
    summaries = {}
    for a, run_name in run.items():
        folder = root / run_name
        summary = read_json(folder / "run_summary.json")
        summaries[a] = summary
        joint = summary["joint_config"]
        plan = joint["v5b"]
        check(
            plan["validation_only"]
            and plan["arm"] == a
            and not plan["smoke_steps"]
            and plan["validation_sha256"]["length"] == order
            and joint["random_seed"] == args.seed
            and summary["completed_epoch"] >= 3
            and summary["run_id"] == run_name,
            f"unexpected V5-B run {run_name}",
        )
        for key in ["quality", "read_audit"]:
            check(
                plan["inputs"][key] == ref["source_hashes"][key], f"wrong {key} input"
            )
        check(
            plan["inputs"]["provenance"] == hashes["provenance.json"], "wrong reference"
        )
        for key in (
            "length_manifest_sha256",
            "model_config_sha256",
            "s_local_source",
            "poly_stride",
            "rate_beta",
            "s_local_clamp",
            "length_head_type",
            "use_exit_bias",
        ):
            check(joint[key] == meta["joint_config"][key], "incompatible " + key)
        for tag in names:
            if tag[0] != a:
                continue
            epoch = int(tag[1])
            path = folder / f"validation_{epoch:04d}.tsv"
            pred = table(path)
            hashes[tag] = sha(path)
            check(
                pred.index.equals(cohort.index)
                and np.isfinite(pred[PRED]).all()
                and pred.shared_status.isin(CLASSES).all(),
                f"bad predictions {tag}",
            )
            for key in [
                "split",
                FILE,
                NT,
                "label_source",
                "quality_tier",
                "speed_reliability",
            ]:
                check(pred[key].eq(cohort[key]).all(), f"{tag} mismatch {key}")
            cohort[tag] = pred[PRED]
            cohort[tag + "_status"] = pred.shared_status
            path = (
                work / paths.models_dir / run_name / f"heads.epoch_{epoch:04d}.pt"
            ).resolve(strict=True)
            check(
                path.is_relative_to(work)
                and not path.is_relative_to(data)
                and path.is_file()
                and path.stat().st_size > 0,
                "bad checkpoint path",
            )
            checkpoints[tag] = path
    a, c = summaries.values()
    check(
        a["initial_parameters_sha256"] == c["initial_parameters_sha256"]
        and a["pod5_root"] == c["pod5_root"],
        "unpaired training runs",
    )
    raw = paths.resolve_pod5_root() or Path(a["pod5_root"])
    if not raw.is_dir():
        raise ConfigError(
            f"POD5 根目录不可访问 {raw}，请设置 HOLYPOLY_POD5_ROOT"
            " 指向本机同一批 POD5 的根目录。"
        )
    raw = raw.resolve(strict=True)
    destination = output_path(work, data, raw, results, args.name)
    meta = local_files(meta, a, work, data)
    for summary in summaries.values():
        check(
            summary["joint_config"]["model_dir"] == meta["joint_config"]["model_dir"],
            "unexpected archived model directory",
        )
    masks = cases(cohort, args.threshold_nt)
    review = shortlist(cohort, masks, args.seed)
    keep = (
        cohort.index.isin(review.index) if not args.full else np.ones(len(cohort), bool)
    )
    df = cohort.loc[keep].copy()
    plan = dict(
        mode="full" if args.full else "smoke",
        runs=run,
        models=names + ["E15"],
        work_root=str(work),
        data_root=str(data),
        pod5_root=str(raw),
        original_pod5_root=a["pod5_root"],
        source_validation=len(cohort),
        excluded_timing=ref["n"] - len(cohort),
        selected=len(df),
        unique_raw_samples=int(df.raw_signal_length.sum()),
        signal_mib=round(4 * df.raw_signal_length.sum() / 2**20, 2),
        checkpoint_mib=round(
            sum(p.stat().st_size for p in checkpoints.values()) / 2**20, 2
        ),
        candidates=masks.sum().to_dict(),
        review=review.review_group.value_counts().to_dict(),
        matched_pairs=int(
            (review.review_group.eq("positive_drop") & review.paired_id.ne("")).sum()
        ),
        output=str(destination),
        input_sha256=hashes,
        order_sha256=order,
    )
    return (
        df,
        review,
        masks.loc[df.index],
        np.flatnonzero(keep),
        meta,
        summaries,
        raw,
        checkpoints,
        plan,
    )

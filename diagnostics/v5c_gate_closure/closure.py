"""V5-C P0–P5 odd Gate closure, matched duration probes and fixed baselines."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from archives import PRIORITIES, read_long
from audit import intact, setup
from closure_scores import baselines, benefits, panel_effects
from cohort import LABEL, NT, PROJECT, check, local_roots, read_json, sha, table
from controls import specs
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from odd_regions import CUT, analyze, platform_mask
from paired import cached_chunks
from phase_metrics import HALF_ATOL, units
from physics import cache_size
from probe import checked
from quick import FIELDS
from repeat_probe import COPIES, DONOR_FRAMES, probe, repeat_plan
from run import write_json
from tracking import STEPS, TAGS

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
QC = [
    "matching_spans",
    "sample_rate_hz",
    "cross_head_platform",
    "right_edge_unknown",
    "uncertain_boundary",
    "multiple_platforms",
]


def options():
    """Require explicit opt-in and simple source and destination names."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("stage", choices=("all", "cpu", *PRIORITIES), type=str.lower)
    p.add_argument("--source", required=True, help="completed full v5c_gate_phase run")
    p.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    p.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    p.add_argument("--smoke", action="store_true", help="two intact batches for P0–P3")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = p.parse_args()
    if not all(NAME.fullmatch(v) for v in (args.source, args.name)):
        p.error("provide simple --source and --name")
    return args


def output_path(results, work, data, pod5, raw, name):
    """Disallow existing results, symlinks and any writing under input roots."""
    out = results / HERE.name / name
    deny = [PROJECT, data, raw, work / "metadata", work / "inputs", work / "models"]
    if pod5:
        deny.append(pod5.resolve())
    check(
        NAME.fullmatch(name)
        and out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in deny),
        "unsafe output",
    )
    check(
        not out.exists() and not out.is_symlink(), f"use a fresh --name, {out} exists"
    )
    return out


def validate_scores(scores, phase):
    """Check the validation grid, table order and the unmodified duration formulas."""
    plan = phase["input_plan"]
    head = plan["model_config"]
    full = scores[scores.model.eq("c5")].set_index("read_id")
    check(
        set(scores.model) == set(TAGS)
        and len(full) == phase["validation_n"]
        and full.index.is_unique
        and full.index.notna().all()
        and fingerprint(full.index) == phase["validation_order"] == plan["order"]
        and scores.step.eq(STEPS[-1]).all()
        and scores.label_source.eq(LABEL).all()
        and all(
            x.set_index("read_id")[FIELDS].equals(full[FIELDS])
            for _, x in scores.groupby("model")
        ),
        "unpaired validation scores",
    )
    u = units(scores, head)
    n = scores.chunk_end_sample - scores.chunk_start_sample
    check(
        scores.s_local.gt(0).all()
        and scores.valid_frames.eq((n + 5) // 6).all()
        and scores.groupby("model").alpha.nunique().eq(1).all()
        and np.allclose(scores.raw_duration_nt, n * u / 6, atol=1e-6, rtol=0)
        and np.allclose(
            scores.floor_nt,
            (scores.valid_frames // 2) * u * scores.alpha,
            atol=1e-6,
            rtol=0,
        )
        and scores.half_match.eq(
            (scores.gate_sum - scores.valid_frames // 2).abs() <= HALF_ATOL
        ).all()
        and scores.failure.eq(scores.shared_status.eq("failure")).all()
        and scores.zero.eq(scores.shared_status.eq("zero_nt")).all()
        and np.allclose(
            scores.predicted_nt,
            u * scores.alpha * scores.gate_sum + scores.rate_correction_nt,
            atol=0.01,
            rtol=0,
        ),
        "inconsistent phase score or status",
    )
    return full


def validate_frames(frames, panel, scores):
    """Verify four contiguous candidate-relative frame series and partial ends."""
    check(
        set(frames.model) == set(TAGS)
        and frames.gate.between(0, 1).all()
        and frames.rate.gt(0).all(),
        "invalid Gate or Rate",
    )
    for tag in TAGS:
        df = frames[frames.model.eq(tag)]
        groups = df.groupby("read_id", sort=False)
        ref = scores[scores.model.eq(tag)].set_index("read_id").loc[panel.index]
        counts = panel.valid_frames.to_numpy()
        starts = (
            np.repeat(panel.chunk_start_sample.to_numpy(), counts)
            + df.frame.to_numpy() * 6
        )
        ends = np.minimum(
            starts + 6, np.repeat(panel.chunk_end_sample.to_numpy(), counts)
        )
        check(
            groups.size().equals(panel.valid_frames)
            and groups.cumcount().eq(df.frame).all()
            and df.phase.eq(df.frame % 2).all()
            and np.array_equal(starts, df.start_sample)
            and np.array_equal(ends, df.end_sample)
            and np.allclose(groups.gate.sum(), ref.gate_sum, rtol=0, atol=1e-5)
            and np.allclose(
                groups.contribution_nt.sum(), ref.predicted_nt, rtol=0, atol=0.01
            ),
            f"archived frame mismatch {tag}",
        )


def prepare(args):
    """Bind the signed phase run, matching QC archive and exact trajectory endpoint."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, done = parent(results, "v5c_gate_phase", args.source)
    phase = read_json(checked(root, "plan.json", done))
    plan = phase["input_plan"]
    check(
        not phase["smoke"]
        and not done["smoke"]
        and not phase["test_evaluated"]
        and not plan["test_evaluated"]
        and tuple(done["stages"]) == PRIORITIES
        and phase["steps"] == STEPS[-1]
        and phase["controls"] == specs(TAGS)
        and phase["half_atol"] == HALF_ATOL
        and plan["gate_cut"] == CUT
        and plan["model_config"]["poly_stride"] == 6
        and not plan["model_config"]["use_exit_bias"]
        and plan["coordinates"] == "raw sample [start,end)",
        "use a complete full phase run",
    )
    out = output_path(
        results,
        work,
        data,
        paths.pod5_root,
        Path(plan["raw_root"]).resolve(),
        args.name,
    )
    stages = (
        PRIORITIES
        if args.stage == "all"
        else tuple(k for k in PRIORITIES if k != "p3")
        if args.stage == "cpu"
        else (args.stage,)
    )
    scores = read_long(checked(root, "p5_reads.tsv", done))
    full = validate_scores(scores, phase)
    job = SimpleNamespace(
        root=root,
        phase=phase,
        plan=plan,
        scores=scores,
        steps=phase["steps"],
        out=out,
        stages=stages,
        smoke=args.smoke,
        tags=(),
        panel=full.iloc[:0],
        frames=None,
    )
    print("Stages", stages, "source", root.name, "validation", len(full), "output", out)
    if not set(stages).intersection(PRIORITIES[:4]):
        return job
    panel = table(checked(root, "panel.tsv", done))
    batch = plan["batch"]
    check(
        len(panel) == phase["panel_n"]
        and fingerprint(panel.index) == phase["panel_order"]
        and panel.index.equals(intact(full, panel.index, batch).index)
        and len(panel) % batch == 0
        and panel[FIELDS].equals(full.loc[panel.index, FIELDS])
        and np.allclose(panel.nt_per_unit, units(panel, plan["model_config"])),
        "panel or order mismatch",
    )
    frames = read_long(checked(root, "p1_frames.tsv", done))
    validate_frames(frames, panel, scores)
    if args.smoke:
        panel = pd.concat([panel[panel[NT] == k].head(batch) for k in (0, 150)])
        check(
            len(panel) == 2 * batch
            and panel.index.equals(intact(full, panel.index, batch).index),
            "smoke batch not intact",
        )
        frames = frames[frames.read_id.isin(panel.index)]
    panel = panel.join(full[["shared_status", "alpha", "half_match"]])
    job.frames = frames
    job.panel = panel
    print(
        "Panel", len(panel), panel.groupby(NT).size().to_dict(), "frames", len(frames)
    )
    if not set(stages).intersection(("p1", "p2", "p3")):
        return job

    def ancestor(key):
        """Resolve a previous run on the current machine using its receipt hash."""
        link = phase["sources"][key]
        return parent(results, "v5b_" + key, link["source"], link["sha256"])

    folder, receipt = ancestor("length_mechanism")
    qc = table(checked(folder, "08_summary/read_decomposition.tsv", receipt))
    check(
        qc.split.eq("validation").all()
        and qc[FIELDS].equals(full[FIELDS])
        and qc.sample_rate_hz.eq(
            plan["settings"]["calibration"]["sample_rate_hz"]
        ).all(),
        "unpaired platform evidence",
    )
    job.panel = panel.join(qc[QC])
    supported = sum(platform_mask(r).any() for r in job.panel.itertuples())
    print("Provisional platform support", supported, "/", len(panel))
    if "p1" in stages or "p3" in stages:
        job.src, receipt = ancestor("length_limits")
        job.entries = read_json(checked(job.src, "signals.json", receipt))["entries"]
        print("Signal cache MiB", cache_size(job.src, job.entries))
    if "p3" in stages:
        job.spec = repeat_plan(job.panel, plan)
        check(job.spec.supported.any(), "no interior donor in selected batches")
        job.source, job.receipt = parent(
            results, "v5c_trajectory", phase["source"], phase["source_sha256"]
        )
        job.old = read_json(checked(job.source, "plan.json", job.receipt))
        check(
            not job.receipt["smoke"]
            and job.old["steps"] == job.steps
            and all(
                job.old[k] == phase[k]
                for k in ("controls", "input_plan", "sources", "validation_order")
            ),
            "different trajectory endpoint",
        )
        job.tags = TAGS
        size = 0
        for tag in job.tags:
            key = f"{tag}/final.pt"
            path = job.source / key
            check(
                path.resolve() == path
                and path.is_file()
                and key in job.receipt["sha256"],
                "missing or unsafe checkpoint",
            )
            size += path.stat().st_size
        print(
            "P3 matched donors",
            int(job.spec.supported.sum()),
            "of",
            len(panel),
            "copies",
            COPIES,
            "weights MiB",
            round(size / 2**20, 1),
        )
    return job


def execute(args, job):
    """Keep all artifacts in a fresh directory and publish only complete runs."""
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(
        not job.tags or re.fullmatch("[0-9]+", gpu),
        "export GPU_ID as a single physical index",
    )
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            command=sys.argv,
            options=vars(args),
            config_sha256=sha(args.config),
            source=job.root,
            source_sha256=sha(job.root / "complete.json"),
            input_plan=job.plan,
            steps=job.steps,
            seed=job.plan["training_seed"],
            controls=job.phase["controls"],
            sources=job.phase["sources"],
            validation_order=job.phase["validation_order"],
            panel_order=fingerprint(job.panel.index),
            panel_n=len(job.panel),
            validation_n=job.phase["validation_n"],
            stages=job.stages,
            smoke=job.smoke,
            gate_cut=CUT,
            half_atol=HALF_ATOL,
            copies=COPIES,
            donor_frames=DONOR_FRAMES,
            test_evaluated=False,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            code={p.name: sha(p) for p in HERE.iterdir() if p.suffix in (".py", ".sh")},
            python=sys.version,
            pandas=pd.__version__,
            numpy=np.__version__,
        )
        device = setup(out, job.plan, record, gpu) if job.tags else None
        write_json(out / "plan.json", record)

        def save(tables):
            """Persist a set of independent, named TSV tables exactly once."""
            for k, df in tables.items():
                save_table(df, out / f"{k}.tsv")

        if len(job.panel):
            save_table(job.panel.reset_index(), out / "panel.tsv")
        if "p4" in job.stages:
            gains = benefits(job.scores)
            save(gains)
        if "p5" in job.stages:
            save(baselines(job.scores))
        raw = None
        if "p1" in job.stages or "p3" in job.stages:
            raw = cached_chunks(
                job.src,
                job.entries,
                job.panel,
                job.plan["settings"]["chunk_size_samples"],
            )
        if set(job.stages).intersection(("p0", "p1", "p2")):
            tables = analyze(job.panel, job.frames, job.plan, job.stages, raw)
            save(tables)
            if "p4" in job.stages:
                save(panel_effects(tables, gains["p4_reads"]))
        if job.tags:
            save(probe(job, raw, device))
        hashes = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        check(all(k + "_summary.tsv" in hashes for k in job.stages), "missing stage")
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                stages=job.stages,
                smoke=job.smoke,
                test_evaluated=False,
                sha256=hashes,
            ),
        )
        print("Completed", out)
    except BaseException as exc:
        write_json(
            out / "failure.json",
            dict(status="failure", finished=utc(), reason=str(exc)),
        )
        raise


if __name__ == "__main__":
    args = options()
    try:
        job = prepare(args)
        if args.run:
            execute(args, job)
        else:
            print("Preflight only. No signals, manifests, weights, GPU or output.")
    except (ValueError, FileNotFoundError, ConfigError) as exc:
        raise SystemExit(str(exc)) from exc

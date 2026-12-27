"""V5-C VII. Frozen Gate profiles and held-out diagnostics of the status readout."""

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
from audit import setup
from cohort import FILE, LABEL, NT, PROJECT, check, local_roots, read_json, sha, table
from duration_study import prepare_gpu
from duration_tables import MODELS
from main import parent
from measures import save_table
from mechanism import utc
from mechanism_inputs import NAME
from probe import checked
from run import write_json
from saturation_study import validation
from window_metrics import ID

from holypoly.core.config import ConfigError
from holypoly.training.v5b_sampling import fingerprint

HERE = Path(__file__).resolve().parent
LONG = PRIORITIES[:3]
NATURAL = PRIORITIES[3:]


def options():
    """Write only on explicit request. The default replay is the fast panel."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "stage", type=str.lower, choices=(*PRIORITIES, "long", "natural", "all")
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--name", required=True)
    local = Path("configs/local.yaml")
    parser.add_argument(
        "--config",
        type=Path,
        default=local if local.is_file() else Path("configs/default.yaml"),
    )
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--smoke", action="store_true")
    size.add_argument(
        "--full-validation", action="store_true", help="P3–P5 on all validation reads"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not all(NAME.fullmatch(x) for x in (args.name, args.source)):
        parser.error("use simple --source and --name")
    return args


def split_panel(full, seed, limit):
    """Use the same calibration/evaluation roles at every nested sample size."""
    rng = np.random.default_rng(seed)
    role = pd.Series("unused", index=full.index)
    for _, group in full.groupby(NT):
        shuffled = rng.permutation(group.index)
        for i, name in enumerate(("calibration", "evaluation")):
            ids = shuffled[i::2]
            if limit:
                ids = ids[: limit // 2]
            role.loc[ids] = name
    chosen = full.loc[role.ne("unused")].assign(role=role)
    check(
        chosen.index.is_unique
        and all(set(g[NT].eq(0)) == {False, True} for _, g in chosen.groupby("role"))
        and chosen.role.nunique() == 2,
        "invalid held-out split",
    )
    return chosen


def annotations(results, job):
    """Read only validation metadata. Never use the historical model's logits."""
    qc, rc = parent(
        results, "v5b_length_mechanism", job.plan["output"], job.timing_hash
    )
    metrics = table(checked(qc, "08_summary/read_decomposition.tsv", rc))
    quality = results / "training_evaluation" / "v5a_epoch15_validation"
    audit = read_json(quality / "analysis.json")
    reference = table(checked(quality, "validation_join.tsv", audit)).loc[
        job.full.index
    ]
    fields = [NT, FILE, "label_source", "split"]
    check(
        audit["source_hashes"]["quality"] == job.plan["hashes"]["quality"]
        and reference[fields].equals(job.full[fields])
        and metrics.index.equals(job.full.index)
        and reference.loc[job.full[NT].eq(0), "zero_control"].notna().all()
        and np.isfinite(metrics[["platform_coverage", "signal_mad_pa"]]).all().all(),
        "changed V5-A zero controls or timing audit",
    )
    job.quality_hash = audit["sha256"]["validation_join.tsv"]
    return job.full.join(
        metrics[["quality_tier", "platform_coverage", "signal_mad_pa"]]
    ).join(reference[["zero_control"]])


def prepare(args):
    """Verify stages VI and V and check paths, but do not load signals or weights."""
    paths, work, data = local_roots(args.config)
    results = work / paths.results_dir
    root, done = parent(results, "v5c_gate_saturation", args.source)
    meta = read_json(checked(root, "plan.json", done))
    prior, receipt = parent(
        results, "v5c_gate_transition", meta["source"], meta["source_sha256"]
    )
    old = read_json(checked(prior, "plan.json", receipt))
    for run, rc in [(meta, done), (old, receipt)]:
        check(
            not run["smoke"]
            and not rc["smoke"]
            and not run["training"]
            and not run["test_evaluated"]
            and run["stages"] == rc["stages"] == list(PRIORITIES)
            and run["arms"] == [[m, "tuned"] for m in MODELS],
            "use a completed, non-smoke stage VI all run",
        )
    plan = meta["input_plan"]
    check(
        all(
            old[k] == meta[k]
            for k in ("input_plan", "trace_sha256", "timing_sha256", "seed", "controls")
        )
        and plan["model_config"]["poly_stride"] == 6
        and not plan["model_config"]["use_exit_bias"]
        and all(meta["controls"][m]["rate_beta"] == 0 for m in MODELS)
        and plan["coordinates"] == "raw sample [start,end)"
        and meta["transformer_layers"] == 18,
        "incompatible endpoints or timing",
    )
    out = results / HERE.name / args.name
    deny = [
        PROJECT,
        data,
        Path(plan["raw_root"]).resolve(),
        work / "inputs",
        work / "models",
        work / "metadata",
    ]
    if paths.pod5_root:
        deny.append(paths.pod5_root.resolve())
    check(
        out.resolve() == out
        and out.is_relative_to(work)
        and not any(out.is_relative_to(p) for p in deny)
        and not out.exists()
        and not out.is_symlink(),
        "unsafe or existing output, use a fresh --name",
    )
    stages = {"long": LONG, "natural": NATURAL, "all": PRIORITIES}.get(
        args.stage, (args.stage,)
    )
    full = validation(results, prior, receipt, old)
    panel = table(checked(root, "panel.tsv", done))
    check(
        panel.equals(table(checked(prior, "panel.tsv", receipt)))
        and fingerprint(panel.index) == old["panel_order"]
        and len(panel) == meta["panel_n"],
        "changed long panel",
    )
    job = SimpleNamespace(
        out=out,
        root=root,
        source_hash=sha(root / "complete.json"),
        plan=plan,
        stages=stages,
        seed=meta["seed"],
        full=full,
        panel=panel,
        arms=tuple(map(tuple, meta["arms"])),
        controls=meta["controls"],
        timing_hash=meta["timing_sha256"],
        natural=None,
        long=bool(set(stages) & set(LONG)),
        quality_hash=None,
        pair_ids=None,
    )
    print("Stage VI source", root, "requested", stages, "output", out)
    print("Checking inherited panel coordinates only (no sliding-window replay).")
    prepare_gpu(job, results, old, args.smoke)
    ids = pd.Index([], name=ID, dtype=object)
    if job.long:
        ids = job.panel.index
        job.anchor = (
            read_long(checked(root, "p0_reads.tsv", done))
            .set_index(["model", ID])
            .sort_index()
        )
        check(
            job.anchor.index.is_unique
            and all(
                job.anchor.loc[tag].loc[ids, NT].equals(job.panel[NT]) for tag in MODELS
            ),
            "stage VI endpoints do not align",
        )
        if "p0" in stages:
            check(
                (PROJECT / ".venv/bin/python").is_file(),
                "P0 needs the project .venv with Matplotlib",
            )
            subprocess.run(
                [
                    str(PROJECT / ".venv/bin/python"),
                    "-B",
                    "-c",
                    "import importlib.util as u; "
                    "raise SystemExit(u.find_spec('matplotlib') is None)",
                ],
                check=True,
            )
    if "p2" in stages:
        pairs = read_long(checked(root, "pairs.tsv", done))
        if args.smoke:
            pairs = pairs.head(plan["batch"] // 2)
        job.pair_ids = pd.Index(
            pairs[["left_id", "right_id"]].to_numpy().ravel(), name=ID
        )
        left, right = (
            full.loc[pairs[k]].reset_index(drop=True) for k in ("left_id", "right_id")
        )
        check(
            job.pair_ids.is_unique
            and left[NT].eq(0).all()
            and right[NT].gt(0).all()
            and left.samples.equals(right.samples)
            and left.sample_rate_hz.equals(right.sample_rate_hz)
            and (left.s_local - right.s_local).abs().le(1).all(),
            "changed stage VI pairs",
        )
        ids = ids.union(job.pair_ids, sort=False)
    if set(stages) & set(NATURAL):
        job.full = annotations(results, job)
        limit = 8 if args.smoke else (None if args.full_validation else 128)
        job.natural = split_panel(job.full, job.seed, limit)
        ids = ids.union(job.natural.index, sort=False)
        print(
            "Natural panel",
            job.natural.role.value_counts().to_dict(),
            "hard negatives",
            int(job.natural.zero_control.eq("hard_negative").sum()),
        )
    job.selected = job.full.loc[ids]
    check(
        job.selected.samples.between(1, plan["settings"]["chunk_size_samples"]).all()
        and job.selected[FILE].isin([Path(e["path"]).name for e in job.entries]).all(),
        "unavailable validation cache",
    )
    print("Unique validation chunks", len(ids), "per arm")
    return job


def execute(job, args):
    """Run only in a new external directory and checksum the outputs."""
    from gate_profiles import CUTS, replay
    from readout_metrics import WEIGHTS

    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "")
    check(re.fullmatch("[0-9]+", gpu), "export GPU_ID as one physical GPU index")
    out = job.out
    out.mkdir(parents=True)
    try:
        record = dict(
            started=utc(),
            options=vars(args),
            command=sys.argv,
            stages=job.stages,
            config_sha256=sha(args.config),
            source=job.root,
            source_sha256=job.source_hash,
            timing_sha256=job.timing_hash,
            quality_sha256=job.quality_hash,
            input_plan=job.plan,
            seed=job.seed,
            validation_n=len(job.full),
            arms=job.arms,
            controls=job.controls,
            smoke=args.smoke,
            training=False,
            test_evaluated=False,
            label_source=LABEL,
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            bonito=subprocess.check_output(
                ["git", "-C", "src/bonito", "rev-parse", "HEAD"], text=True
            ).strip(),
            python=sys.version,
            numpy=np.__version__,
            pandas=pd.__version__,
            code={p.name: sha(p) for p in HERE.iterdir() if p.suffix in (".py", ".sh")},
            trace=job.trace_root,
            trace_sha256=sha(job.trace_root / "complete.json"),
            selected_order=fingerprint(job.selected.index),
            panel_n=len(job.panel) if job.long else 0,
            natural_n=len(job.natural) if job.natural is not None else 0,
            pair_n=len(job.pair_ids) // 2 if job.pair_ids is not None else 0,
            position_controls=CUTS,
            location_weights=WEIGHTS,
        )
        device = setup(out, job.plan, record, gpu)
        write_json(out / "plan.json", record)
        if job.long:
            save_table(job.panel.reset_index(), out / "panel.tsv")
        if job.natural is not None:
            save_table(job.natural.reset_index(), out / "natural.tsv")
        replay(job, device)
        if "p0" in job.stages:
            with (out / "p0_gate_heatmap.png").open("xb") as image:
                subprocess.run(
                    [
                        str(PROJECT / ".venv/bin/python"),
                        "-B",
                        str(HERE / "heatmap.py"),
                        str(out),
                    ],
                    check=True,
                    stdout=image,
                    env=dict(os.environ, MPLCONFIGDIR=str(out / "cache/matplotlib")),
                )
        files = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
        check(all(f"{s}_summary.tsv" in files for s in job.stages), "missing stage")
        write_json(
            out / "complete.json",
            dict(
                status="complete",
                smoke=args.smoke,
                finished=utc(),
                stages=job.stages,
                test_evaluated=False,
                sha256=files,
            ),
        )
        print("Completed", out)
    except BaseException as exc:
        write_json(
            out / "failure.json",
            dict(status="failure", reason=str(exc), finished=utc()),
        )
        raise


if __name__ == "__main__":
    args = options()
    try:
        job = prepare(args)
        if args.run:
            execute(job, args)
        else:
            print(
                "Preflight only. No signals, weights, training manifest, GPU or output."
            )
    except (ConfigError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc

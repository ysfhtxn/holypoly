"""One local entry: read-only plan, full metadata catalog, bounded QC, matched views."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from common import (
    REPO,
    ROOT,
    fingerprint,
    fresh_output,
    historical_splits,
    save_json,
    sha256,
    within,
    write_table,
)

from holypoly.core.config import load_config
from holypoly.datasets.length_groups import parse_nominal_length_nt
from holypoly.datasets.prepare import load_heads


def parser() -> argparse.ArgumentParser:
    """Use local settings, explicit new outputs and opt-in sequencing access."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=REPO / "configs/local.yaml")
    p.add_argument("--settings", type=Path, default=ROOT / "settings.json")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-records", type=int, default=0, help="Per BAM; 0 means all")
    p.add_argument(
        "--stage", choices=("all", "catalog", "signals", "export"), default="all"
    )
    p.add_argument("--run", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def preflight(args: argparse.Namespace) -> dict:
    """Read small settings/reference and stat declared inputs; never open BAM/POD5."""
    config = load_config(args.config)
    if config.paths.data_root is None or config.paths.work_root is None:
        raise ValueError("configure data_root and work_root")
    data = config.paths.data_root.resolve(strict=True)
    work = config.paths.work_root.resolve(strict=True)
    if data == work or work.is_relative_to(data):
        raise ValueError("raw and work roots must be separated")
    output = fresh_output(args.output_dir, data)
    settings = json.loads(args.settings.read_text())
    if (
        args.max_records < 0
        or settings["per_stratum"] < 2
        or settings["per_stratum"] % 2
        or settings["seed"] < 0
        or settings["model_input_samples"] < 12
        or settings["model_input_samples"] % 12
        or not 1
        <= settings["minimum_candidate_samples"]
        <= settings["model_input_samples"]
        or settings["anchor_bases"] < 12
        or not 0 <= settings["anchor_error_rate"] < 0.5
    ):
        raise ValueError("invalid sample, split, alignment or window settings")
    if settings["timing_reference_enabled"]:
        raise ValueError(
            "timing remains disabled in this trial; no unvalidated substitute"
        )
    if settings["independent_measurements"] is not None:
        raise ValueError(
            "independent measurements require a separately reviewed evidence import"
        )
    reference = within(data / settings["reference"], data)
    heads = load_heads(reference)
    if not heads or any(parse_nominal_length_nt(n) is None for n in heads):
        raise ValueError("explicit nominal construct names required")
    sources, inputs, names = [], {}, set()
    for item in settings["sources"]:
        if not item["name"] or item["name"] in names:
            raise ValueError("unique source names required")
        names.add(item["name"])
        source = {"name": item["name"]}
        for key in ("bonito_bam", "dorado_bam", "pod5_dir"):
            path = within(data / item[key], data)
            if not (path.is_dir() if key == "pod5_dir" else path.is_file()):
                raise ValueError(f"missing source {key}")
            source[key] = str(path)
            if key != "pod5_dir":
                inputs[str(path)] = fingerprint(path)
        sources.append(source)
    history = [within(work / name, work) for name in settings["split_manifests"]]
    if any(p.is_relative_to(data) for p in history):
        raise ValueError("historical manifests must be outside raw data")
    signal_upper = len(sources) * len(heads) * 2 * settings["per_stratum"]
    plan = {
        "created_utc": datetime.now(UTC).isoformat(),
        "workflow": "evidence-aware-head-excluded-dataset",
        "output_dir": str(output),
        "data_root": str(data),
        "work_root": str(work),
        "reference": str(reference),
        "reference_sha256": sha256(reference),
        "sources": sources,
        "input_fingerprints": inputs,
        "settings": settings,
        "settings_sha256": sha256(args.settings),
        "historical_manifests": [str(p) for p in history],
        "max_records": args.max_records,
        "resources": {
            "BAM_passes": len(inputs),
            "BAM_bytes_if_full": sum(v["bytes"] for v in inputs.values()),
            "signals_upper_bound": signal_upper,
            "signal_access": "selected UUIDs only; no POD5 dataset scan",
            "output_estimate": "0.5-2 GB SQLite/tables plus bounded waveform plots",
            "CPU": "single process; SQLite; no GPU or model",
            "memory_estimate": "0.3-1 GB, dominated by one source's UUID map",
            "time_estimate": "3-15 minutes for full metadata, plus selected signal QC",
        },
        "limitations": [
            "Construct nominal labels remain weak; no independent read lengths.",
            "Head boundaries from Dorado moves are provisional.",
            "150 nt terminal design and adapter identities remain unconfirmed.",
            "Every unselected read remains signal_not_audited.",
            "Historical inventory is limited to explicitly supplied manifests.",
            "Test UUIDs are registered but no test signals are inspected.",
            "Same-length/head confounding and run/condition confounding remain.",
        ],
    }
    return plan


def provenance(output: Path, args: argparse.Namespace) -> dict:
    """Save executable source bytes/versions, including imported preparation code."""
    snapshot = output / "code_snapshot"
    snapshot.mkdir()
    hashes = {}
    paths = list(ROOT.glob("*.py")) + list(ROOT.glob("*.sh"))
    paths += [ROOT / "settings.json", ROOT / "README.md"]
    paths += [
        REPO / "src/holypoly/datasets" / name
        for name in (
            "prepare.py",
            "prepare_sequence.py",
            "signal_metadata.py",
            "length_groups.py",
        )
    ]
    paths += [REPO / "src/holypoly/training/data.py"]
    for index, path in enumerate(paths):
        if path.is_file():
            target = snapshot / f"{index:02d}-{path.name}.txt"
            target.write_bytes(path.read_bytes())
            hashes[str(path.relative_to(REPO))] = {
                "snapshot": target.name,
                "sha256": sha256(path),
            }
    versions = {"python": sys.version}
    for name in ("numpy", "pysam", "pod5", "torch"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not_installed"
    value = {
        "code": hashes,
        "versions": versions,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "git_dirty": subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO, text=True
        ),
        "bonito_commit": subprocess.check_output(
            ["git", "-C", str(REPO / "src/bonito"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "command": sys.argv,
        "config_sha256": sha256(args.config),
    }
    save_json(output / "provenance.json", value)
    return value


def construct_audit(heads: dict, output: Path) -> None:
    """Describe reference differences without pretending to know adapter identities."""
    rows = []
    for name, sequence in heads.items():
        rows.append(
            {
                "reference_name": name,
                "nominal_length_nt": parse_nominal_length_nt(name),
                "head_bases": len(sequence),
                "terminal_24_bases": sequence[-24:],
                "structure_source": "user_head_poly_assumption",
                "design_verified": False,
                "adapter_identity": "unknown",
                "read_level_truth": False,
            }
        )
    write_table(output / "constructs.tsv", rows)


def main() -> None:
    """Execute stages once; existing catalog runs can continue with signals/export."""
    args = parser().parse_args()
    if args.stage in {"signals", "export"}:
        output = args.output_dir.resolve(strict=True)
        if not output.is_relative_to(ROOT / "outputs"):
            raise ValueError("stage output outside experiment")
        plan = json.loads((output / "plan.json").read_text())
        if not (output / "catalog_summary.json").is_file():
            raise ValueError("catalog incomplete; do not resume partial metadata")
    else:
        plan = preflight(args)
        output = Path(plan["output_dir"])
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not args.run or args.dry_run:
        return
    try:
        if args.stage in {"all", "catalog"}:
            from catalog import build_catalog

            output.mkdir(parents=True, exist_ok=False)
            save_json(output / "plan.json", plan)
            provenance(output, args)
            heads = load_heads(Path(plan["reference"]))
            construct_audit(heads, output)
            history, manifests = historical_splits(
                [Path(p) for p in plan["historical_manifests"]]
            )
            save_json(
                output / "historical_inventory.json",
                {
                    "inputs": manifests,
                    "UUIDs": len(history),
                    "conflicting_UUIDs": sum(v == "conflict" for v in history.values()),
                    "limited_to_declared_manifests": True,
                },
            )
            build_catalog(plan, heads, history, output)
        if args.stage in {"all", "signals"}:
            from inspect_signals import inspect_selected

            inspect_selected(plan, output)
        if args.stage in {"all", "export"}:
            from export_views import export_views

            export_views(plan, output)
    except BaseException as error:
        failure = output / ("failure-" + datetime.now(UTC).strftime("%H%M%S") + ".json")
        if output.is_dir():
            save_json(failure, {"stage": args.stage, "error": repr(error)})
        raise


if __name__ == "__main__":
    main()

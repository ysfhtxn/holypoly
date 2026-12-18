"""Adapt the locked, forward-only sample list to a label-free raw-edge audit."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from collect import check_output, now, source_dirs, write
from locked import digest, read

from holypoly.datasets.audit_platform_quality import main as audit
from holypoly.datasets.build_strict_poly_dataset import _fingerprint

CONFIG = Path("configs/platform_quality_polyA2p5per_v2.json")


def main():
    """Run the reusable command before opening any nominal-length table."""
    start = now()
    src, dest = [check_output(Path(p)) for p in sys.argv[1:3]]
    assert not (dest / "quality").exists() and (dest / "same_device/head.json").exists()
    _, _, pod, _ = source_dirs()
    prior = read(src / "holdout.json")
    assert digest(src / "evidence.tsv") == prior["evidence"]
    d = pd.read_csv(
        src / "evidence.tsv",
        sep="\t",
        usecols=["read_id", "file", "pod5_file", "start", "end"],
    )
    assert d.read_id.is_unique and len(d) == 2100 and set(d.file) == {7, 9, 11}
    for index, part in d.groupby("file"):
        source = (pod / part.pod5_file.iloc[0]).resolve(strict=True)
        assert part.pod5_file.nunique() == 1 and source.parent == pod
        assert _fingerprint(source) == prior["files"][str(index)]["pod_fingerprint"]
    manifest = dest / "audit_inputs.tsv"
    inputs = [
        dict(
            read_id=r.read_id,
            pod5_path=r.pod5_file,
            orientation="forward",
            head_excluded="true",
            chunk_start_sample=r.start,
            chunk_end_sample=r.end,
            head_boundary_sample=r.start,
            raw_signal_length=r.end,
        )
        for r in d.itertuples()
    ]
    write(manifest, inputs)
    args = [
        "--manifest",
        str(manifest),
        "--pod5-root",
        str(pod),
        "--max-reads",
        str(len(d)),
        "--calibration",
        str(CONFIG),
        "--workers",
        "4",
        "--output-dir",
        str(dest / "quality"),
    ]
    audit(args)
    scripts = Path("src/holypoly/datasets")
    paths = [
        Path(__file__),
        CONFIG,
        manifest,
        scripts / "platform_quality_v2.py",
        scripts / "audit_platform_quality.py",
        scripts / "platform_quality.py",
        scripts / "strict_poly_candidates.py",
        dest / "quality/quality.tsv",
        src / "holdout.json",
    ]
    with (dest / "quality/run.json").open("x") as f:
        json.dump(
            dict(
                start=start,
                end=now(),
                command=sys.argv,
                args=args,
                python=sys.version,
                git=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                hashes={p.name: digest(p) for p in paths},
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

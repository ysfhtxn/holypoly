"""Exercise migration without reading real signals or weights."""

import json
from pathlib import Path

import pytest

from holypoly.core.config import load_config
from holypoly.datasets.prepare_bfs import relocate
from holypoly.datasets.prepare_sequence import sha256


def test_bfs_migration(tmp_path: Path) -> None:
    """Protect sources, rebind speed data and reject corrupt or existing inputs."""
    data, work, model = (tmp_path / name for name in ("data", "work", "model"))
    source = work / "source"
    speed = work / "speed"
    out = work / "new"
    pod = data / "pod5/sample/example.pod5"
    length = source / "head_free_qc/length/manifest.tsv"
    seq = source / "head_free_qc/sequence/sequence_manifest.tsv"
    for folder in (model, pod.parent, length.parent, seq.parent, speed):
        folder.mkdir(parents=True)
    pod.touch()
    for name in ("config.toml", "weights_1.tar"):
        (model / name).touch()
    length.write_text("pod5_path\tsplit\nold/pod5/sample/example.pod5\ttrain\n")
    seq.write_text(
        "pod5_path\tsource_manifest_sha256\n"
        f"old/pod5/sample/example.pod5\t{sha256(length)}\n"
    )
    table = speed / "timing_reference.tsv"
    table.write_text("synthetic")
    (speed / "summary.json").write_text(
        json.dumps(
            {
                "source_manifest_sha256": sha256(length),
                "timing_table_sha256": sha256(table),
            }
        )
    )
    workflow = "head-free-platform-qc-v1"
    for name, kind in (
        ("head_free_qc_raw_dataset.json", workflow + "-from-raw"),
        ("head_free_qc/head_free_qc_dataset.json", workflow),
    ):
        (source / name).write_text(
            json.dumps(
                {
                    "workflow": kind,
                    "status": "complete",
                    "settings": {"model_input_samples": 12000},
                    "method_policy": {
                        "full_head_free_input": True,
                        "metadata_only_zero": True,
                    },
                    "artifacts": {
                        "length_manifest": {"sha256": sha256(length)},
                        "sequence_manifest": {"sha256": sha256(seq)},
                    },
                }
            )
        )
    args = (data, work, model, source, speed)
    relocate(*args, out)
    new = out / length.relative_to(source)
    assert "old/pod5" in length.read_text()
    assert str(pod) in new.read_text()
    assert sha256(new) in (out / seq.relative_to(source)).read_text()
    config = load_config(out / "bfs.yaml", environ={})
    assert (
        config.joint_local_speed_table(new, work)
        == out.relative_to(work) / "speed" / table.name
    )
    assert sha256(new) in (out / "speed/summary.json").read_text()
    with pytest.raises(FileExistsError):
        relocate(*args, out)
    with pytest.raises(ValueError):
        relocate(*args, data / "bad")
    seq.write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        relocate(*args, work / "another")

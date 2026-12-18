"""Locked denominator transforms, shared by both verification cohorts."""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def digest(path):
    """Digest bytes without retaining the file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    """Read a diagnostic JSON record."""
    return json.loads(Path(path).read_text())


def load_rows(path):
    """Stream tab-separated metadata."""
    with Path(path).open() as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def denominators(s, sd, s0, clamp):
    """Return original, half and reliability-adjusted samples/nt."""
    if not all(map(math.isfinite, (s, sd, s0))) or min(s, s0) <= 0 or sd < 0:
        raise ValueError("invalid timing")
    weight = 1 / (1 + (sd / 0.15) ** 2)
    return np.clip([s, math.sqrt(s * s0), s0 ** (1 - weight) * s**weight], *clamp)


def fixed_config(archive):
    """Bind frozen formulas to the archived training anchor and head."""
    prov = read(archive / "provenance.json")
    history = read(archive / "analysis_check.json")
    assert history["train_n"] == 55990 and history["s0"] == 11.9375
    assert prov["epoch"] == 15 and prov["scalars"]["b_exit"] == 0
    assert prov["head"]["length_head_type"] == "gated_rate_integral"
    assert not prov["head"]["use_exit_bias"]
    assert prov["head"]["s_local_clamp"] == [4.0, 60.0]
    return prov, history["s0"], prov["head"]["s_local_clamp"]

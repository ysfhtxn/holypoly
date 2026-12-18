"""Synthetic display/measurement checks in the isolated POD5 environment."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
spec = importlib.util.spec_from_file_location(
    "signal_review", Path(__file__).with_name("probe_signals.py")
)
assert spec is not None and spec.loader is not None
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_display_envelope_preserves_short_spike():
    signal = np.zeros(100)
    signal[49] = 123
    result = probe.profile(signal, 20, 80, bins=4)
    assert max(result["max_pa"]) == 123
    assert min(result["min_pa"]) == 0
    assert len(result["sample"]) == 4
    assert all(20 <= center < 80 for center in result["sample"])
    assert np.sum(signal) == 123


def test_raw_measurements_do_not_use_display_bins():
    signal = np.full(100, 80.0)
    result = probe.interval_stats(signal, 5000)
    assert result["samples"] == 100
    assert result["duration_ms"] == 20
    assert result["median_pa"] == 80
    assert result["median_5ms_mad_pa"] == 0
    assert probe.interval_stats(signal[:0], 5000) == {"samples": 0}

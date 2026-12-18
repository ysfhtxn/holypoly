"""Synthetic sampling tests for the opt-in paired V5-B study."""

from collections import Counter
from dataclasses import replace

import pytest

from holypoly.training.v5b_metrics import Prediction, describe, paired
from holypoly.training.v5b_sampling import ARMS, Member, quotas, schedule


def pool(nt: int, n: int, eligible: int, variable: int) -> list[Member]:
    """Make synthetic IDs with a controllable tier and speed distribution."""
    return [
        Member(
            f"synthetic-{nt}-{i}",
            nt,
            ("tier_1" if i % 10 == 0 else "tier_2") if i < eligible else "tier_3",
            "variable" if i >= n - variable else "stable",
            f"source-{i % 3}",
            nt == 0 and i >= eligible,
        )
        for i in range(n)
    ]


def run(rows, arm, epoch=1, batch=16, draws=None, stream="length", weight=0.5):
    """Use common schedule settings for reproducible comparisons."""
    return schedule(
        rows,
        stream=stream,
        arm=arm,
        draws=draws or len(rows),
        batch_size=batch,
        seed=20260923,
        epoch=epoch,
        variable_weight=weight,
    )


def test_design_counts_and_pairing():
    """Test the planned seven strata with simulated IDs, including the final batch."""
    rows = []
    for values in [
        (0, 7996, 4915, 1232),
        (20, 8000, 2954, 1144),
        (40, 7999, 2371, 1546),
        (60, 7999, 1843, 1691),
        (80, 8000, 510, 2363),
        (100, 7997, 812, 2103),
        (150, 7999, 1074, 2165),
    ]:
        rows += pool(*values)
    orders = {}
    hashes = set()
    for arm, unique in zip(ARMS, (55990, 14479, 51244), strict=True):
        order, stats = run(rows, arm)
        orders[arm] = order
        assert len(set(order)) == stats["unique"] == unique
        assert stats["batches"] == 3500 and len(order) % 16 == 6
        hashes.add(stats["nominal_sha256"])
        assert all(
            len(set(order[i : i + 16])) == len(order[i : i + 16])
            for i in range(0, len(order), 16)
        )
        if arm == "B":
            assert all(rows[i].tier != "tier_3" for i in order)
            assert stats["strata"]["80"]["multiplicity"] == {15: 160, 16: 350}
        if arm == "C":
            assert [v["speed"]["variable"] for v in stats["strata"].values()] == [
                1232,
                616,
                856,
                945,
                1386,
                1211,
                1252,
            ]
            assert {
                i
                for i in order
                if rows[i].tier == "tier_3" and rows[i].speed == "stable"
            }
    assert len(hashes) == 1
    assert [i for i in orders["A"] if not rows[i].nt] == [
        i for i in orders["C"] if not rows[i].nt
    ]


def test_replay_reuse_and_empty_pools():
    """Reproduce schedules by seed, vary by epoch and reject unsafe draws."""
    rows = pool(40, 45, 7, 14)
    first = run(rows, "B", batch=5)
    assert first == run(rows, "B", batch=5)
    assert first[0] != run(rows, "B", epoch=2, batch=5)[0]
    assert max(Counter(first[0]).values()) == 7
    with pytest.raises(ValueError, match="duplicate"):
        run([*rows, rows[0]], "A")
    with pytest.raises(ValueError, match="too few"):
        run(rows, "B", batch=8)
    with pytest.raises(ValueError, match="empty B"):
        run(rows[-3:], "B", batch=1)
    with pytest.raises(ValueError, match="invalid"):
        run(rows, "C", weight=float("nan"))


def test_head_quota_and_sampling():
    """Sequence slots reflect the paired head pool, not the length population."""
    assert quotas({0: 17, 20: 35, 60: 26}, 19) == {0: 4, 20: 9, 60: 6}
    rows = pool(0, 17, 7, 5) + pool(20, 35, 9, 14) + pool(60, 26, 4, 3)
    for arm in ARMS:
        ids, audit = run(rows, arm, batch=1, draws=19, stream="sequence")
        assert [x["draws"] for x in audit["strata"].values()] == [4, 9, 6]
        if arm == "B":
            assert all(rows[i].tier != "tier_3" for i in ids)
        if arm == "C":
            assert audit["strata"]["20"]["speed"]["variable"] == 2


def test_weak_metrics_and_paired_bootstrap():
    """Compare matched reads with equal positive weights and strict zero thresholds."""
    members = pool(0, 2, 1, 1) + pool(20, 7, 4, 1) + pool(80, 1, 1, 0)
    base = [
        Prediction(m, m.nt + 10.0, "zero_nt" if not m.nt else "poly_present")
        for m in members
    ]
    alt = [
        replace(r, regression_length_nt=100.0 if r.member.nt == 80 else r.member.nt)
        for r in base
    ]
    metrics = describe(base)
    assert metrics["groups"]["nt_0"]["over_10_count"] == 0
    assert metrics["groups"]["nt_0"]["over_5_count"] == 2
    assert metrics["equal_positive"]["within_10"] == 1
    delta = paired(base, list(reversed(alt)), seed=23, draws=113)
    assert delta["mean_abs_nt"]["difference"] == 0
    assert delta["within_10"]["ci95"] == [-0.5, -0.5]
    with pytest.raises(ValueError, match="validation IDs"):
        paired(base, alt[:-1], seed=23)

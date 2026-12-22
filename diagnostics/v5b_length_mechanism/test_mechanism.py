"""Synthetic interval, timing, cohort and full offline artifact tests."""

import sys
from types import SimpleNamespace

import mechanism
import numpy as np
import pandas as pd
import pytest
import replay
from cohort import FILE, FLAGS, LABEL, NT, read_json, sha
from interpret import decompose, score
from mechanism import main, verify
from mechanism_inputs import TAG, enrich, select_pages
from regions import signal_breaks
from timing import METHODS, alternatives

from holypoly.training.v5b_sampling import fingerprint


def fixture():
    """Three calibrated toy reads with partial frames, a gap and a failure."""
    ids = pd.Index(["zero", "long", "failed"], name="read_id")
    g = np.array([0, 0, 1, 0, 1, 1, 0.5], np.float32)
    r = np.array([1, 1, 1, 1, 1.25, 0.75, 1], np.float32)
    logits = np.array([[0.0, 3, 0], [3, 0, 0], [0, 0, 3]])
    expected = np.array([0.0, 1.125, 0.625])
    df = pd.DataFrame(
        {
            NT: [0, 150, 20],
            FILE: "mock",
            "split": "validation",
            "label_source": LABEL,
            "label_status": ["zero_nt", "poly_present", "poly_present"],
            **{k: 0 for k in FLAGS},
            "quality_tier": "tier_2",
            "speed_reliability": "stable",
            "chunk_start_sample": 100,
            "chunk_end_sample": [110, 115, 108],
            "raw_signal_length": [110, 115, 108],
            "valid_frames": [2, 3, 2],
            "matching_spans": ["[]", "[[101,106],[112,115]]", "[[100,108]]"],
            "sample_rate_hz": 1000,
            "s_local": 12.0,
            "speed_log_sd": 0.1,
            "platform_stability": 0.7,
            "head_fallback": False,
            "nearest_gap_samples": 0,
            "selected_after_head": 0,
            "unstable_runs_ms": ["", "[]", "[]"],
            "move_anomaly_spans": ["", "[[103,110]]", ""],
            **{"s_" + k: 12.0 for k in METHODS},
            TAG: expected,
            "saved_prob_zero": [0.909, 0.045, 0.045],
            TAG + "_status": ["zero_nt", "poly_present", "failure"],
        },
        index=ids,
    )
    arrays = dict(
        read_id=ids.to_numpy(dtype=str),
        gate=g,
        rate=r,
        offsets=np.array([0, 2, 5, 7]),
        length_logits=logits,
        location_logits=logits,
        estimate=expected,
    )
    pa = {
        uid: np.ones(int(row.raw_signal_length), dtype=np.float32) * 55
        for uid, row in df.iterrows()
    }
    plan = dict(
        model=TAG,
        checkpoint="toy",
        train_median=12.0,
        signal_mib=0,
        model_mib=0,
        metadata_mib=0,
        mode="smoke",
        gate_cut=0.5,
        primary_ms=5.0,
        windows_ms=[2.0, 5.0, 10.0],
        edge=0.01,
        selected=3,
        pages=2,
        order=fingerprint(ids),
        label_source=LABEL,
        settings=dict(
            rules=dict(interruption_ms=2.0, speed_log_sd_limit=0.15),
            calibration=dict(window_ms=5.0, hop_ms=1.0),
            timing_windows=dict(max_probe_windows=32, window_bases=96),
        ),
        model_config=dict(
            poly_stride=6,
            use_exit_bias=False,
            rate_beta=0.25,
            s_local_clamp=[4.0, 60.0],
        ),
    )
    return df, arrays, pa, plan


def test_regions():
    """A last frame keeps full weight and overlapping sources count once."""
    df, arrays, pa, plan = fixture()
    base, gaps, edges = decompose(df, arrays, pa, plan, 1.0)
    row = base.loc["long"]
    assert row.D_nt == 1.5 and row.G_nt == -0.5 and row.R_nt == 0.125
    assert row.last_frame_nt == 0.625
    assert row.gate_sum == 2 and row.gate_duration_ms == 9
    assert row.inside_contribution_nt == pytest.approx(5 / 12 + 0.625)
    assert row.outside_contribution_nt == pytest.approx(1 / 12)
    assert row.union_count == 1 and row.union_ms == 6
    assert row.fill_gate_nt == 1.625 and row.fill_rate_nt > 0
    assert row.cap_below_band and row.gate_cap_below_band
    assert np.isnan(base.loc["zero", "s_required"])
    assert np.isnan(base.loc["zero", "weighted_rate"])
    assert np.isnan(base.loc["zero", "inside_contribution_nt"])
    assert base.loc["failed", "band"] == "failure"
    assert not base.loc["failed", "within_threshold"]
    assert len(edges) == 18
    assert set(gaps.kind) == {"platform_gap", "gate_dip", "union", "move"}
    assert gaps[gaps.kind.eq("union")].start_sample.eq(106).all()
    assert gaps[gaps.kind.eq("union")].end_sample.eq(112).all()
    assert len(gaps[gaps.kind.eq("union")]) == 3
    assert np.isnan(base.loc["zero", "left_platform_delay_ms"])
    conditional = score(base, base.platform_open_nt)
    assert (
        conditional["valid"]
        == conditional["unavailable"]
        == conditional["failure"]
        == 1
    )
    assert conditional["paired_raw_within_10_pct"] == 0
    assert conditional["gained"] == conditional["lost"] == 0


def test_timing():
    """First and last basecall endpoints include failed QC probes, head rates do not."""
    plan = fixture()[-1]
    windows = [
        dict(
            window_index=i,
            start_base=i * 96,
            end_base=(i + 1) * 96,
            start_sample=10 + 1000 * i,
            end_sample=1010 + 1000 * i,
            selected=str(int(i in (0, 2))),
            samples_per_base=v,
            status="ok" if i < 3 else "low_quality",
        )
        for i, v in enumerate([10, 8, 14, 50])
    ]
    row = SimpleNamespace(
        s_local=12,
        raw_signal_length=4050,
        speed_log_sd=np.log([10, 14]).std(),
        chunk_start_sample=3010,
    )
    out = alternatives(windows, row, plan)
    assert out["s_nearest2"] == 11 and out["s_head_median"] == 10
    assert out["s_whole_read"] == pytest.approx(4000 / 384)
    row.chunk_start_sample = 1000
    assert alternatives(windows, row, plan)["head_fallback"]
    with pytest.raises(ValueError, match="incomplete"):
        alternatives(windows[1:], row, plan)


def test_audit_join(tmp_path):
    """Stream only selected rows from mixed tables, verify hashes and denominators."""
    df, _, _, plan = fixture()
    df = df.loc[
        ["long"],
        [
            NT,
            "chunk_start_sample",
            "chunk_end_sample",
            "s_local",
            "raw_signal_length",
            "speed_log_sd",
        ],
    ].copy()
    df["chunk_start_sample"] = 3000
    df["raw_signal_length"] = df["chunk_end_sample"] = 4200
    df["speed_log_sd"] = np.log([10, 14]).std()
    quality, windows = tmp_path / "q.tsv", tmp_path / "w.tsv"
    quality.write_text(
        "read_id\tstart_sample\tend_sample\tstatus\ts_local\tsample_rate_hz\t"
        "move_anomaly_spans\tcrossings\tunstable_runs_ms\tleft_transition\t"
        "right_transition\tendpoint\n"
        "ignored\nlong\t3000\t4200\tok\t12\t5000\t[]\t[]\t[]\t1\t0\tedge\n"
    )
    windows.write_text(
        "read_id\twindow_index\tstart_base\tend_base\tstart_sample\tend_sample\t"
        "samples_per_base\tselected\tstatus\n"
        "long\t0\t0\t96\t0\t960\t10\t1\tok\n"
        "ignored\nlong\t1\t96\t192\t960\t1728\t8\t0\tok\n"
        "long\t2\t192\t288\t1728\t3072\t14\t1\tok\n"
    )
    plan.update(
        quality=str(quality),
        windows=str(windows),
        hashes={"quality": sha(quality)},
        windows_sha256=sha(windows),
    )
    row = enrich(df, plan).loc["long"]
    assert row.selected_after_head == 1 and row.nearest_gap_samples == 1272
    assert row.s_nearest2 == 9 and row.sample_rate_hz == 5000
    windows.write_text("changed")
    with pytest.raises(ValueError, match="audit changed"):
        enrich(df, plan)


def test_checkpoint_identity():
    """Reject a completed epoch or the wrong branch even at the same step."""
    plan = dict(
        global_step=19548,
        origin_sha256="toyC5",
        training_seed=1,
        manifest_schema="toy",
        schedule=dict(streams={}),
        hashes={},
        batch=16,
        lambda_basecall=0.1,
        loss={},
    )
    diag = dict(
        status_pooling="sum",
        target_epoch=6,
        partial_epoch=6,
        diagnostic_only=True,
        epoch_complete=False,
        completed_steps_in_epoch=2048,
        streams={},
    )
    cfg = dict(
        diagnostic_control=diag,
        stability=plan["schedule"],
        v5b=dict(inputs={}),
        head_learning_rate=3e-4,
        encoder_learning_rate=1e-5,
        length_batch_size=16,
        lambda_basecall=0.1,
    )
    saved = dict(
        joint_config=cfg,
        global_step=19548,
        branch_origin=dict(sha256="toyC5"),
        epoch=5,
        random_seed=1,
        data_order_seed=1,
        manifest_schema_version="toy",
        loss_config={},
    )
    replay.check_state(saved, plan)
    for variant in (
        dict(saved, epoch=6),
        dict(saved, branch_origin=dict(sha256="other")),
    ):
        with pytest.raises(ValueError, match="wrong checkpoint"):
            replay.check_state(variant, plan)


def test_speed_and_status():
    """Changing timing only rescales the integral, never the archived zero policy."""
    df, arrays, pa, plan = fixture()
    df["s_nearest2"] = 6.0
    base, _, _ = decompose(df, arrays, pa, plan, 1.0)
    assert base.loc["long", "delta_nearest2_nt"] == 1.125
    assert base.loc["long", "s_ratio_nearest2"] == 2
    assert np.isnan(base.loc["failed", "length_p07_nt"])
    df.loc["zero", "saved_prob_zero"] = 0.69
    with pytest.raises(ValueError, match="cutoff"):
        decompose(df, arrays, pa, plan, 1.0)


def test_breaks():
    """An internal current excursion is bracketed by stable windows."""
    signal = np.r_[np.zeros(25), np.ones(2) * 30, np.zeros(23)]
    cfg = dict(window_ms=4.0, hop_ms=1.0)
    found = signal_breaks(signal, [(0, 50)], 1000.0, cfg)
    assert len(found) == 1 and found[0][0] < 26 < found[0][1]
    assert not signal_breaks(signal[:25], [(0, 25)], 1000.0, cfg)


def test_sampling():
    """Use per-length quotas, unique controls and deterministic same-file pairing."""
    df = fixture()[0].loc[["long"]]
    df = pd.concat([df] * 60)
    df.index = pd.Index([f"fake{i}" for i in range(60)], name="read_id")
    df[TAG] = [150, 110, 190] * 20
    pages = select_pages(df, 123, 10)
    assert pages.band.value_counts().eq(10).all()
    assert pages.paired_id.ne("").sum() == 20
    pd.testing.assert_frame_equal(pages, select_pages(df, 123, 10))


def test_reject_changed_frames():
    """Require an actual replay of the selected raw estimate."""
    df, arrays, pa, plan = fixture()
    arrays["gate"][0] = 1
    with pytest.raises(ValueError, match="replay"):
        decompose(df, arrays, pa, plan, 1.0)


def test_end_to_end(tmp_path, monkeypatch):
    """Run the CLI, actual plotting subprocess and verification on synthetic inputs."""
    df, arrays, pa, plan = fixture()
    pages = select_pages(df, 123, 10)
    out = tmp_path / "only_synthetic"
    plan["output"] = str(out)
    monkeypatch.setattr(mechanism, "prepare", lambda args: (df, pages, plan))
    monkeypatch.setattr(mechanism, "enrich", lambda frame, plan: frame)
    monkeypatch.setattr(
        replay, "replay", lambda *args: (arrays, pa, dict(alpha=1.0, b_exit=0.0))
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    for key in (
        "TMPDIR",
        "XDG_CACHE_HOME",
        "CUDA_CACHE_PATH",
        "TORCH_HOME",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "NUMBA_CACHE_DIR",
    ):
        monkeypatch.setenv(key, str(tmp_path))
    cmd = ["mechanism", "--name", "toy", "--source", "toy", "--smoke"]
    monkeypatch.setattr(sys, "argv", cmd + ["--dry-run"])
    main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", cmd + ["--run"])
    main()
    assert read_json(out / "complete.json")["status"] == "complete"
    assert (out / "07_read_atlas/read_atlas.pdf").read_bytes().startswith(b"%PDF")
    assert (out / "08_summary/REPORT.md").is_file()
    with pytest.raises(FileExistsError):
        main()
    (out / "02_duration/by_length_band.tsv").write_text("broken")
    with pytest.raises(ValueError, match="corrupt"):
        verify(out)

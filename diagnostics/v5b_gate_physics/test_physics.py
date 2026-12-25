"""Synthetic CPU regression tests for the isolated P0–P5 workflow."""

from types import SimpleNamespace

import learning
import numpy as np
import pandas as pd
import physics
import pytest
import replay
import torch
from cohort import FILE, NT, sha
from layers import batch as tcn_batch
from paired import MODELS, paired_batch
from physics import QUICK, TRAIN
from platforms import BACKGROUND, background, physical, select, stability, windows
from run import write_json
from swaps import batch as block_batch
from test_limits import HEAD, toy_records
from test_tcn_probe import PLAN as BASE

from holypoly.datasets.prepare_sequence import BOUNDARY_SOURCE, LABEL_SOURCE, VERSION
from holypoly.models.model import HolypolyModel
from holypoly.training.v5b_sampling import fingerprint
from tests.isolated.helpers import tiny_v5_basecaller

PLAN = dict(
    BASE,
    model_config=HEAD,
    gate_cut=0.5,
    standardisation=dict(mean=10, stdev=2),
    settings=dict(
        chunk_size_samples=2400,
        calibration=dict(sample_rate_hz=5000, window_ms=5, hop_ms=1),
    ),
)


def synthetic(tmp_path):
    """Build two positive candidates, a provisional platform and one exact head."""
    rows = pd.DataFrame(
        {
            NT: [150, 150],
            FILE: "fake.pod5",
            "chunk_start_sample": [1000, 900],
            "chunk_end_sample": [1989, 2100],
            "valid_frames": [165, 200],
            "s_local": [11.0, 12.0],
            "matching_spans": ["[[1010,1989]]", "[]"],
            "platform_samples": [979, 0],
        },
        index=pd.Index(["one", "two"], name="read_id"),
    )
    data = dict(
        read_id="one",
        pod5_path="fake.pod5",
        raw_signal_length=1989,
        chunk_start_sample=120,
        chunk_end_sample=820,
        sequence_target="ACGT" * 24,
        manifest_version=VERSION,
        split="validation",
        orientation="forward",
        label_source=LABEL_SOURCE,
        boundary_source=BOUNDARY_SOURCE,
        source_manifest_sha256="toy",
    )
    seq = tmp_path / "sequences.tsv"
    pd.DataFrame([data]).to_csv(seq, sep="\t", index=False)
    plan = dict(PLAN, hashes=dict(sequence_manifest=sha(seq), length_manifest="toy"))
    return rows, seq, plan


def test_selection(tmp_path):
    """Reject missing evidence, training heads and overlapping controls."""
    rows, seq, plan = synthetic(tmp_path)
    selected = select(rows, plan, seq)
    assert selected.p2_reason.tolist() == ["", "no_matched_platform"]
    assert selected.p3_reason.tolist() == ["", "no_matched_platform"]
    assert selected.cut_frame.iloc[0] % 2 == 0
    assert background(rows, seq, plan["hashes"], 6)[1][1] == "no_validation_head"
    orig = pd.read_csv(seq, sep="\t")
    for edits in (
        {"split": "train"},
        {"chunk_end_sample": 1001},
        {"source_manifest_sha256": "changed"},
    ):
        orig.assign(**edits).to_csv(seq, sep="\t", index=False)
        with pytest.raises(ValueError, match="invalid or overlapping"):
            background(rows, seq, dict(plan["hashes"], sequence_manifest=sha(seq)), 6)
    with pytest.raises(ValueError, match="manifest changed"):
        select(rows, plan, seq)


@torch.no_grad()
def test_frozen(tmp_path, monkeypatch):
    """Run all quick stages, reproduce the old swaps, check matched deltas and IDs."""
    panel, seq, plan = synthetic(tmp_path)
    rows = select(panel, plan, seq)
    cache = tmp_path / "cache"
    cache.mkdir()
    rng = np.random.default_rng(1)
    signals = [rng.normal(size=n).astype("float32") for n in rows.chunk_end_sample]
    path = cache / "selected.npz"
    np.savez(
        path,
        read_ids=np.array(panel.index, dtype=str),
        signal=np.concatenate(signals),
        offsets=np.r_[0, rows.chunk_end_sample.cumsum()],
    )
    entries = [dict(path="fake.pod5", name=path.name, sha256=sha(path), count=2)]
    x, bg = replay.inputs(tmp_path, entries, rows, 2400, 6)
    assert np.array_equal(x[0, :989], signals[0][1000:]) and not x[0, 989:].any()
    start = rows.head_start_sample.iloc[0]
    assert (
        np.array_equal(bg[0], signals[0][start : start + BACKGROUND * 6])
        and not bg[1].any()
    )
    torch.manual_seed(9)
    models = [
        HolypolyModel(tiny_v5_basecaller(), **HEAD).requires_grad_(False).eval()
        for _ in MODELS
    ]
    saved = [{k: v.clone() for k, v in m.state_dict().items()} for m in models]
    refs = {}
    for tag, model in zip(MODELS, models, strict=True):
        pad = torch.arange(2400)[None, :] >= torch.tensor([989, 1200])[:, None]
        native = model.forward_poly(
            torch.from_numpy(x[:, None, :]), pad, s_local=torch.tensor([11.0, 12.0])
        )
        y = native.length
        refs[tag] = panel.assign(
            predicted_nt=y.length_nt.numpy(),
            gate_sum=(y.frame_poly_prob * y.valid_mask).sum(1).numpy(),
            alpha=float(y.alpha),
            shared_status=replay.status(native),
        )
    frames, cross, _ = paired_batch(models, panel, x, refs, HEAD, "cpu")
    prior = tcn_batch(models, panel, x, refs, cross, plan, "cpu")[0]
    old = {(m, k): g for (m, k), g in prior.groupby(["model", "swap"])}
    block = block_batch(models, panel, x, old, plan, ("p0",), "cpu")
    controls = {
        (m, k): g.set_index("read_id")
        for (m, k), g in block.groupby(["model", "variant"])
    }
    monkeypatch.setattr(
        replay, "restore", lambda src, k, *args: models[MODELS.index(k)]
    )
    replay.replay(
        tmp_path,
        {},
        entries,
        rows,
        frames,
        refs,
        plan,
        controls,
        QUICK,
        tmp_path,
        "cpu",
    )
    for model, before in zip(models, saved, strict=True):
        assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    p1 = pd.read_csv(tmp_path / "p1_reads.tsv", sep="\t")
    assert np.allclose(
        p1.projection_nt + p1.conv1_nt + p1.conv2_nt, p1.nt_111 - p1.nt_000
    )
    assert np.allclose(p1.three_way_gate, p1.conv_pair_gate_1 - p1.conv_pair_gate_0)
    p2 = pd.read_csv(tmp_path / "p2_reads.tsv", sep="\t").query("supported")
    assert len(p2) == 6 and np.allclose(p2.block_nt + p2.retained_delta_nt, p2.delta_nt)
    p3 = pd.read_csv(tmp_path / "p3_reads.tsv", sep="\t").query("supported")
    diff = pd.read_csv(
        tmp_path / "p3_background_minus_repeat_reads.tsv", sep="\t"
    ).query("supported")
    assert np.allclose(
        diff.block_gate,
        p3.query("kind=='background'").block_gate.to_numpy()
        - p3.query("kind=='repeat'").block_gate.to_numpy(),
    )
    assert len(p3) == 6 and set(p3.kind) == {"repeat", "background", "head_only"}
    p5 = pd.read_csv(tmp_path / "p5_frozen_reads.tsv", sep="\t")
    assert len(p5) == 16 and p5.supported.sum() == 12
    assert np.allclose(
        p5.query("supported and mask=='platform' and rate=='unit'").prediction_nt,
        979 / 11,
    )


def test_partial_and_windows():
    """Partial raw frames count only their actual overlap for the physical control."""
    items = list(
        physical(np.ones(2), np.ones(2), np.array([6, 2]), np.arange(8) >= 4, 6, 0.5)
    )
    assert np.allclose([o["prediction_nt"] for o in items], [1, 1, 4 / 12, 4 / 12])
    signal = np.arange(160, dtype=float)
    inside = (signal < 60) | (signal >= 80)
    ix, mad, drift = windows(signal, inside, PLAN)
    assert inside[ix].all() and not ((ix[:, 0] < 60) & (ix[:, -1] >= 80)).any()
    obs = stability(None, np.ones(160), (ix, mad, drift))
    assert obs["reason"] == "constant_gate" and np.isnan(obs["rho_mad"])
    obs = stability(None, signal, (ix, ix[:, 0], -ix[:, 0]))
    assert np.isclose(obs["rho_mad"], 1) and np.isclose(obs["rho_drift"], -1)


def test_training_and_pairs(tmp_path, monkeypatch):
    """Exercise dense scheduling and real evaluation with stub optimizer steps."""
    from holypoly.models import model as base

    def load(*args, **kwargs):
        """Supply the tiny encoder with one trainable layer."""
        net = tiny_v5_basecaller()
        net.encoder.transformer_encoder = torch.nn.Sequential(torch.nn.Linear(8, 8))
        return net

    calls = []

    def update(model, optim, reader, part, start, *args):
        """Verify the gradient and parameter-group contract without real training."""
        head = model.length_head
        fixed = not head.log_alpha.requires_grad
        params = set(optim.param_groups[0]["params"])
        assert (
            (head.log_alpha in params)
            == (head.rate_proj.weight in params)
            == (not fixed)
        )
        assert (head.integral_config.rate_beta == 0) == fixed
        calls.append((optim, start, part))
        return SimpleNamespace(
            global_step=start + len(part["sequence_train"]), losses={}
        ), {}

    monkeypatch.setattr(base, "load_bonito_v5_model", load)
    monkeypatch.setattr(learning, "update", update)
    valid = toy_records(tmp_path)
    panel = pd.DataFrame(
        {NT: [200, 300], "valid_frames": [165, 200], "s_local": [12.0, 12.0]},
        index=pd.Index(["toy_0", "toy_1"], name="read_id"),
    )
    study = SimpleNamespace(
        seed=7, batch=2, source=SimpleNamespace(model=None), initialize=lambda m: "toy"
    )
    cfg = dict(head_learning_rate=0.001, encoder_learning_rate=1e-5, weight_decay=0.0)
    train = dict(length_train=list(range(1024)), sequence_train=list(range(512)))

    def reader(path, uid):
        """Return correctly sized all-zero synthetic inputs."""
        return torch.zeros(989 if uid == "toy_0" else 1200)

    assert learning.STEPS[4:] == tuple(range(256, 513, 32))
    for fixed, name in ((False, "p0"), (True, "p5_train")):
        calls.clear()
        results = learning.arm(
            tmp_path / name / "original",
            "original",
            fixed,
            study,
            "toy",
            cfg,
            train,
            reader,
            valid,
            panel,
            PLAN,
            "cpu",
            learning.STEPS,
        )
        assert results.step.unique().tolist() == list(learning.STEPS)
        assert all(o is calls[0][0] for o, _, _ in calls)
        assert [v for _, _, rows in calls for v in rows["sequence_train"]] == train[
            "sequence_train"
        ]
        if fixed:
            assert (
                results.alpha.eq(1).all()
                and results.rate_correction_nt.abs().max() < 1e-6
            )
    pairs = learning.compare(
        tmp_path, "original", learning.STEPS, tmp_path, dict(sha256={}), panel, TRAIN
    )
    assert len(pairs) == len(learning.STEPS)
    assert np.allclose(pd.concat(pairs).delta_gate, 0)
    assert not np.allclose(pd.concat(pairs).delta_nt, 0)


def test_portable_cache(tmp_path, monkeypatch):
    """Rebind moved POD5 paths and reject changes to cached samples or membership."""
    raw = tmp_path / "raw"
    raw.mkdir()
    path = raw / "fixture"
    path.touch()
    meta = dict(pod5_path=path, raw_signal_length=8)
    training = SimpleNamespace(read_id="t", split="train", **meta)
    valid = SimpleNamespace(
        read_id="v",
        split="validation",
        true_length_nt=100,
        nominal_length_nt=100,
        pod5_file_id=path.name,
        label_source="toy",
        label_status="poly_present",
        chunk_start_sample=0,
        chunk_end_sample=8,
        s_local=12,
        manifest_version="mock",
        input_length_samples=2400,
        **meta,
    )
    panel = pd.DataFrame([vars(valid)]).set_index("read_id")
    study = SimpleNamespace(records=[training, valid])
    audit = dict.fromkeys(
        ("length", "sequence"), dict(order="t", full_order="t", n=1, unique=1, pool=1)
    )
    done = dict(sha256={})
    for name in MODELS:
        key = name + "/sampling.json"
        (tmp_path / name).mkdir()
        write_json(tmp_path / key, audit)
        done["sha256"][key] = sha(tmp_path / key)
    streams = dict(length_train=[training], sequence_train=[training])
    monkeypatch.setattr(learning, "schedule_for", lambda *args: [(streams, audit)])
    cache = tmp_path / "cache"
    cache.mkdir()
    source = cache / "samples.npz"
    np.savez(
        source,
        read_ids=["v", "t"],
        offsets=[0, 8, 16],
        signal=np.arange(16, dtype=np.float32),
    )
    entry = dict(
        path=str(tmp_path / "previous" / path.name),
        name=source.name,
        sha256=sha(source),
        count=2,
    )
    plan = dict(PLAN, order=fingerprint(panel.index), manifest_schema="mock")
    args = (study, tmp_path, done, [entry], panel, plan, raw)
    _, _, reader = learning.schedule_and_cache(*args)
    assert torch.equal(reader(path, "v"), torch.arange(8))
    assert torch.equal(reader(path, "t"), torch.arange(8, 16))
    entry["sha256"] = "invalid"
    with pytest.raises(ValueError, match="cache digest"):
        learning.schedule_and_cache(*args)
    training.read_id = "v"
    with pytest.raises(ValueError, match="overlap"):
        learning.schedule_and_cache(*args)


def test_destinations_and_receipts(tmp_path, monkeypatch):
    """Reject pre-existing, redirected and multi-GPU runs. Record execution errors."""
    work = tmp_path / "work"
    data = tmp_path / "data"
    data.mkdir()
    paths = SimpleNamespace(results_dir="results", pod5_root=None)
    monkeypatch.setattr(physics, "local_roots", lambda _: (paths, work, data))
    root = work / "results" / "v5b_gate_physics"
    (root / "exists").mkdir(parents=True)
    (root / "redirect").symlink_to(data)
    args = SimpleNamespace(config=tmp_path / "dummy", name="exists", smoke_steps=None)
    with pytest.raises(ValueError, match="fresh"):
        physics.prepare(args, QUICK)
    args.name = "redirect"
    with pytest.raises(ValueError, match="unsafe"):
        physics.prepare(args, TRAIN)
    args.name = "new"
    out = root / args.name
    panel, _, plan = synthetic(tmp_path)
    inputs = (out, tmp_path, tmp_path, {}, panel, plan, None, None, data)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError, match="one physical GPU"):
        physics.execute(args, QUICK, inputs)
    assert not out.exists()
    with pytest.raises(FileNotFoundError):
        physics.execute(args, ("p4",), inputs)
    assert (out / "failure.json").is_file() and not (out / "complete.json").exists()

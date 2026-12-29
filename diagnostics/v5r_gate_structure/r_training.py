"""V5-R. Train each Gate variant once per cap on shared V5-D input streams."""

from dataclasses import asdict

import toml
from cohort import check, sha
from controls import initialize
from m_batches import PolyBatches, evaluate
from m_training import configure, inputs, update
from measures import save_table
from mechanism import utc
from n_metrics import check_sampling
from portable import replay_inputs
from r_metrics import phase, publish
from run import write_json
from tracking import STEPS
from trajectory import segment

from holypoly.models.paired_gate import gate_batch, install_gate
from holypoly.training.data import ManifestSplit
from holypoly.training.engine import CheckpointContext, save_checkpoint
from holypoly.training.losses import PolyLossWeights
from holypoly.training.sequence_data import SequenceDataset


class GateBatches(PolyBatches):
    """Bind the Gate and optional T1 contexts to the same synchronous Poly batch."""

    def __iter__(self):
        """Yield only after both readouts are ready for the next Poly forward."""
        for batch in super().__iter__():
            with gate_batch(self.model):
                yield batch


def checkpoint(job, tag, model, optimizer, weights, audit, median):
    """Save the actual projection, optimizer, schedule, speed rule and lineage."""
    spec = job.arms[tag]
    info = job.record
    cfg = dict(job.parent["joint_config"])
    cfg.pop("v5b")
    cfg.pop("status_train_counts", None)
    cfg.update(
        rate_beta=spec["rate_beta"],
        unfreeze_last_layers=model.unfreeze_last_layers,
        zero_nt_length_weight=weights.zero_nt_length_weight,
        s_local_source="v5d_reliability",
        v5r=dict(
            tag=tag,
            **spec,
            train_median=median,
            sd_limit=job.limit,
            sampling=audit,
            steps=job.steps,
            diagnostic_only=True,
            source_sha256=job.source_hash,
            windows_sha256=job.plan["windows_sha256"]
            if spec["mode"] == "local_nearest"
            else None,
        ),
    )
    origin = dict(initial_parameters_sha256=job.initial, global_step=0)
    context = CheckpointContext(
        random_seed=info["seed"],
        data_order_seed=info["seed"],
        bonito_commit=info["bonito"],
        git_commit=info["git"],
        model_config=toml.load(job.files["model_config"]),
        manifest_schema_version=job.plan["manifest_schema"],
        loss_weights=weights,
        joint_config=cfg,
        branch_origin=origin,
    )
    save_checkpoint(
        job.out / tag / "final.pt",
        model=model,
        optimizer=optimizer,
        epoch=0,
        global_step=job.steps,
        context=context,
        data_root=job.data,
        work_root=job.work,
    )


def run_arm(job, tag, study, reader, stream, timing, device):
    """Start from verified shared weights and keep the original three losses."""
    spec = job.arms[tag]
    cfg = job.parent["joint_config"]
    folder = job.out / tag
    folder.mkdir()
    head = dict(job.plan["model_config"], rate_beta=0.0)
    model, optimizer = initialize(study, job.initial, head, cfg, device)
    install_gate(model, spec["gate_mode"])
    if spec["mode"] != "constant":
        optimizer = configure(model, spec, job.limit, cfg)
    # M checks AdamW on Gate for D4/D10 and on Rate for every other tag.
    monitor = spec["base"] if spec["mode"] == "constant" else tag
    weights = PolyLossWeights(
        **dict(job.plan["loss"], zero_nt_length_weight=spec["zero_nt_length_weight"])
    )
    nearest = timing.s_nearest2.to_dict() if timing is not None else None

    def loader(records):
        """Keep validation and training on the same frozen timing definition."""
        return GateBatches(model, records, reader, job.plan, spec, nearest, device)

    start = 0
    for step in [s for s in STEPS if 0 < s < job.steps] + [job.steps]:
        part = segment(stream["rows"], start, step, study.batch)
        batches = loader(part["length_train"])
        heads = SequenceDataset(
            part["sequence_train"], reader, split=ManifestSplit.TRAIN
        )
        stats, seq = update(
            model, optimizer, batches, heads, start, cfg, weights, device, monitor
        )
        gate_step = optimizer.state[model.length_head.gate_proj.weight]["step"]
        check(stats.global_step == int(gate_step) == step, "Gate step drift")
        write_json(
            folder / f"step_{step:04d}.json",
            dict(
                start=start,
                end=step,
                finished=utc(),
                losses=stats.losses,
                sequence=seq,
                **model.length_head_scalars(),
            ),
        )
        start = step
    checkpoint(job, tag, model, optimizer, weights, stream["audit"], stream["median"])
    rows, gate = evaluate(
        job, tag, loader(stream["valid"]), stream["corrected"], timing
    )
    write_json(
        folder / "training.json",
        dict(
            finished=utc(),
            spec=spec,
            loss=asdict(weights),
            steps=job.steps,
            sha256=sha(folder / "final.pt"),
            counts=model.parameter_counts(),
        ),
    )
    return rows, gate


def train(job, device):
    """Share cached signals and training draws, with a fresh optimizer for each arm."""
    study = replay_inputs(job.parent, job.files, job.data, job.raw, job.out / "cache")
    study.verify_weights()
    reader, prepared, timing = inputs(job, study)
    scores, gates = {}, {}
    for tag, spec in job.arms.items():
        stream = prepared[spec["stream"]]
        check_sampling(stream["audit"], spec["cap_nt"], job.steps, study.batch)
        print(utc(), "start", tag, spec)
        rows, gate = run_arm(job, tag, study, reader, stream, timing, device)
        scores[tag] = phase(rows, gate, job.plan, spec)
        if "p5" in job.stages:
            gates[tag] = gate
        folder = job.out / tag
        save_table(scores[tag].reset_index(), folder / "reads.tsv")
        write_json(
            folder / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                sha256={p.name: sha(p) for p in folder.iterdir() if p.is_file()},
            ),
        )
        print(utc(), "finished", tag, "alpha", rows.alpha.iloc[0])
    publish(job, scores, gates)

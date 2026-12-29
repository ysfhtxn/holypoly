"""Share one frozen forward per batch across independent bounded Rate projections."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from cohort import CLASSES, NT, check, sha
from d_metrics import combine
from e_replay import restore, verify
from m_batches import PolyBatches
from m_training import inputs
from measures import check_prediction, save_table
from mechanism import utc
from n_metrics import check_sampling
from portable import replay_inputs
from run import write_json

from holypoly.models.t1_rate import T1Rate
from holypoly.training.data import ManifestSplit
from holypoly.training.engine import _batch_to_device
from holypoly.training.joint_engine import reference_crf_loss, sequence_scores
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights
from holypoly.training.sequence_data import SequenceDataset


def projections(job, base, model, device):
    """Construct separate AdamW states without touching frozen checkpoint weights."""
    cfg = job.parent["joint_config"]
    check(
        not model.training
        and not any(p.requires_grad for p in model.parameters())
        and model.length_head.integral_config.rate_beta == 0,
        "require a frozen constant-Rate baseline",
    )
    width = model.length_head.projection[0].normalized_shape[0]
    arms = {}
    for tag, spec in job.arms.items():
        if spec["base"] != base:
            continue
        rate = T1Rate(width, spec["mode"], job.limit).to(device)
        optimizer = torch.optim.AdamW(
            rate.parameters(),
            lr=cfg["head_learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        arms[tag] = SimpleNamespace(spec=spec, rate=rate, optimizer=optimizer, logs=[])
    check(arms, "missing projections")
    return arms


@torch.no_grad()
def frozen(model, batch, nearest):
    """Hold [B,T/2,C] T1 tokens and [B,T] Gates only for the current batch."""
    block = next(model.basecaller.encoder.transformer_encoder.children())
    captured = []

    def stash(module, inputs, result):
        """Store the first block output, never a sequence-head activation."""
        captured.append(result.detach())

    with block.register_forward_hook(stash):
        output = model.forward_poly(
            batch.signal, batch.raw_padding_mask, s_local=batch.s_local
        )
    check(len(captured) == 1, "expected one T1 activation")
    cfg = model.length_head.integral_config
    speed = batch.s_local.float().clamp(*cfg.s_local_clamp)
    ratio = None
    if nearest is not None:
        near = speed.new_tensor([nearest[uid] for uid in batch.read_ids])
        ratio = torch.log(speed / near)
    return SimpleNamespace(
        output=output,
        tokens=captured[0],
        ratio=ratio,
        unit=cfg.poly_stride / speed,
        speed=speed,
    )


def project(arm, shared):
    """Apply the V5-M projection and the v5 frame integral to fixed Gate values."""
    out = shared.output
    y = out.length
    branch = arm.rate
    branch.tokens = shared.tokens
    branch.padding = out.feature_padding_mask
    branch.log_ratio = shared.ratio if branch.speed_weight is not None else None
    logit = branch(out.encoder_features).squeeze(-1)
    rate = y.alpha * (1.0 + arm.spec["rate_beta"] * logit.tanh())
    estimate = shared.unit * (
        y.frame_poly_prob.float() * rate.float() * y.valid_mask.float()
    ).sum(1)
    return estimate, rate


def fit_step(arm, shared, batch, criterion, clip, crf, scale):
    """Keep original Huber and CE. The frozen CRF has no trainable path to Rate."""
    arm.optimizer.zero_grad(set_to_none=True)
    estimate, rate = project(arm, shared)
    out = shared.output
    length = replace(
        out.length, length_nt=estimate, raw_integral_len=estimate, frame_rate=rate
    )
    values = criterion(
        replace(out, length=length),
        batch.location_targets,
        batch.true_length_nt,
        batch.status_targets,
    )
    total = values["total_loss"] + scale * crf
    check(torch.isfinite(total), "nonfinite joint loss")
    total.backward()
    torch.nn.utils.clip_grad_norm_(arm.rate.parameters(), clip, error_if_nonfinite=True)
    arm.optimizer.step()
    arm.logs.append(
        torch.stack([values["length_loss"], values["status_loss"], crf, total]).detach()
    )


def loader(job, model, records, reader, device):
    """Use M's identical unshuffled batch layout without installing Rate hooks."""
    return PolyBatches(
        model, records, reader, job.plan, {"mode": "constant"}, None, device
    ).loader


def fit(job, base, model, stream, arms, reader, near, device):
    """Share frozen encoder and separate sequence CRF calls, once per paired step."""
    cfg = job.parent["joint_config"]
    rows = stream["rows"]
    lengths = loader(job, model, rows["length_train"], reader, device)
    heads = SequenceDataset(rows["sequence_train"], reader, split=ManifestSplit.TRAIN)
    criterion = PolyAuxiliaryLoss(PolyLossWeights(**job.endpoints[base]["loss"]))
    check(len(lengths) == len(heads) == job.steps, "unpaired training streams")
    for step, (batch, head) in enumerate(zip(lengths, heads, strict=True), 1):
        batch = _batch_to_device(batch, device)
        shared = frozen(model, batch, near)
        with torch.no_grad():
            crf = reference_crf_loss(
                model, sequence_scores(model, head, device), head, device
            )
        for arm in arms.values():
            fit_step(
                arm,
                shared,
                batch,
                criterion,
                cfg["gradient_clip_norm"],
                crf,
                cfg["lambda_basecall"],
            )
        if step % 64 == 0 or step == job.steps:
            print(utc(), base, "rate training", step, "/", job.steps)
        del shared
    save_rates(job, base, stream, arms)


def save_rates(job, base, stream, arms):
    """Record independent optimizers and bind compact weights to the D endpoint."""
    cfg = job.parent["joint_config"]
    for tag, arm in arms.items():
        check(
            len(arm.logs) == job.steps
            and all(
                int(arm.optimizer.state[param]["step"]) == job.steps
                for param in arm.rate.parameters()
            ),
            "incomplete Rate optimizer history",
        )
        logs = pd.DataFrame(
            torch.stack(arm.logs).cpu().numpy(),
            columns=["length_loss", "status_loss", "basecalling_loss", "total_loss"],
        )
        folder = job.out / tag
        folder.mkdir()
        save_table(logs.assign(step=np.arange(1, job.steps + 1)), folder / "losses.tsv")
        # The immutable D endpoint is shared. Store just the learned projection.
        torch.save(
            dict(
                model_state_dict=arm.rate.state_dict(),
                optimizer_state_dict=arm.optimizer.state_dict(),
                spec=arm.spec,
                base=base,
                endpoint=job.endpoints[base],
                rate_width=arm.rate.weight.numel(),
                scale=job.limit,
                head=job.head,
                epoch=0,
                global_step=job.steps,
                random_seed=job.plan["training_seed"],
                sampling=stream["audit"],
                manifest_schema_version=job.plan["manifest_schema"],
                loss_config=job.endpoints[base]["loss"],
                lambda_basecall=cfg["lambda_basecall"],
                git_commit=job.record["git"],
                bonito_commit=job.record["bonito"],
                version="v5n-rate-only-v1",
                source_sha256=job.source_hash,
                torch_version=str(torch.__version__),
                cuda_version=torch.version.cuda,
            ),
            folder / "rate.pt",
        )


@torch.no_grad()
def evaluate(job, base, model, stream, arms, reader, near, device):
    """Score every projection on the same Gates and check the 2048-step baseline."""
    ref = job.refs[base].loc[job.full.index].copy()
    calls = job.calls[int(ref.cap_nt.iloc[0])]
    loader_valid = loader(job, model, stream["valid"], reader, device)
    collected = {tag: [] for tag in arms}
    native = []
    offset = 0
    for i, batch in enumerate(loader_valid):
        rows = ref.iloc[offset : offset + len(batch.read_ids)]
        check(tuple(rows.index) == batch.read_ids, "changed validation order")
        offset += len(rows)
        shared = frozen(model, _batch_to_device(batch, device), near)
        out = shared.output
        y = out.length
        verify(out, rows.valid_frames.to_numpy(), rows.alpha.iloc[0])
        logits = out.location.status_logits + y.status_logits
        status = np.asarray(CLASSES)[logits.argmax(1).cpu().numpy()]
        check(
            np.array_equal(status, rows.shared_status)
            and np.allclose(shared.speed.cpu().numpy(), rows.s_used, rtol=1e-7)
            and np.isclose(y.alpha.item(), rows.alpha.iloc[0], rtol=1e-7),
            "status, speed or alpha drift",
        )
        mask = y.valid_mask
        sums = (y.frame_poly_prob.double() * mask).sum(1)
        native.append(torch.stack([y.length_nt, sums], 1).cpu().numpy())
        for tag, arm in arms.items():
            estimate, rate = project(arm, shared)
            high = rate.masked_fill(~mask, -torch.inf).amax(1)
            low = rate.masked_fill(~mask, torch.inf).amin(1)
            deviation = (rate / y.alpha - 1.0).abs().masked_fill(~mask, 0).amax(1)
            collected[tag].append(torch.stack([estimate, high - low, deviation], 1))
        if i % 100 == 0 or offset == len(ref):
            print(utc(), base, "validation", offset, "/", len(ref))
    check(offset == len(ref), "incomplete validation")
    estimate, gate = np.concatenate(native).T
    check_prediction(ref.predicted_nt.to_numpy(), estimate, ref[NT].to_numpy(), 10)
    delta_gate = np.abs(gate - ref.gate_sum.to_numpy())
    check(delta_gate.max() <= 0.01, "archived Gate sum drift")
    write_json(
        job.out / f"{base}_replay.json",
        dict(
            reads=len(ref),
            steps=2048,
            shared_gate=True,
            max_gate_sum_delta=delta_gate.max(),
            max_prediction_delta_nt=np.abs(
                estimate - ref.predicted_nt.to_numpy()
            ).max(),
            status_changed=0,
            sha256=job.endpoints[base]["sha256"],
        ),
    )
    ref = combine(
        ref.assign(
            gate_sum=gate,
            gate_coverage=gate / ref.valid_frames,
            constant_rate_nt=estimate,
            predicted_nt=estimate,
        ),
        calls,
        job.focus,
    )
    scores = {base: ref}
    for tag, arm in arms.items():
        output, span, deviation = (
            torch.cat(collected[tag]).cpu().numpy().astype(float).T
        )
        beta = arm.spec["rate_beta"]
        check(
            np.isfinite([output, span, deviation]).all()
            and deviation.max() <= beta + 1e-6
            and (np.abs(output - estimate) <= estimate * beta + 0.001).all()
            and (arm.spec["mode"] != "global" or span.max() <= 1e-6),
            "Rate bounds or global broadcast changed",
        )
        rows = ref.assign(
            model=tag,
            rate_mode=arm.spec["mode"],
            rate_steps=job.steps,
            rate_beta=beta,
            predicted_nt=output,
            rate_correction_nt=output - estimate,
            rate_span=span,
        )
        if arm.rate.speed_weight is not None:
            rows = rows.assign(s_nearest2=[near[uid] for uid in rows.index])
        scores[tag] = combine(rows, calls, job.focus)
        folder = job.out / tag
        write_json(
            folder / "complete.json",
            dict(
                status="complete",
                finished=utc(),
                spec=arm.spec,
                steps=job.steps,
                max_rate_fraction=float(deviation.max()),
                sha256={k: sha(folder / k) for k in ("rate.pt", "losses.tsv")},
            ),
        )
    return scores


def train(job, device):
    """Read checked signals once and process one frozen endpoint at a time."""
    study = replay_inputs(job.parent, job.files, job.data, job.raw, job.out / "cache")
    study.verify_weights()
    reader, prepared, timing = inputs(job, study)
    near = timing.s_nearest2.to_dict() if timing is not None else None
    scores = {}
    for base, endpoint in job.endpoints.items():
        stream = prepared[endpoint["timing"]["stream"]]
        check_sampling(
            stream["audit"], endpoint["timing"]["cap_nt"], job.steps, job.plan["batch"]
        )
        check(
            np.isclose(stream["median"], endpoint["timing"]["train_median"])
            and np.allclose(
                stream["corrected"].loc[job.full.index],
                job.refs[base].loc[job.full.index, "s_local"],
                rtol=1e-7,
            ),
            "training median or validation denominator drift",
        )
        print(utc(), "restoring", base, "step", endpoint["steps"])
        model = restore(job, base, device)
        arms = projections(job, base, model, device)
        fit(job, base, model, stream, arms, reader, near, device)
        scores.update(evaluate(job, base, model, stream, arms, reader, near, device))
        del arms, model
    return scores

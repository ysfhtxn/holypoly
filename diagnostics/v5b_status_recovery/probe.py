"""Paired sum/mean classifier probes with explicit recovery of replay differences."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from cohort import CLASSES, FILE, NT, check, sha
from frames import restore
from measures import PREDICTION_ATOL_NT, save_table
from probes import capture
from run import write_json
from status_replay import compare
from study import utc

from holypoly.models.poly_heads import ReadStatus
from holypoly.training.data import PolyTrainingDataset, collate_poly_training_examples


@contextmanager
def pooling(head, mode):
    """Change only the classifier input [B,128], using valid encoder frames."""
    check(mode in ("sum", "mean"), "invalid pooling")
    if mode == "sum":
        yield
        return
    counts = []

    def record_count(module, args):
        """The second positional input is a bool [B,T] padding mask."""
        check(len(args) >= 2 and args[1].dtype == torch.bool, "missing padding")
        counts.append((~args[1]).sum(1, keepdim=True))

    def divide(module, args):
        """The TCN already zeros padding before the sum."""
        check(len(counts) == 1, "missing length head input")
        return (args[0] / counts.pop().to(args[0].dtype),)

    parent = head.register_forward_pre_hook(record_count)
    classifier = head.status_classifier.register_forward_pre_hook(divide)
    try:
        yield
        check(not counts, "unconsumed pooling hook")
    finally:
        parent.remove()
        classifier.remove()


def annotate(tag, rows, saved, status):
    """Audit every read against the original precision and decision checks."""
    rows["model"] = tag
    rows["saved_nt"] = saved
    rows["saved_status"] = status
    rows["delta_nt"] = rows.predicted_nt - rows.saved_nt
    rows["precision_drift"] = rows.delta_nt.abs().gt(PREDICTION_ATOL_NT)
    rows["status_changed"] = rows.shared_status.ne(rows.saved_status)
    y = rows[NT]
    old = rows.saved_nt
    new = rows.predicted_nt
    rows["group_changed"] = (
        (old.le(10) != new.le(10))
        | (old.lt(y - 10) != new.lt(y - 10))
        | (old.gt(y + 10) != new.gt(y + 10))
    )
    rows["failure_reason"] = np.where(
        rows.shared_status.eq("failure"), "shared_status_failure", ""
    )
    check(
        np.isfinite(rows[["saved_nt", "predicted_nt", "prob_zero_nt"]]).all().all(),
        "nonfinite validation output",
    )
    issues = rows[rows.precision_drift | rows.group_changed | rows.status_changed]
    return dict(
        max_delta_nt=float(rows.delta_nt.abs().max()),
        above_atol=int(rows.precision_drift.sum()),
        status_changed=int(rows.status_changed.sum()),
        group_changed=int(rows.group_changed.sum()),
        strict_pass=issues.empty,
    ), issues


@torch.no_grad()
def features(head, obs, output, mode):
    """Check true activations and evaluate both pooling choices on the same frames."""
    mask = output.length.valid_mask
    check(torch.equal(mask, ~output.feature_padding_mask), "wrong frame mask")
    pooled, pre = obs["first"]
    gelu, logits = obs["last"]
    hidden = obs["gate"][0]
    total = hidden.masked_fill(~mask.unsqueeze(-1), 0).sum(1)
    n = mask.sum(1, keepdim=True)
    check(
        (n > 0).all()
        and torch.equal(pooled, total if mode == "sum" else total / n)
        and torch.equal(logits, output.length.status_logits),
        "pooling mismatch",
    )
    classifier = head.status_classifier
    loc = output.location.status_logits
    data = {
        "predicted_nt": output.length.length_nt,
        "frames": n[:, 0],
        "loc_class": loc.argmax(1),
    }
    for i, lab in enumerate(CLASSES):
        data["location_logit_" + lab] = loc[:, i]
    for current, signal in (("sum", total), ("mean", total / n)):
        if current == mode:
            first, middle, last = pre, gelu, logits
        else:
            first = classifier[0](signal)
            middle = classifier[1](first)
            last = classifier[-1](middle)
        residual = last - classifier[-1].bias
        both = (last + loc) / 2
        prob = both.double().softmax(-1)
        fields = dict(
            feature_norm=signal.norm(dim=1),
            pre_max=first.amax(1),
            pre_min=first.amin(1),
            pre_negative=first.lt(0).float().mean(1),
            gelu_zero=middle.eq(0).all(1),
            bias_only=residual.eq(0).all(1),
            bias_distance=residual.norm(dim=1),
            length_class=last.argmax(1),
            shared_class=both.argmax(1),
            prob_zero_nt=prob[:, 1],
            prob_failure=prob[:, 2],
        )
        for i, lab in enumerate(CLASSES):
            fields["length_logit_" + lab] = last[:, i]
        data.update({current + "_" + k: v for k, v in fields.items()})
    return torch.stack([v.double() for v in data.values()], 1).cpu().numpy(), list(data)


def view(base, mode):
    """Use the chosen classifier output while preserving raw integral estimates."""
    rows = base.copy()
    for col in ("prob_zero_nt", "bias_only", "gelu_zero", "feature_norm", "pre_max"):
        rows[col] = rows[mode + "_" + col]
    for state in ("shared", "length"):
        rows[state + "_status"] = np.array(CLASSES)[
            rows[mode + "_" + state + "_class"].astype(int)
        ]
    rows["location_status"] = np.array(CLASSES)[rows.loc_class.astype(int)]
    return rows


@torch.no_grad()
def evaluate(model, dataset, frame, batch_size, device, mode="sum"):
    """Use the exact validation layout and collect read-level diagnostics in memory."""
    model.eval()
    arrays = []
    with pooling(model.length_head, mode), capture(model.length_head) as obs:
        for i in range(0, len(frame), batch_size):
            group = frame.iloc[i : i + batch_size]
            batch = collate_poly_training_examples(
                [dataset[j] for j in range(i, i + len(group))],
                supervise_status=True,
                require_s_local=True,
            )
            check(batch.read_ids == tuple(group.index), "shuffled validation")
            obs.clear()
            out = model.forward_poly(
                batch.signal.to(device),
                batch.raw_padding_mask.to(device),
                s_local=batch.s_local.to(device),
            )
            values, fields = features(model.length_head, obs, out, mode)
            arrays.append(values)
            if i % (batch_size * 100) == 0:
                print(utc(), "evaluated", i + len(group), "/", len(frame))
    values = np.concatenate(arrays)
    check(np.isfinite(values).all(), "nonfinite activations")
    rows = frame[
        [
            NT,
            FILE,
            "split",
            "label_source",
            "label_status",
            "quality_tier",
            "speed_reliability",
            "valid_frames",
        ]
    ].copy()
    rows[fields] = values
    check(np.array_equal(rows.frames, rows.valid_frames), "frame counts changed")
    return view(rows, mode)


def describe(rows, mode):
    """Report status errors independently of raw length and simulated zeroing."""
    z = rows[NT].eq(0)
    missed = rows.shared_status.ne("zero_nt")
    return dict(
        model=rows.model.iloc[0],
        pooling=mode,
        n=len(rows),
        bias_only=int(rows.bias_only.sum()),
        gelu_zero=int(rows.gelu_zero.sum()),
        median_pre_max=float(rows.pre_max.median()),
        median_feature_norm=float(rows.feature_norm.median()),
        length_class_zero=int(rows.length_status.eq("zero_nt").sum()),
        zero_missed=int((z & missed).sum()),
        positive_called_zero=int((~z & ~missed).sum()),
        status_wrong=int(rows.label_status.ne(rows.shared_status).sum()),
        status_failure=int(rows.shared_status.eq("failure").sum()),
        zero_brier=float(((z.astype(float) - rows.prob_zero_nt) ** 2).mean()),
    )


def summarize(folder, rows, mode, thresholds):
    """Export one self-contained comparison per model, including nominal strata."""
    results = []
    detail = []
    for method in ("sum", "mean"):
        current = view(rows, method)
        results.append(describe(current, method))
        cmp = compare(current, thresholds)
        cmp["pooling"] = method
        cmp["actual_forward"] = mode == method
        detail.append(cmp)
    combined = pd.concat(detail, ignore_index=True)
    save_table(pd.DataFrame(results), folder / "activation.tsv")
    save_table(combined[combined[NT] == "all"], folder / "thresholds.tsv")
    save_table(combined[combined[NT] != "all"], folder / "by_length.tsv")
    print(pd.DataFrame(results).to_string(index=False))
    return results


def run_probes(out, sets, reader, frame, jobs, meta, device, plan, info):
    """Save each model, including drifted reads, before processing the next one."""
    check([s.name.lower() for s in ReadStatus] == CLASSES, "status ordering")
    for key in ("bonito_weights", "model_config"):
        check(sha(Path(meta["files"][key])) == meta["sha256"][key], "model changed")
    dataset = PolyTrainingDataset(sets["length_validation"], reader)
    model = None
    info["models"] = {}
    info["tolerance_nt"] = PREDICTION_ATOL_NT
    for tag, (epoch, path, summary) in jobs.items():
        folder = out / tag
        print(utc(), "restoring", tag)
        model, stats = restore(path, f"C{epoch}", summary, meta, model, device)
        # Keep the weight digest separate from the TSV hashes consumed by report().
        stats["checkpoint_sha256"] = stats.pop("sha256")
        cfg = summary["joint_config"]
        check(
            stats["global_step"] == epoch * cfg["v5b"]["draws_per_epoch"]["sequence"]
            and (
                epoch != 5 or stats["checkpoint_sha256"] == summary["checkpoint_sha256"]
            ),
            "wrong checkpoint",
        )
        rows = evaluate(model, dataset, frame, cfg["length_batch_size"], device)
        audit, issues = annotate(tag, rows, frame[tag], frame[tag + "_status"])
        print(utc(), tag, audit)
        folder.mkdir()
        save_table(rows.reset_index(), folder / "reads.tsv")
        save_table(issues.reset_index(), folder / "exceptions.tsv")
        # Drift does not pass the strict check. Always keep the original validation
        # regression for gate comparisons, flag changed group or state explicitly.
        stats.update(
            audit=audit,
            activation=summarize(folder, rows, "sum", plan["thresholds"]),
            sha256={p.name: sha(p) for p in folder.glob("*.tsv")},
        )
        write_json(folder / "audit.json", stats)
        info["models"][tag] = stats
    info["strict_pass"] = all(
        x["audit"]["strict_pass"] for x in info["models"].values()
    )

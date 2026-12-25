"""Frozen, matched background, Transformer and duration interventions."""

from types import SimpleNamespace

import numpy as np
from backgrounds import context_tests, extension_tables, extension_tests
from cohort import NT, check
from encoder_trace import PREFIX, capture
from layer_patch import measure, paired, pretrained_model, save_comparison, splice
from paired import restore
from perturb import crop_heads, native_forward
from plateau_replay import extend, inputs

SEGMENTS = ((10, 12), (13, 14), (14, 14), (14, 16), (15, 16), (10, 16))
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def readout(model, rows, features, plan, speed, native, shift):
    """Upsample a convolution-grid activation and use the original candidate mask."""
    enc = model.basecaller.encoder
    stride = plan["model_config"]["poly_stride"]
    check(
        features.shape[1] * 2 * stride == plan["settings"]["chunk_size_samples"]
        and enc.upsample.scale_factor == 2,
        "unexpected layer geometry",
    )
    out = SimpleNamespace(encoder_features=enc.upsample(features))
    return measure(rows, crop_heads(model, out, native, speed, shift // stride), plan)


def verify(obs, ref, label):
    """Require paired length and status to reproduce the prior control."""
    check(
        np.allclose(obs["nt"], ref["nt"], rtol=0, atol=0.01)
        and np.array_equal(obs["status"], ref["status"]),
        f"control drift: {label}",
    )


def segment_tests(model, rows, plan, speed, native, base, real, before, after, control):
    """Switch the net aligned candidate update of an inclusive layer interval."""
    blocks = list(model.basecaller.encoder.transformer_encoder.children())
    step = 2 * plan["model_config"]["poly_stride"]
    check(
        len(blocks) == 18 and PREFIX % step == 0, "expected the archived 18-layer stack"
    )
    counts = (
        (rows.chunk_end_sample - rows.chunk_start_sample + step - 1) // step
    ).to_numpy()
    gap = np.abs(real["nt"] - base["nt"])
    tables = []
    for lo, hi in SEGMENTS:
        start = f"transformer_{lo - 1:02d}"
        end = f"transformer_{hi:02d}"
        changed = splice(
            after[end],
            before[end],
            PREFIX // step,
            counts,
            (after[start], before[start]),
        )
        for layer in blocks[hi:]:
            changed = layer(changed)
        obs = readout(model, rows, changed, plan, speed, native, PREFIX)
        if lo == hi == 14:
            verify(obs, control.loc[rows.index], "single layer 14")
        data = paired(rows, base, obs)
        tables.append(
            data.assign(
                first_layer=lo,
                last_layer=hi,
                unpatched_abs_delta_nt=gap,
                recovery_nt=gap - data.abs_delta_nt,
                recovered=data.abs_delta_nt < gap,
            )
        )
    return tables


def interpolation(model, other, rows, plan, speed, native, before, after, controls):
    """Interpolate only the last block using cached identical upstream features."""
    import torch

    main = list(model.basecaller.encoder.transformer_encoder.children())
    init = list(other.basecaller.encoder.transformer_encoder.children())
    check(len(main) == len(init) == 18, "different Transformer stack")
    initial = dict(init[-1].named_parameters())
    final = dict(main[-1].named_parameters())
    check(initial.keys() == final.keys(), "incompatible block parameters")
    tables = []
    for weight in FRACTIONS:
        params = {key: torch.lerp(initial[key], final[key], weight) for key in initial}

        def predict(layers, shift, params=params):
            """Read a full or cropped candidate with a temporary weight mapping."""
            z = torch.func.functional_call(
                main[-1], params, (layers["transformer_17"],)
            )
            return readout(model, rows, z, plan, speed, native, shift)

        a = predict(before, 0)
        b = predict(after, PREFIX)
        if weight in (0, 1):
            arm = "tuned" if weight == 1 else "pretrained"
            ref = controls[arm].loc[rows.index]
            verify(
                a, {"nt": ref.native_nt, "status": ref.native_status}, arm + " native"
            )
            verify(b, ref, arm + " shifted")
        df = paired(rows, a, b)
        ae = (df.native_nt - df[NT]).abs()
        tables.append(
            df.assign(
                tuned_fraction=weight,
                native_abs_error_nt=ae,
                native_within10=ae <= 10,
                native_zero=df.native_status.eq("zero_nt"),
                native_failure=df.native_status.eq("failure"),
                shift_gt10=df.abs_delta_nt > 10,
            )
        )
    return tables


def replay(frozen, controls, files, spec, plan, stages, seed, out, device):
    """One pass over intact validation batches. No gradient or checkpoint writes."""
    import torch

    src, receipt, entries, ref, panel = frozen
    width = plan["settings"]["chunk_size_samples"]
    prefix = bool(set(stages).intersection(("p0", "p1", "p2", "p3")))
    selected = panel.index if prefix else panel.index[:0]
    x, h = inputs(src, entries, panel, selected, width)
    model = restore(src, "original", receipt, plan, device)
    other = pretrained_model(files, model, plan, device) if "p3" in stages else None
    rng = np.random.default_rng(seed)
    trace = bool(set(stages).intersection(("p2", "p3")))
    results = {k: [] for k in ("p0", "p1", "p2", "p3", "p4")}
    batch = plan["batch"]
    with torch.no_grad():
        for i in range(0, len(panel), batch):
            rows = panel.iloc[i : i + batch]
            raw = x[i : i + batch]
            with capture(model, trace) as before:
                native, _, speed = native_forward(model, rows, raw, ref, device)
            base = measure(rows, native, plan)
            if prefix:
                history = h[i : i + batch]
                real, after = extend(
                    model, rows, raw, history, PREFIX, plan, speed, native, trace
                )
                verify(real, controls["tuned"].loc[rows.index], "real prefix")
                if "p0" in stages or "p1" in stages:
                    a, b = context_tests(
                        model,
                        rows,
                        raw,
                        history,
                        plan,
                        speed,
                        native,
                        base,
                        real,
                        stages,
                        rng,
                    )
                    results["p0"].extend(a)
                    results["p1"].extend(b)
                if "p2" in stages:
                    results["p2"].extend(
                        segment_tests(
                            model,
                            rows,
                            plan,
                            speed,
                            native,
                            base,
                            real,
                            before,
                            after,
                            controls["layer14"],
                        )
                    )
                if "p3" in stages:
                    results["p3"].extend(
                        interpolation(
                            model,
                            other,
                            rows,
                            plan,
                            speed,
                            native,
                            before,
                            after,
                            controls,
                        )
                    )
                after.clear()
                before.clear()
            if "p4" in stages:
                results["p4"].extend(
                    extension_tests(model, rows, raw, speed, base, plan, spec)
                )
            print("Replay", min(i + batch, len(panel)), "/", len(panel))
    keys = dict(
        p0=["background", "left_samples", "right_samples", "left_ms"],
        p1=["background"],
        p2=["first_layer", "last_layer"],
        p3=["tuned_fraction"],
    )
    zero = ["delta_vs_zero_nt", "abs_delta_vs_zero_nt"]
    fields = dict(
        p0=zero,
        p1=[*zero, "delta_vs_real_nt"],
        p2=["unpatched_abs_delta_nt", "recovery_nt", "recovered"],
        p3=[
            "native_abs_error_nt",
            "native_within10",
            "native_zero",
            "native_failure",
            "shift_gt10",
        ],
    )
    counts = dict(p0=10, p1=5, p2=len(SEGMENTS), p3=len(FRACTIONS))
    for stage in keys:
        if stage in stages:
            tables = results[stage]
            check(
                len(tables) == counts[stage] * len(panel) // batch
                and all(len(data) == batch for data in tables),
                "incomplete panel",
            )
            save_comparison(tables, stage, keys[stage], fields[stage], out)
    if "p4" in stages:
        extension_tables(results["p4"], out)

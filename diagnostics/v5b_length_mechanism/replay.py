"""Strictly restore the partial C5 continuation and replay only the selected IDs."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import toml
import torch
from cohort import check, sha
from frames import extract, records_for, serializable
from run import write_json

from holypoly.models.model import (
    HolypolyModel,
    head_config_from_checkpoint,
    load_bonito_v5_model,
)
from holypoly.models.poly_heads import BONITO_V5_STRIDE
from holypoly.training.data import PolyTrainingDataset
from holypoly.training.engine import require_single_cuda_device, set_random_seed


def check_state(saved, plan):
    """A step-2048 snapshot still has completed epoch 5, not epoch 6."""
    cfg = saved["joint_config"]
    diag = cfg["diagnostic_control"]
    check(
        saved["global_step"] == plan["global_step"]
        and saved["epoch"] == 5
        and saved["branch_origin"]["sha256"] == plan["origin_sha256"]
        and saved["random_seed"] == saved["data_order_seed"] == plan["training_seed"]
        and saved["manifest_schema_version"] == plan["manifest_schema"]
        and cfg["stability"] == plan["schedule"]
        and cfg["v5b"]["inputs"] == plan["hashes"]
        and cfg["head_learning_rate"] == 3e-4
        and cfg["encoder_learning_rate"] == 1e-5
        and cfg["length_batch_size"] == plan["batch"]
        and not cfg.get("isolate_status_gradients", False)
        and cfg["lambda_basecall"] == plan["lambda_basecall"]
        and saved["loss_config"] == plan["loss"]
        and diag["status_pooling"] == "sum"
        and diag["target_epoch"] == 6
        and diag["partial_epoch"] == 6
        and diag["diagnostic_only"]
        and not diag["epoch_complete"]
        and diag["completed_steps_in_epoch"] == 2048
        and diag["streams"] == plan["schedule"]["streams"],
        "wrong checkpoint step, training schedule or pooling",
    )


def restore(plan, device):
    """Load trusted weights after verifying fingerprints, architecture and objective."""
    path = Path(plan["checkpoint"])
    check(sha(path) == plan["checkpoint_sha256"], "step_2048.pt digest changed")
    for name in ("model_config", "bonito_weights"):
        check(sha(Path(plan["files"][name])) == plan["hashes"][name], f"changed {name}")
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    check_state(saved, plan)
    head = head_config_from_checkpoint(saved)
    cfg = Path(plan["files"]["model_config"])
    check(
        Path(plan["files"]["bonito_weights"]).parent == cfg.parent
        and serializable(head) == plan["model_config"]
        and not head["use_exit_bias"]
        and head["poly_stride"] == BONITO_V5_STRIDE
        and saved["model_config"] == toml.load(cfg)
        and saved["model_config"]["standardisation"] == plan["standardisation"],
        "model architecture, standardisation or stride changed",
    )
    model = HolypolyModel(
        load_bonito_v5_model(cfg.parent, device=str(device)), **head
    ).to(device)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.requires_grad_(False).eval()
    scalars = model.length_head_scalars()
    check(
        scalars["b_exit"] == 0
        and scalars["alpha"] > 0
        and model.parameter_counts()["trainable"] == 0,
        "unexpected exit bias, alpha or trainable parameters",
    )
    return model, scalars


def signals(df, plan, out):
    """Read requested POD5 IDs once. Keep calibrated pA traces only in memory."""
    import pod5

    meta = dict(
        files=plan["files"],
        sha256=plan["hashes"],
        manifest_schema=plan["manifest_schema"],
    )
    records = records_for(df, meta, Path(plan["raw_root"]), Path(plan["original_raw"]))
    groups = defaultdict(dict)
    for r in records:
        groups[r.pod5_path][r.read_id] = r.raw_signal_length
    pa = {}
    try:
        for i, (path, wanted) in enumerate(sorted(groups.items()), 1):
            print("POD5", i, "/", len(groups), "selected", len(wanted))
            with pod5.Reader(path) as reader:
                for read in reader.reads(selection=list(wanted), preload={"samples"}):
                    uid = str(read.read_id)
                    trace = read.signal_pa
                    check(
                        uid in wanted
                        and uid not in pa
                        and len(trace) == wanted[uid]
                        and np.isfinite(trace).all()
                        and read.run_info.sample_rate == df.at[uid, "sample_rate_hz"],
                        "invalid signal, duplicate ID or sample rate",
                    )
                    pa[uid] = trace
            check(wanted.keys() <= pa.keys(), "missing requested signal")
    except Exception as exc:
        write_json(
            out / "failed_inputs.json",
            dict(
                status="failure",
                reason=str(exc),
                unread=sorted(set(df.index) - pa.keys()),
            ),
        )
        raise
    norm = plan["standardisation"]

    def normalized(path, uid):
        """Apply the archived training standardisation before slicing and padding."""
        check(uid in groups[path], "signal/read association mismatch")
        return (torch.from_numpy(pa[uid]).float() - norm["mean"]) / norm["stdev"]

    return PolyTrainingDataset(records, normalized), pa


def replay(df, plan, out):
    """Extract ragged gate/rate frames, fused status inputs and trained alpha once."""
    device = torch.device("cuda:0")
    require_single_cuda_device(device)
    check(torch.cuda.device_count() == 1, "select exactly one GPU")
    set_random_seed(plan["training_seed"])
    model, scalars = restore(plan, device)
    dataset, pa = signals(df, plan, out)
    arrays = extract(model, list(dataset), df, plan["batch"], device)
    arrays.update(
        read_id=df.index.to_numpy(dtype=str),
        offsets=np.r_[0, df.valid_frames.to_numpy(np.int64).cumsum()],
    )
    info = dict(
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        **scalars,
    )
    return arrays, pa, info

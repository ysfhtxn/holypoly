"""Paired inputs and cached frozen prefixes for one diagnostic training process."""

import math
import os
from contextlib import contextmanager
from unittest.mock import patch

import torch
from collect import ARCHIVE, rank
from paired_data import CFG
from position_probe import heads
from replay import DEVICE, load_model

from holypoly.models.joint_model import create_joint_optimizer
from holypoly.training import joint_engine
from holypoly.training.data import collate_poly_training_examples
from holypoly.training.losses import PolyAuxiliaryLoss, PolyLossWeights


def start():
    """Load the unchanged training model and verify the original three losses."""
    assert (
        torch.cuda.device_count() == 1 and "," not in os.environ["CUDA_VISIBLE_DEVICES"]
    )
    prop = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(
        CFG["cap_gib"] * 1024**3 / prop.total_memory, 0
    )
    model, ck, prov = load_model(ARCHIVE)
    config = prov["joint_config"]
    assert config["lambda_basecall"] == 0.1 and config["sequence_batch_size"] == 1
    assert config["unfreeze_last_layers"] == 1 and not config["location_supervision"]
    assert config["status_supervision"] and prov["scalars"]["b_exit"] == 0
    assert prov["loss"] == dict(
        lambda_location=0.0,
        lambda_length=1.0,
        lambda_status=1.0,
        length_loss="huber",
        huber_delta_nt=10.0,
        zero_nt_length_weight=1.0,
    )
    rates = {
        g["group_name"]: g["lr"] for g in ck["optimizer_state_dict"]["param_groups"]
    }
    assert (
        rates == CFG["lr"]
        and config["weight_decay"] == 0
        and config["gradient_clip_norm"] == 2
    )
    enc = model.basecaller.encoder
    layers = list(enc.transformer_encoder.children())
    assert len(layers) == 18 and enc.upsample.scale_factor == 2
    assert not any(
        p.requires_grad
        for layer in [enc.conv, *layers[:-1], enc.upsample, enc.crf]
        for p in layer.parameters()
    )
    assert all(p.requires_grad for p in layers[-1].parameters())
    return model, ck, prov, PolyAuxiliaryLoss(PolyLossWeights(**prov["loss"]))


def fresh(model, ck):
    """Restart all arms at precisely the same weights and reset AdamW."""
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.zero_grad(set_to_none=True)
    return create_joint_optimizer(
        model,
        head_learning_rate=CFG["lr"]["poly_heads"],
        encoder_learning_rate=CFG["lr"]["encoder_tail"],
        weight_decay=0.0,
    )


def schedule(uid, length, seed, epoch):
    """Use independent, purpose-keyed hashes, with exactly one shifted epoch."""
    room = (CFG["width"] - length) // CFG["token"]
    if epoch not in (1, 2) or room < 0 or length < 1:
        raise ValueError("invalid schedule")
    if not room or epoch != 1 + rank(seed, uid + "/epoch") % 2:
        return 0, "left"
    small = rank(seed, uid + "/range") % 2 == 0
    limit = min(room, CFG["near"]) if small else room
    return 1 + rank(seed, uid + "/step") % limit, "near" if small else "wide"


def speeds(raw):
    """Apply the two locked transforms in samples per base before float32 input."""
    if not (math.isfinite(raw) and raw > 0):
        raise ValueError("no timing")
    return [min(60.0, max(4.0, v)) for v in [raw, math.sqrt(raw * CFG["s0"])]]


def collate(examples, half):
    """Match training batches exactly except for the selected timing tensor."""
    timing = {e.record.read_id: speeds(e.record.s_local)[int(half)] for e in examples}
    return collate_poly_training_examples(
        examples, supervise_status=True, require_s_local=True, local_speeds=timing
    )


def translate(batch, steps):
    """Create a shifted [B,1,12000] tensor without changing the source or phase."""
    shift = torch.as_tensor(steps, dtype=torch.long) * CFG["token"]
    x = batch.signal
    n = batch.raw_lengths_samples
    if (shift < 0).any() or (shift + n > x.shape[2]).any():
        raise ValueError("truncation")
    t = torch.arange(x.size(2))[None] - shift[:, None]
    valid = (t >= 0) & (t < n[:, None])
    dest = x.gather(2, t.clamp_min(0)[:, None]).masked_fill(~valid[:, None], 0.0)
    assert torch.equal(dest[:, 0][valid], x[:, 0][~batch.raw_padding_mask])
    assert torch.equal(valid.sum(1), n)
    return dest


@torch.no_grad()
def prefix(model, x):
    """Compute detached float32 [B,T,512] outputs up to frozen block 17."""
    enc = model.basecaller.encoder
    assert not enc.conv.training and not enc.transformer_encoder.training
    h = enc.conv(x)
    for layer in list(enc.transformer_encoder.children())[:-1]:
        h = layer(h)
    assert not h.requires_grad and h.dtype == torch.float32
    return h


def finish(model, h, steps, lengths, speed):
    """Evaluate the unfrozen Transformer and both trainable heads in the graph."""
    enc = model.basecaller.encoder
    last = enc.transformer_encoder[-1](h)
    return heads(model, enc.upsample(last), steps, lengths, speed)


def sequence_input(example):
    """Match joint_engine.sequence_scores padding to a 12-sample multiple."""
    n = example.signal.numel()
    return torch.nn.functional.pad(example.signal.to(DEVICE), (0, (-n) % 12))[
        None, None
    ]


def sequence_tail(model, h, n):
    """Use native last block, original upsample, CRF projection and valid crop."""
    enc = model.basecaller.encoder
    scores = enc.crf(enc.upsample(enc.transformer_encoder[-1](h)))
    assert scores.shape[0] == (n + 11) // 12 * 2
    return scores[: (n + 5) // 6].float().contiguous()


class Cache:
    """Store only frozen activations on host RAM, keyed by ID and true shift."""

    def __init__(self, model):
        """Cache is local to a locked checkpoint and its verified source."""
        self.model = model
        self.poly = {}
        self.seq = {}

    def reset_positions(self):
        """Discard seed-specific layouts only after both augmented arms."""
        self.poly = {k: v for k, v in self.poly.items() if k[1] == 0}

    def prepare(self, batch, steps):
        """Cache full-width real and padding tokens with no float compression."""
        keys = list(zip(batch.read_ids, steps, strict=True))
        missing = [i for i, key in enumerate(keys) if key not in self.poly]
        if missing:
            x = translate(batch, steps)[missing].to(DEVICE)
            h = prefix(self.model, x).cpu()
            for i, item in zip(missing, h, strict=True):
                self.poly[keys[i]] = item
        return torch.stack([self.poly[key] for key in keys]).to(DEVICE)

    def sequence(self, model, example, device):
        """Cache the same prefix on head windows without altering CRF training."""
        assert model is self.model and device == DEVICE
        uid = example.record.read_id
        if uid not in self.seq:
            self.seq[uid] = prefix(model, sequence_input(example)).cpu()
        return sequence_tail(model, self.seq[uid].to(DEVICE), example.signal.numel())

    @contextmanager
    def paired(self, batches, layouts):
        """Supply translated features to the unmodified joint training engine."""
        stream = iter(zip(batches, layouts, strict=True))

        def call(
            signal, raw_padding_mask, *, s_local, timing_reference=None, measure=None
        ):
            """Training order is checked against the original batch at every step."""
            batch, steps = next(stream)
            assert timing_reference is None and batch.timing_reference is None
            assert torch.equal(batch.signal.to(DEVICE), signal)
            assert torch.equal(batch.s_local.to(DEVICE), s_local)
            assert torch.equal(batch.raw_padding_mask.to(DEVICE), raw_padding_mask)
            lengths = batch.raw_lengths_samples.to(DEVICE)
            h = self.prepare(batch, steps)
            result = finish(
                self.model, h, torch.tensor(steps, device=DEVICE), lengths, s_local
            )
            assert torch.equal(result.length.valid_mask.sum(1), (lengths + 5) // 6)
            return result

        with (
            patch.object(self.model, "forward_poly", call),
            patch.object(joint_engine, "sequence_scores", self.sequence),
        ):
            yield
        assert next(stream, None) is None


def run_epoch(model, batches, layouts, seqs, loss, optimizer, step, cache):
    """Keep the joint optimizer order, gradients, weights and clipping."""
    with cache.paired(batches, layouts):
        return joint_engine.train_joint_epoch(
            model,
            batches,
            seqs,
            loss,
            optimizer,
            lambda_basecall=0.1,
            device=DEVICE,
            gradient_clip_norm=2.0,
            global_step=step,
        )


def check_step(model, batch, seq, loss, cache, seed, steps=None):
    """Collect a training-mode gradient snapshot for identical-dropout comparisons."""
    from holypoly.training.engine import set_random_seed

    model.train()
    model.zero_grad(set_to_none=True)
    set_random_seed(seed)
    input_data = batch.signal.to(DEVICE)
    pad = batch.raw_padding_mask.to(DEVICE)
    s = batch.s_local.to(DEVICE)
    if steps is None:
        output = model.forward_poly(input_data, pad, s_local=s)
        scores = joint_engine.sequence_scores(model, seq, DEVICE)
    else:
        output = finish(
            model,
            cache.prepare(batch, steps),
            torch.tensor(steps, device=DEVICE),
            batch.raw_lengths_samples.to(DEVICE),
            s,
        )
        scores = cache.sequence(model, seq, DEVICE)
    aux = loss(
        output,
        batch.location_targets.to(DEVICE),
        batch.true_length_nt.to(DEVICE),
        batch.status_targets.to(DEVICE),
    )["total_loss"]
    crf = joint_engine.reference_crf_loss(model, scores, seq, DEVICE)
    assert torch.isfinite(aux) and torch.isfinite(crf)
    aux.backward()
    (0.1 * crf).backward()
    for p in model.parameters():
        if not p.requires_grad:
            assert p.grad is None
    y = output.length
    state = [
        output.feature_padding_mask,
        y.frame_poly_prob,
        y.frame_rate,
        y.length_nt,
        y.status_logits,
        output.location.status_logits,
        aux,
        crf,
        scores,
    ]
    grad = torch.cat(
        [
            p.grad.detach().flatten()
            for p in model.trainable_parameters()
            if p.grad is not None
        ]
    )
    assert torch.isfinite(grad).all() and grad.norm() > 0
    return [t.detach().cpu() for t in state], grad.cpu()


def samples_for_epoch(train, sequences, rng, seed, arm, epoch):
    """Use the same permutations for every arm without consuming dropout RNG."""
    augment, half = CFG["arms"][arm]
    order = rng.permutation(len(train))
    batch_size = CFG["batch"]
    layouts, batches, kinds = [], [], []
    for i in range(0, len(order), batch_size):
        items = [train[j] for j in order[i : i + batch_size]]
        batch = collate(items, half)
        moves = [
            schedule(e.record.read_id, e.record.chunk_length_samples, seed, epoch)
            if augment
            else (0, "left")
            for e in items
        ]
        layouts.append([m[0] for m in moves])
        kinds.extend(m[1] for m in moves)
        batches.append(batch)
    seqs = [[sequences[i]] for i in rng.permutation(len(sequences))[: len(batches)]]
    return batches, layouts, seqs, kinds

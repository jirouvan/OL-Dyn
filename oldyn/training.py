"""Supervision and optimizer updates for the three local normal estimators.

Build each row from a frozen baseline prediction. Training combines independent
losses on those inputs. The inference pipeline applies the heads in sequence.
No image encoder, dataset loader or reference labels are part of the network.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch.nn import functional as F

from .networks import HEADS, EqualSourceAttention, rays_from_K, weighted_planes


_EDGE_KEYS = ("edges", "query_index", "points", "base", "density")
_FEATURES = tuple(f"feature_{i}" for i in range(4))
_SOURCE_KEYS = ("scatter", "quality", "available", "target")
_DENSE_KEYS = ("K", "local_normal", "residual", "local_valid", "gt_normal", "gt_valid", *_FEATURES)
_MASKS = {"local_valid", "gt_valid", "available"}


def _sample_yx(mask, index, queries):
    choices = np.argwhere(mask)
    if len(choices) > queries:
        rng = np.random.default_rng(17 + index)
        choices = choices[rng.choice(len(choices), queries, replace=False)]
    return choices


def make_sample(modules, frame, baseline, labels, index, queries=256):
    """Prepare an unbatched training example from numpy arrays.

    Use a separate SurfacePipeline(heads=None) and call step(frame,
    return_training=True) to obtain baseline. Reset it at sequence boundaries.
    For TPR, frame holds K and feature_0 through feature_3, the frozen MiT
    feature maps in CHW layout. labels contains valid [H,W] and camera-frame
    normal_C [H,W,3]. Keep labels out of frame and baseline.

    index is the stable, zero-based frame index in the training partition,
    independent of epoch order. LSG and SBA sample up to 256 queries per
    frame by default. TPR uses every eligible pixel.
    """
    modules = tuple(modules)
    if not modules or not set(modules) <= HEADS.keys():
        raise ValueError("Select at least one of M2, M3 and M5")
    if index < 0 or queries <= 0:
        raise ValueError("Expected a nonnegative frame index and a positive query budget")
    valid = np.asarray(labels["valid"], dtype=bool)
    normal = np.asarray(labels["normal_C"], dtype=np.float32)
    if valid.ndim != 2 or normal.shape != (*valid.shape, 3):
        raise ValueError("Expected valid [H,W] and normal_C [H,W,3]")
    if baseline["local_valid"].shape != valid.shape:
        raise ValueError("Predictions and labels must share the same pixel grid")
    row = {}
    if "M2" in modules:
        from .support import support_edges

        mask = valid & baseline["geometry_valid"] & (baseline["instances"] > 0)
        yx = _sample_yx(mask, index, queries)
        fields = support_edges(baseline, yx) if len(yx) else None
        if fields is None:
            fields = (
                np.empty((0, 10), np.float32),
                np.empty(0, np.int64),
                np.empty((0, 3), np.float32),
                np.empty(0, np.float32),
                np.empty(0, np.float32),
            )
        row["M2"] = dict(zip(_EDGE_KEYS, fields, strict=True), target=normal[yx[:, 0], yx[:, 1]])
    if "M3" in modules:
        row["M3"] = {
            "K": np.asarray(frame["K"], dtype=np.float32),
            "local_normal": baseline["local_normal"],
            "residual": baseline["residual"],
            "local_valid": baseline["local_valid"],
            "gt_normal": normal,
            "gt_valid": valid,
            **{key: np.asarray(frame[key], dtype=np.float32) for key in _FEATURES},
        }
    if "M5" in modules:
        y, x = _sample_yx(valid & baseline["baseline_valid"], index, queries).T
        row["M5"] = {
            "scatter": baseline["source_scatter"][:, y, x].transpose(1, 0, 2).astype(np.float32),
            "quality": baseline["source_quality"][:, y, x].transpose(1, 0, 2).astype(np.float32),
            "available": baseline["source_valid"][:, y, x].T,
            "target": normal[y, x],
        }
    return row


def collate(modules, rows):
    """Combine frame samples, offsetting graph indices and pooling sparse queries."""
    if not rows:
        raise ValueError("An optimizer batch must contain at least one frame")
    batch = {"frame_count": len(rows)}
    for name in modules:
        samples = [row[name] for row in rows]
        if name == "M2":
            offsets = np.cumsum([0] + [len(s["target"]) for s in samples[:-1]])
            batch[name] = {
                k: torch.from_numpy(np.concatenate([s[k] for s in samples]))
                for k in ("edges", "points", "base", "density", "target")
            }
            batch[name]["query_index"] = torch.from_numpy(
                np.concatenate([s["query_index"] + offset for s, offset in zip(samples, offsets)])
            )
        elif name == "M3":
            batch[name] = {
                k: torch.from_numpy(np.stack([s[k] for s in samples])) for k in _DENSE_KEYS
            }
        elif name == "M5":
            batch[name] = {
                k: torch.from_numpy(np.concatenate([s[k] for s in samples]))[None]
                for k in _SOURCE_KEYS
            }
        else:
            raise ValueError(f"Unknown head {name}")
    return batch


def orientation_loss(pred, target, valid):
    """Equation (10), mean axial normal loss and number of supervised queries."""
    good = valid.bool() & torch.isfinite(pred).all(-1) & torch.isfinite(target).all(-1)
    if not bool(good.any()):
        return pred[good].sum() * 0, 0
    p = F.normalize(pred[good], dim=-1)
    q = F.normalize(target[good], dim=-1)
    return (1 - (p * q).sum(-1).abs().clamp(max=1)).mean(), int(good.sum())


def _head_loss(name, head, batch):
    param = next(head.parameters())

    def field(key):
        dtype = torch.bool if key in _MASKS else torch.long if key == "query_index" else torch.float32
        return batch[key].detach().to(device=param.device, dtype=dtype, non_blocking=True)

    if name == "M2":
        target = field("target")
        queries = len(target)
        if not queries:
            return param.sum() * 0, 0
        index = field("query_index")
        weights = head(field("edges"), index, queries, field("base"), field("density"))
        normals, valid, _ = weighted_planes(field("points"), weights, index, queries)
        return orientation_loss(normals, target, valid)
    if name == "M3":
        local = field("local_normal").permute(0, 3, 1, 2)
        rays = rays_from_K(field("K"), *local.shape[-2:])
        features = tuple(field(k) for k in _FEATURES)
        valid = field("local_valid")
        normals = head(features, local, rays, field("residual")[:, None], valid)
        return orientation_loss(
            normals.permute(0, 2, 3, 1), field("gt_normal"), valid & field("gt_valid")
        )
    if name == "M5":
        target = field("target")
        if not target.shape[1]:
            return param.sum() * 0, 0
        available = field("available")
        normals = head(field("scatter"), field("quality"), available)
        return orientation_loss(normals, target, available.any(-1))
    raise ValueError(f"Unknown head {name}")


def _trainable(heads):
    if not heads.modules_used:
        raise ValueError("The baseline has no trainable heads")
    if "M5" in heads.modules_used and isinstance(heads.part("M5"), EqualSourceAttention):
        raise ValueError("Equal source weighting is an inference-only control")


def forward_loss(heads, batch):
    """Return the differentiable sum of active losses and detached per-head statistics.

    For a custom tensor loader, supply each active entry below, plus frame_count.
    E counts edges, Q counts queries and K in array shapes denotes source frames.

    M2: edges [E,10], query_index [E], points [E,3], base and density [E],
        target [Q,3]. Query indices refer to the concatenated targets.
    M3: K [B,3,3], feature_0 to feature_3 [B,C,h,w], local_normal and gt_normal
        [B,H,W,3], residual, local_valid and gt_valid [B,H,W].
    M5: scatter [B,Q,K,6], quality [B,Q,K,4], available [B,Q,K],
        target [B,Q,3]. The collator pools queries into one leading dimension.
    """
    _trainable(heads)
    losses, details = [], {}
    for name in heads.modules_used:
        loss, count = _head_loss(name, heads.part(name), batch[name])
        losses.append(loss)
        details[name] = {"loss": float(loss.detach()), "count": count}
    return sum(losses), details


def make_optimizer(heads, *, lr=3e-4, weight_decay=0.01):
    """Create a fresh AdamW optimizer for independent or continued training."""
    _trainable(heads)
    return torch.optim.AdamW(heads.parameters(), lr=lr, weight_decay=weight_decay)


def train_step(heads, optimizer, batch):
    """Apply one optimizer update to a collated batch or sequence of microbatches.

    Microbatch means are weighted by frame count, then gradients are clipped
    separately per head. Group 64 frames per update for the independent runs,
    or 256 for continued training after loading the independent checkpoints.
    """
    batches = [batch] if isinstance(batch, Mapping) else list(batch)
    if not batches or any(b["frame_count"] <= 0 for b in batches):
        raise ValueError("Each microbatch must contain training frames")
    frames = sum(b["frame_count"] for b in batches)
    heads.train()
    optimizer.zero_grad(set_to_none=True)
    stats = {name: {"loss": 0.0, "count": 0} for name in heads.modules_used}
    total = 0.0
    for b in batches:
        loss, details = forward_loss(heads, b)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        units = b["frame_count"]
        (loss * units / frames).backward()
        total += float(loss.detach()) * units / frames
        for name, item in details.items():
            stats[name]["loss"] += item["loss"] * units / frames
            stats[name]["count"] += item["count"]
    for name in heads.modules_used:
        torch.nn.utils.clip_grad_norm_(heads.part(name).parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {"loss": total, "frame_count": frames, "heads": stats}

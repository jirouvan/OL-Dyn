"""Four-frame inference from frozen, predicted segmentation and geometry."""

from collections import deque
from operator import index

import numpy as np
import torch

from .geometry import project_visible, register, tilt_degrees
from .networks import rays_from_K
from .support import fit_surfaces
from .tracking import correspondences, track


def _inputs(frame, need_features):
    rgb = np.asarray(frame["rgb"])
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("rgb must be an H x W x 3 uint8 RGB array")
    grid = rgb.shape[:2]
    if min(grid) == 0:
        raise ValueError("Empty image grid")

    def read(key, shape, dtype):
        a = np.array(frame[key], dtype=dtype, copy=True, order="C")
        if a.shape != shape:
            raise ValueError(f"{key} must have shape {shape}")
        return a

    if not np.isin(frame["semantic"], np.arange(5)).all():
        raise ValueError("Expected predicted semantic classes 0 through 4")
    p = {
        "timestamp_s": float(frame["timestamp_s"]),
        "K": read("K", (3, 3), np.float64),
        "g_input_C": read("g_input_C", (3,), np.float64),
        "semantic": read("semantic", grid, np.uint8),
        "seg_score": read("seg_score", grid, np.float32),
        "points_C": read("points_C", (*grid, 3), np.float32),
        "geometry_valid": read("geometry_valid", grid, bool),
        "confidence": read("confidence", grid, np.float32),
    }
    if not np.isfinite(p["timestamp_s"]):
        raise ValueError("timestamp_s must be finite")
    k = p["K"]
    if (not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1]) or np.linalg.matrix_rank(k) != 3):
        raise ValueError("Expected nonsingular camera intrinsics in pixel units")
    points = p["points_C"]
    p["geometry_valid"] &= np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
    p["confidence"][~p["geometry_valid"]] = 0
    for key in ("seg_score", "confidence"):
        if not ((0 <= p[key]) & (p[key] <= 1)).all():
            raise ValueError(f"{key} must contain finite scores in [0, 1]")
    features = []
    if need_features:
        for i, channels in enumerate((64, 128, 320, 512)):
            f = np.asarray(frame[f"feature_{i}"], dtype=np.float32)
            if f.ndim != 3 or f.shape[0] != channels or min(f.shape) < 1 or not np.isfinite(f).all():
                raise ValueError(f"feature_{i} must be a finite {channels} x h x w feature map")
            features.append(np.ascontiguousarray(f))
    return rgb, p, features


def _rotate(current, head, features, device):
    def tensor(array):
        return torch.as_tensor(array, device=device, dtype=torch.float32).unsqueeze(0)

    rays = rays_from_K(tensor(current["K"]), *current["gray"].shape)
    n = tensor(current["local_normal"]).permute(0, 3, 1, 2)
    valid = torch.as_tensor(current["local_valid"], device=device)[None]
    rotated = head([tensor(f) for f in features], n, rays,
                   tensor(current["residual"])[:, None], valid)
    result = rotated[0].permute(1, 2, 0).cpu().numpy()
    result[~current["local_valid"]] = 0
    current["local_normal"] = result


def _source_tokens(history, ready, need_tokens, seed):
    """Align each past track directly to the current frame.

    Accumulate signed normals for the baseline and eligibility checks. For SBA,
    normalize scatter and quality separately inside each (frame, pixel) group.
    The leading source axis runs from lag 0 (current) through lag 3.
    """
    current = history[-1]
    grid = current["gray"].shape
    anchor = current["local_normal"]
    total = anchor.astype(np.float64)
    has_vote = current["local_valid"].copy()
    tokens = {}
    if need_tokens:
        scatter = np.zeros((4, *grid, 6), np.float16)
        quality = np.zeros((4, *grid, 4), np.float16)
        available = np.zeros((4, *grid), bool)
        tokens = dict(source_scatter=scatter, source_quality=quality, source_valid=available)

    active = current["instances"][current["geometry_valid"]]
    ids = np.unique(active[active > 0])
    for lag in range(len(history) - 1, -1, -1):
        source = history[-1 - lag]
        if (lag and not ready) or (lag == 0 and not need_tokens):
            continue
        if need_tokens:
            counts = np.zeros(grid, np.float32)
            sums = np.zeros((*grid, 6), np.float32)
            cues = np.zeros((*grid, 4), np.float32)
        for identity in ids:
            keep = (source["instances"] == identity) & source["geometry_valid"] & source["local_valid"]
            if not keep.any():
                continue
            if lag:
                fit = register(correspondences(source, current, identity), seed)
                if fit is None:
                    continue
                rotation, translation, inlier_ratio = fit
            else:
                rotation, translation, inlier_ratio = np.eye(3), np.zeros(3), 1.0
            points = source["points_C"][keep] @ rotation.T + translation
            which, at, gap = project_visible(points, current, identity)
            if not len(which):
                continue
            normals = source["local_normal"][keep][which] @ rotation.T
            if lag:
                flip = (normals * anchor[at]).sum(axis=1) < 0
                normals[flip] *= -1
                np.add.at(total, at, normals)
                has_vote[at] = True
            if need_tokens:
                x, y, z = normals.T
                outer = np.column_stack((x*x, y*y, z*z, x*y, x*z, y*z))
                residual = source["residual"][keep][which]
                features = np.column_stack((
                    np.full(len(which), lag / 3), np.clip(residual / 0.01, 0, 10),
                    np.full(len(which), inlier_ratio), np.clip(gap, 0, 1)
                ))
                np.add.at(sums, at, outer)
                np.add.at(cues, at, features)
                np.add.at(counts, at, 1)
        if need_tokens:
            visible = counts > 0
            available[lag] = visible
            scatter[lag, visible] = sums[visible] / counts[visible, None]
            quality[lag, visible] = cues[visible] / counts[visible, None]

    lengths = np.linalg.norm(total, axis=-1)
    valid = has_vote & (lengths > 1e-8) & ready
    normals = np.zeros_like(anchor)
    normals[valid] = total[valid] / lengths[valid, None]
    return normals, valid, tokens


def _attention(tokens, valid, head, device, chunk_size):
    """Evaluate only queries with a valid baseline fit and a visible source."""
    available = tokens["source_valid"]
    valid = valid & available.any(axis=0)
    normals = np.zeros((*valid.shape, 3), np.float32)
    queries = np.argwhere(valid)
    for start in range(0, len(queries), chunk_size):
        y, x = queries[start:start + chunk_size].T

        def inputs(key, dtype):
            values = tokens[key][:, y, x].swapaxes(0, 1)
            return torch.as_tensor(values, dtype=dtype, device=device)[None]

        direction = head(inputs("source_scatter", torch.float32),
                         inputs("source_quality", torch.float32),
                         inputs("source_valid", torch.bool))
        normals[y, x] = direction[0].cpu().numpy()
    return normals, valid


class SurfacePipeline:
    """Estimate per-pixel tilt from predicted arrays on a shared image grid.

    Call reset() before every sequence and step() once per exposure in order.
    The baseline uses sign-aligned normal fusion. Passing a NetworkBundle
    activates its local support (M2), rotation (M3) and attention (M5) heads.
    Only learned operations use the selected torch device. No weights or
    pretrained backbones are downloaded or implicitly loaded.
    """

    def __init__(self, heads=None, *, device="cpu", chunk_size=4096, seed=17):
        self.device = torch.device(device)
        self.chunk_size = index(chunk_size)
        self.seed = index(seed)
        if self.chunk_size < 1 or self.seed < 0:
            raise ValueError("chunk_size must be positive and seed nonnegative")
        self.heads = {}
        if heads is not None:
            heads.to(self.device).eval()
            self.heads = {name: heads.part(name) for name in heads.modules_used}
        self.reset()

    def reset(self):
        self.history = deque(maxlen=4)
        self.next_id = 1

    @torch.inference_mode()
    def step(self, frame, *, return_training=False):
        """Process one frame. The first three outputs contain no valid tilts.

        Inputs are rgb, K, timestamp_s, g_input_C, semantic, seg_score, points_C,
        geometry_valid and confidence, plus feature_0 through feature_3 for TPR.
        The baseline can also export its frozen inputs for training the heads.
        """
        if return_training and self.heads:
            raise ValueError("Use SurfacePipeline() without heads to export training inputs")
        rgb, p, features = _inputs(frame, "M3" in self.heads)
        prev = self.history[-1] if self.history else None
        if prev is not None:
            if p["timestamp_s"] <= prev["timestamp_s"]:
                raise ValueError("Timestamps must strictly increase. Reset before a new sequence.")
            if p["semantic"].shape != prev["semantic"].shape:
                raise ValueError("Image dimensions changed within a sequence")
        p["gray"], p["instances"], next_id = track(
            rgb, p["semantic"], p["seg_score"], prev, self.next_id
        )
        p["local_normal"], p["local_valid"], p["residual"] = fit_surfaces(
            p, self.heads.get("M2"), self.device, self.chunk_size
        )
        if "M3" in self.heads:
            _rotate(p, self.heads["M3"], features, self.device)

        window = [*list(self.history)[-3:], p]
        ready = len(window) == 4
        use_attention = ready and "M5" in self.heads
        normals, valid, tokens = _source_tokens(window, ready, use_attention or return_training, self.seed)
        if use_attention:
            normals, valid = _attention(tokens, valid, self.heads["M5"], self.device, self.chunk_size)
        theta, valid = tilt_degrees(normals, p["g_input_C"], valid)
        normals[~valid] = 0
        score = np.clip(p["seg_score"] * p["confidence"] * np.exp(-p["residual"] / 0.01), 0, 1)
        score[~valid] = 0
        out = dict(semantic=p["semantic"].copy(), instances=p["instances"].copy(),
                   normal_C=normals, theta_deg=theta, valid=valid, score=score)
        if return_training:
            for key in ("geometry_valid", "points_C", "confidence", "seg_score",
                        "local_normal", "local_valid", "residual"):
                out[key] = p[key].copy()
            out.update(tokens, baseline_valid=valid, baseline_normal=normals,
                       baseline_theta=theta, baseline_score=score if ready else out["seg_score"])
        self.history.append(p)
        self.next_id = next_id
        return out

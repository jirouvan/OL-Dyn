"""Optional single-frame RGB + intrinsics frontend for SurfacePipeline."""

import os
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import numpy as np


_LABELS = dict(enumerate(("background", "roof", "vehicle_roof", "hood", "deck")))
_CHANNELS = (64, 128, 320, 512)
_BUILD_LOCK = Lock()


@contextmanager
def _dinov2_source(torch):
    """Optionally build the encoder from a pinned local DINOv2 checkout."""
    source = os.getenv("OLDYN_DINOV2_SOURCE")
    if not source:
        yield
        return
    from unittest.mock import patch

    root = Path(source).expanduser().resolve()
    if not (root / "hubconf.py").is_file():
        raise ValueError("OLDYN_DINOV2_SOURCE must point to a DINOv2 checkout")
    load = torch.hub.load

    def local_load(repo_or_dir, model, *args, **kwargs):
        if str(repo_or_dir).split(":")[0] == "facebookresearch/dinov2":
            # The full MapAnything checkpoint already contains the encoder.
            kwargs.update(source="local", pretrained=False)
            kwargs.pop("force_reload", None)
            repo_or_dir = str(root)
        return load(repo_or_dir, model, *args, **kwargs)

    with patch.object(torch.hub, "load", local_load):
        yield


def _restore_geometry(prediction, K_net, K, grid):
    """Sample axial depth on the original pixel grid and unproject its rays."""
    import cv2

    def plane(key):
        value = prediction[key][0].detach().float().cpu().numpy()
        return value.squeeze(-1) if value.ndim == 3 else value

    y, x = np.indices(grid, dtype=np.float64)
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    uv = pixels @ (K_net @ np.linalg.inv(K)).T
    mx, my = (uv[..., :2] / uv[..., 2:]).astype(np.float32).transpose(2, 0, 1)

    def sample(image, mode=cv2.INTER_LINEAR):
        return cv2.remap(image, mx, my, mode, borderMode=cv2.BORDER_CONSTANT)

    z = sample(plane("depth_z"))
    mask = plane("mask").astype(bool)
    valid = sample(mask.astype(np.uint8), cv2.INTER_NEAREST).astype(bool)
    # Every pixel contributing to a bilinear sample must pass the network mask.
    valid &= sample(mask.astype(np.float32)) >= 1 - 1e-6
    valid &= np.isfinite(z) & (z > 0)
    rays = np.linalg.solve(K, pixels.reshape(-1, 3).T).T.reshape(*grid, 3)
    points = np.zeros((*grid, 3), dtype=np.float32)
    points[valid] = rays[valid] * z[valid, None]
    valid &= np.isfinite(points).all(axis=-1)
    points[~valid] = 0
    conf = np.nan_to_num(sample(plane("conf")), nan=0.0, posinf=0.0, neginf=0.0)
    conf = np.maximum(conf, 0)
    return points, valid, conf / (1 + conf)


class FrozenFrontend:
    """Use local SegFormer-B2 and MapAnything checkpoint directories.

    SegFormer needs a task-trained five-class head and its image processor.
    MapAnything uses the full facebook/map-anything-apache checkpoint. Its
    encoder may request DINOv2 code through Torch Hub at construction. Set
    OLDYN_DINOV2_SOURCE to a trusted local checkout for offline construction.
    """

    def __init__(self, segformer, mapanything, *, device="cpu"):
        seg_dir = Path(segformer).expanduser().resolve()
        map_dir = Path(mapanything).expanduser().resolve()
        for path in (seg_dir, map_dir):
            if not path.is_dir():
                raise FileNotFoundError(f"Expected a local checkpoint directory: {path}")
        import torch
        from mapanything.models import MapAnything
        from mapanything.utils.image import preprocess_inputs
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

        self.device = torch.device(device)
        self.preprocess = preprocess_inputs
        self.processor = AutoImageProcessor.from_pretrained(
            str(seg_dir), local_files_only=True, use_fast=False,
            do_reduce_labels=False, ignore_index=255,
        )
        self.segmenter = SegformerForSemanticSegmentation.from_pretrained(
            str(seg_dir), local_files_only=True, semantic_loss_ignore_index=255,
        )
        cfg = self.segmenter.config
        if (cfg.num_labels != 5 or {int(i): name for i, name in cfg.id2label.items()} != _LABELS
                or tuple(cfg.hidden_sizes) != _CHANNELS or tuple(cfg.depths) != (3, 4, 6, 3)):
            raise ValueError(f"Expected a SegFormer-B2 checkpoint with id2label={_LABELS}")
        self.segmenter.to(self.device).requires_grad_(False).eval()
        with _BUILD_LOCK, _dinov2_source(torch):
            self.geometry = MapAnything.from_pretrained(str(map_dir), local_files_only=True)
        self.geometry.to(self.device).requires_grad_(False).eval()

    def __call__(self, rgb, K, g_input_C, timestamp_s):
        """Process one uint8 RGB image. Return NumPy arrays and a timestamp.

        K is the original 3 x 3 pixel calibration. Gravity in camera coordinates
        and the timestamp pass through to the pipeline. Only the current RGB
        image and K enter the models. Tracking filters small components later.
        """
        import torch
        from torch.nn.functional import interpolate

        rgb = np.asarray(rgb)
        K = np.asarray(K, dtype=np.float64)
        gravity = np.asarray(g_input_C, dtype=np.float64)
        timestamp_s = float(timestamp_s)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size or rgb.dtype != np.uint8:
            raise ValueError("Expected an H x W x 3 uint8 RGB image")
        if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
                or not np.allclose(K[2], (0, 0, 1)) or not np.isclose(K[1, 0], 0)):
            raise ValueError("Expected calibrated pinhole intrinsics in pixel units")
        if gravity.shape != (3,) or not np.isfinite(timestamp_s):
            raise ValueError("Expected camera-frame gravity [3] and a finite timestamp")
        grid = rgb.shape[:2]
        with torch.inference_mode():
            inputs = self.processor(images=[rgb], do_resize=False, return_tensors="pt")
            output = self.segmenter(pixel_values=inputs["pixel_values"].to(self.device),
                                    output_hidden_states=True, return_dict=True)
            logits = interpolate(output.logits, size=grid, mode="bilinear", align_corners=False)
            score, labels = logits.float().softmax(dim=1).max(dim=1)
            features = {}
            for i, (feature, channels) in enumerate(zip(output.hidden_states, _CHANNELS, strict=True)):
                if feature.ndim != 4 or feature.shape[:2] != (1, channels):
                    raise ValueError(f"Unexpected shape for SegFormer stage {i}")
                features[f"feature_{i}"] = feature[0].float().cpu().contiguous().numpy()

            views = self.preprocess([{"img": rgb.copy(), "intrinsics": K.astype(np.float32)}])
            K_net = views[0]["intrinsics"][0].cpu().numpy().copy()
            prediction = self.geometry.infer(
                views, memory_efficient_inference=True, minibatch_size=1,
                use_amp=self.device.type == "cuda", amp_dtype="bf16",
                apply_mask=True, mask_edges=True, apply_confidence_mask=False,
                use_multiview_confidence=False, ignore_calibration_inputs=False,
                ignore_depth_inputs=True, ignore_pose_inputs=True,
            )[0]
            points, valid, confidence = _restore_geometry(prediction, K_net, K, grid)
        return {
            "rgb": rgb, "K": K, "g_input_C": gravity, "timestamp_s": timestamp_s,
            "semantic": labels[0].cpu().numpy().astype(np.uint8),
            "seg_score": score[0].cpu().numpy(),
            "points_C": points, "geometry_valid": valid, "confidence": confidence,
            **features,
        }

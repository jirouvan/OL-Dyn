"""Run a synthetic plane check or process a directory of predicted frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .metrics import TiltMetrics
from .networks import NetworkBundle
from .pipeline import SurfacePipeline


def plane_sequence():
    """Four translated views of a plane at 12 degrees to gravity.

    The arrays stand in for frozen predictors. These are analytic inputs for
    checking the geometry and wiring, not samples from the benchmark.
    """
    h, w = 48, 64
    f = 100.0
    k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    y, x = np.indices((h, w))
    rays = np.stack((x, y, np.ones_like(x)), -1) @ np.linalg.inv(k).T
    points = (2.0 * rays).astype(np.float32)
    angle = np.deg2rad(12)
    gravity = np.array([0, np.sin(angle), np.cos(angle)])
    rng = np.random.default_rng(17)
    texture = rng.integers(0, 256, (h, w + 3, 3), dtype=np.uint8)
    for i in range(4):
        frame = dict(rgb=texture[:, i:i+w].copy(), K=k, timestamp_s=i / 8,
                     g_input_C=gravity, semantic=np.ones((h, w), np.uint8),
                     seg_score=np.ones((h, w), np.float32), points_C=points,
                     geometry_valid=np.ones((h, w), bool), confidence=np.ones((h, w), np.float32))
        for j, channels in enumerate((64, 128, 320, 512)):
            stride = 4 << j
            shape = (channels, (h + stride - 1) // stride, (w + stride - 1) // stride)
            frame[f"feature_{j}"] = rng.standard_normal(shape, dtype=np.float32)
        yield frame


def demo(device="cpu"):
    """Check the full path at initialization, including the three warm-up frames."""
    torch.set_num_threads(1)
    heads = NetworkBundle(["M2", "M3", "M5"])
    pipe = SurfacePipeline(heads, device=device, chunk_size=512)
    metrics = TiltMetrics()
    for i, frame in enumerate(plane_sequence()):
        prediction = pipe.step(frame)
        ref = dict(semantic=np.ones((48, 64), np.uint8), valid=np.ones((48, 64), bool),
                   theta_deg=np.full((48, 64), 12.0))
        metrics.update(ref, prediction, family_id="plane", frame_index=i)
        if i < 3 and prediction["valid"].any():
            raise RuntimeError("Unexpected tilt during warm-up")
    report = metrics.compute()
    if report["coverage"] != 1 or report["mae_deg"] > 0.02:
        raise RuntimeError(f"Synthetic plane check failed: {report}")
    return {"example": "synthetic plane", "trainable_parameters": sum(p.numel() for p in heads.parameters()),
            "valid_pixels": report["paired_pixels"], "expected_deg": 12,
            "mean_tilt_deg": float(prediction["theta_deg"].mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="One sequence of NPZ files in filename order")
    parser.add_argument("--output", type=Path, help="New directory for per-frame predictions")
    parser.add_argument("--weights", type=Path, help="Full three-head safetensors checkpoint")
    parser.add_argument("--device", default="cpu", help="PyTorch device for the learned heads")
    args = parser.parse_args()
    if args.inputs is None and args.output is None and args.weights is None:
        print(json.dumps(demo(args.device), indent=2))
        return
    if args.inputs is None or args.output is None:
        parser.error("Supply both --inputs and --output for a sequence")
    files = sorted(args.inputs.glob("*.npz"))
    if len(files) < 4:
        parser.error("Expected at least four frames")
    heads = None
    if args.weights:
        heads = NetworkBundle(["M2", "M3", "M5"])
        heads.load_state_dict(load_file(str(args.weights)), strict=True)
    pipe = SurfacePipeline(heads, device=args.device, chunk_size=512)
    args.output.mkdir(parents=True, exist_ok=False)
    for path in files:
        with np.load(path, allow_pickle=False) as frame:
            output = pipe.step(frame)
        np.savez_compressed(args.output / path.name, **output)
    print(f"Saved {len(files)} predictions to {args.output} (first three are warm-up).")


if __name__ == "__main__":
    main()

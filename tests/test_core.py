"""Exercise the public interfaces using only generated observations."""

import numpy as np
import pytest
import torch

from oldyn.__main__ import demo, plane_sequence
from oldyn.networks import NetworkBundle
from oldyn.pipeline import SurfacePipeline
from oldyn.training import collate, make_optimizer, make_sample, train_step


def test_four_frame_inference():
    report = demo()
    assert report["trainable_parameters"] == 191_044
    assert report["valid_pixels"] == 48 * 64
    assert report["mean_tilt_deg"] == pytest.approx(12, abs=0.02)


def test_training_and_reset():
    torch.set_num_threads(1)
    pipe = SurfacePipeline()
    heads = NetworkBundle(["M2", "M3", "M5"])
    assert [sum(p.numel() for p in heads.part(k).parameters())
            for k in heads.modules_used] == [13_185, 170_274, 7_585]
    rows = []
    for i, frame in enumerate(plane_sequence()):
        baseline = pipe.step(frame, return_training=True)
        # Slightly perturb the supervision to exercise a nonzero rotation update.
        target = np.broadcast_to(np.array([0, 0.1, 1], np.float32), (48, 64, 3))
        label = dict(normal_C=target, valid=np.ones((48, 64), dtype=bool))
        row = make_sample(heads.modules_used, frame, baseline, label, i)
        assert len(row["M5"]["target"]) == (256 if i == 3 else 0)
        rows.append(row)
    assert baseline["source_valid"].any(axis=(1, 2)).all()
    before = [p.detach().clone() for p in heads.part("M3").parameters()]
    stats = train_step(heads, make_optimizer(heads), collate(heads.modules_used, rows))
    assert np.isfinite(stats["loss"]) and stats["loss"] > 0
    assert any(not torch.equal(p, q) for p, q in zip(before, heads.part("M3").parameters()))
    assert all(torch.isfinite(p).all() for p in heads.parameters())
    with pytest.raises(ValueError, match="imestamp"):
        pipe.step(frame)
    pipe.reset()
    assert not pipe.step(frame)["valid"].any()

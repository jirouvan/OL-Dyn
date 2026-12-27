"""OpenLanding-Dyn local tilt metrics (paper, Eqs. 12 and 13).

Pass a mapping of H x W NumPy arrays for each reference and prediction:
semantic (integer class), theta_deg (tilt in degrees) and valid (binary
mask). A dataset NPZ may use semantic_map for the reference class.
Pass None for an absent prediction, keeping its reference.

Example for a stream of frames in sequence order::

    scores = TiltMetrics()
    for family_id, frame_index, reference, prediction in frames:
        scores.update(reference, prediction, family_id=family_id, frame_index=frame_index)
    result = scores.compute()

Use the recorded scene family and the zero-based frame index within each
sequence. Submit every reference frame exactly once. Rates are fractions
in [0, 1]. Multiply them by 100 for percentages. Undefined values are None.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


Frame = Mapping[str, np.ndarray]


def _mask(value, shape, name):
    mask = np.asarray(value)
    if (mask.shape != shape or mask.dtype.kind not in "biuf"
            or not np.isin(mask, (0, 1)).all()):
        raise ValueError(f"{name} must be a binary mask of shape {shape}")
    return mask.astype(bool, copy=False)


def _arrays(frame: Frame, *, reference: bool):
    role = "reference" if reference else "prediction"
    key = "semantic_map" if reference and "semantic" not in frame else "semantic"
    semantic = np.asarray(frame[key])
    if semantic.ndim != 2 or not semantic.size or semantic.dtype.kind not in "iu":
        raise ValueError(f"{role} classes must form a nonempty H x W integer array")
    labels = (0, 1, 2, 3, 4, 255) if reference else (-1, 0, 1, 2, 3, 4, 255)
    if not np.isin(semantic, labels).all():
        raise ValueError(f"unsupported {role} class")
    theta = np.asarray(frame["theta_deg"])
    if theta.shape != semantic.shape or theta.dtype.kind not in "iuf":
        raise ValueError(f"{role} theta_deg must be numeric and match the class map")
    valid = _mask(frame["valid"], semantic.shape, f"{role} valid")
    theta = theta.astype(np.float64, copy=False)
    in_range = np.isfinite(theta) & (theta >= 0) & (theta <= 90)
    if reference:
        if "semantic_valid" in frame:
            known = _mask(frame["semantic_valid"], semantic.shape, "semantic_valid")
            if not np.array_equal(known, semantic != 255):
                raise ValueError("semantic_valid must mark all classes except 255")
        foreground = (semantic >= 1) & (semantic <= 4)
        if np.any(valid & ~(foreground & in_range)):
            raise ValueError("valid reference tilts require foreground and finite angles in [0, 90]")
    return semantic, theta, valid & in_range


@dataclass
class _Counts:
    reference: int = 0
    paired: int = 0
    success: int = 0
    error_deg: float = 0.0

    def add(self, counts: _Counts) -> None:
        self.reference += counts.reference
        self.paired += counts.paired
        self.success += counts.success
        self.error_deg += counts.error_deg

    def report(self) -> dict:
        return {
            "reference_pixels": self.reference,
            "paired_pixels": self.paired,
            "success_pixels": self.success,
            "absolute_error_sum_deg": self.error_deg,
            "success_at_5": self.success / self.reference if self.reference else None,
            "coverage": self.paired / self.reference if self.reference else None,
            "mae_deg": self.error_deg / self.paired if self.paired else None,
        }


def _frame_counts(reference: Frame, prediction: Frame | None) -> _Counts:
    classes, angles, eligible = _arrays(reference, reference=True)
    counts = _Counts(reference=int(eligible.sum()))
    if prediction is None:
        return counts
    labels, estimates, available = _arrays(prediction, reference=False)
    if labels.shape != classes.shape:
        raise ValueError("prediction and reference must use the same pixel grid")
    paired = eligible & available & (labels == classes)
    errors = np.abs(estimates[paired] - angles[paired])
    counts.paired = int(errors.size)
    counts.success = int((errors <= 5.0).sum())
    counts.error_deg = float(errors.sum(dtype=np.float64))
    return counts


def score_frame(reference: Frame, prediction: Frame | None) -> dict:
    """Score a single post-warm-up frame, including counts for aggregation.

    Eligible reference pixels have a valid local fit on classes 1 to 4.
    Coverage and MAE use valid, finite, class-correct estimates in [0, 90].
    Success requires an absolute error of at most 5 degrees. Class errors,
    missing predictions and invalid tilts stay in the success denominator.
    """
    return _frame_counts(reference, prediction).report()


class TiltMetrics:
    """Accumulate frame counts with equal scene-family weights for Success@5°."""

    def __init__(self) -> None:
        self._families: dict[str, _Counts] = {}
        self._total = _Counts()
        self._scored_frames = 0
        self._warmup_frames = 0
        self._missing_frames = 0

    def update(self, reference: Frame, prediction: Frame | None, *,
               family_id: str, frame_index: int) -> None:
        """Add one frame. Indices 0, 1 and 2 in every sequence are warm-up."""
        if not isinstance(family_id, str) or not family_id.strip():
            raise ValueError("family_id must be a nonempty scene family name")
        if (isinstance(frame_index, bool) or not isinstance(frame_index, (int, np.integer))
                or frame_index < 0):
            raise ValueError("frame_index must be a nonnegative integer")
        if frame_index < 3:
            self._warmup_frames += 1
            return
        counts = _frame_counts(reference, prediction)
        self._families.setdefault(family_id, _Counts()).add(counts)
        self._total.add(counts)
        self._scored_frames += 1
        self._missing_frames += int(prediction is None)

    def compute(self) -> dict:
        """Return a snapshot. Pool pixels within families before averaging.

        Families with zero eligible reference pixels have undefined success
        and are listed in by_family but excluded from the family mean. The
        secondary pooled success, coverage and MAE pool pixels across families.
        """
        result = self._total.report()
        result["pooled_success_at_5"] = result["success_at_5"]
        ratios = [Fraction(c.success, c.reference) for c in self._families.values()
                  if c.reference]
        result["success_at_5"] = float(sum(ratios) / len(ratios)) if ratios else None
        result["by_family"] = {k: c.report() for k, c in sorted(self._families.items())}
        result["scored_frames"] = self._scored_frames
        result["warmup_frames"] = self._warmup_frames
        result["missing_predictions"] = self._missing_frames
        return result

"""Causal semantic components, surface association and natural correspondences."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def track(rgb, semantic, score, previous, next_id):
    """Propagate IDs between consecutive frames using backward flow and mask IoU."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    current = []
    for label in range(1, 5):
        n, index, stats, _ = cv2.connectedComponentsWithStats(
            (semantic == label).astype(np.uint8), connectivity=8
        )
        for i in range(1, n):
            mask = index == i
            if stats[i, cv2.CC_STAT_AREA] < 16:
                semantic[mask] = 0
                score[mask] = 0
            else:
                current.append((label, mask))

    assigned = {}
    if previous is not None and current:
        old_ids = previous["instances"]
        ids = np.unique(old_ids[old_ids > 0])
        if len(ids):
            flow = cv2.calcOpticalFlowFarneback(
                gray, previous["gray"], None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            yy, xx = np.indices(gray.shape, dtype=np.float32)
            similarity = np.zeros((len(ids), len(current)), np.float64)
            for i, identity in enumerate(ids):
                mask = old_ids == identity
                old_label = previous["semantic"][mask][0]
                warped = cv2.remap(mask.astype(np.uint8), xx + flow[..., 0],
                                   yy + flow[..., 1], cv2.INTER_NEAREST).astype(bool)
                for j, (label, region) in enumerate(current):
                    if old_label == label:
                        similarity[i, j] = (warped & region).sum() / (warped | region).sum()
            rows, cols = linear_sum_assignment(1 - similarity)
            assigned = {j: ids[i] for i, j in zip(rows, cols) if similarity[i, j] >= 0.2}

    instances = np.zeros_like(semantic, dtype=np.int32)
    for j, (_, mask) in enumerate(current):
        if j not in assigned:
            assigned[j] = next_id
            next_id += 1
        instances[mask] = assigned[j]
    return gray, instances, next_id


def correspondences(source, current, identity):
    """Track Shi--Tomasi corners and lift both endpoints using predicted points."""
    a, b = source["gray"], current["gray"]
    roi = (source["instances"] == identity) & source["geometry_valid"]
    corners = cv2.goodFeaturesToTrack(a, 1000, 0.01, 3, mask=roi.astype(np.uint8) * 255)
    if corners is None:
        return None
    opts = dict(winSize=(21, 21), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    target, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, corners, None, **opts)
    if target is None:
        return None
    back, reverse_ok, _ = cv2.calcOpticalFlowPyrLK(b, a, target, None, **opts)
    if back is None:
        return None
    keep = (ok & reverse_ok).ravel().astype(bool)
    keep &= np.linalg.norm(back[:, 0] - corners[:, 0], axis=1) <= 1
    keep &= np.isfinite(target[:, 0]).all(axis=1)
    sx, sy = np.rint(corners[keep, 0]).astype(int).T
    x, y = np.rint(target[keep, 0]).astype(int).T
    h, w = b.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x[inside], y[inside]
    good = current["geometry_valid"][y, x] & (current["instances"][y, x] == identity)
    return (source["points_C"][sy[inside][good], sx[inside][good]],
            current["points_C"][y[good], x[good]])

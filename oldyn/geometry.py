"""SE(3) registration, reprojection and unoriented tilt in camera coordinates."""

import numpy as np


def _kabsch(src, dst):
    """Least-squares rigid fit. Allow coplanar points but reject collinear sets."""
    weights = np.full((len(src), 1), 1.0 / len(src))
    a, b = (np.sum(x * weights, axis=0) for x in (src, dst))
    p, q = src - a, dst - b
    try:
        for cloud in (p, q):
            s = np.linalg.svd(cloud * np.sqrt(weights), compute_uv=False)
            if s[1] <= max(1e-8, s[0] * 1e-6):
                return None
        u, _, vt = np.linalg.svd((p * weights).T @ q)
    except np.linalg.LinAlgError:
        return None
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1, 1, sign]) @ u.T
    return rotation, b - rotation @ a


def register(pairs, seed=17):
    """Three-point RANSAC with a 2 cm inlier test, followed by rigid refinement."""
    if pairs is None or len(pairs[0]) < 30:
        return None
    src, dst = (points.astype(np.float64) for points in pairs)
    rng = np.random.default_rng(seed)
    indices = np.arange(len(src))
    best, best_mask = (-1, -np.inf), None

    def errors(transform):
        rotation, translation = transform
        return np.linalg.norm(src @ rotation.T + translation - dst, axis=1)

    for _ in range(512):
        chosen = rng.choice(indices, size=3, replace=False)
        fit = _kabsch(src[chosen], dst[chosen])
        if fit is None:
            continue
        distance = errors(fit)
        mask = distance <= 0.02
        count = mask.sum()
        if count < 30:
            continue
        key = count, -distance[mask].mean()
        if key > best:
            best, best_mask = key, mask
    if best_mask is None:
        return None
    # Recompute the inlier set up to four times, then report the final fit.
    for step in range(5):
        fit = _kabsch(src[best_mask], dst[best_mask])
        if fit is None:
            return None
        mask = errors(fit) <= 0.02
        if mask.sum() < 30:
            return None
        if step == 4 or np.array_equal(mask, best_mask):
            return (*fit, mask.mean())
        best_mask = mask


def project_visible(points, current, identity):
    """Return source indices and target pixels passing all visibility tests."""
    h, w = current["gray"].shape
    idx = np.flatnonzero(np.isfinite(points).all(axis=1) & (points[:, 2] > 0))
    uv = points[idx] @ current["K"].T
    x, y = np.rint(uv[:, :2] / uv[:, 2:]).T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    idx, x, y = idx[inside], x[inside].astype(int), y[inside].astype(int)
    z = current["points_C"][y, x, 2]
    gap = np.abs(points[idx, 2] - z)
    good = current["geometry_valid"][y, x] & (current["instances"][y, x] == identity)
    good &= gap <= np.maximum(0.03, 0.03 * z)
    return idx[good], (y[good], x[good]), gap[good]


def tilt_degrees(normals, gravity, valid):
    """Tilt is invariant to normal reversal. Invalid angles use zero and a mask."""
    n = normals.astype(np.float64)
    g = np.asarray(gravity, np.float64)
    length = np.linalg.norm(n, axis=-1)
    scale = np.linalg.norm(g)
    mask = valid & np.isfinite(length) & (length > 0) & np.isfinite(scale) & (scale > 0)
    theta = np.zeros(mask.shape, np.float32)
    if mask.any():
        dots = (n[mask] / length[mask, None]) @ (g / scale)
        theta[mask] = np.degrees(np.arccos(np.clip(np.abs(dots), 0, 1)))
    return theta, mask

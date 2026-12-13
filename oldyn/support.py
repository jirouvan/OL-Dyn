"""Same-surface plane fitting and the density-balanced local support graph."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from .networks import weighted_planes


RADIUS_M = 0.05
DENSITY_RADIUS_M = 0.01
MIN_POINTS = 6


def support_context(pack):
    """Build a separate 3D tree for each predicted track in the current image."""
    context = {}
    valid = pack["geometry_valid"] & (pack["instances"] > 0)
    for identity in np.unique(pack["instances"][valid]):
        y, x = np.nonzero(valid & (pack["instances"] == identity))
        points = pack["points_C"][y, x].astype(np.float64)
        tree = cKDTree(points)
        count = tree.query_ball_point(points, DENSITY_RADIUS_M, return_length=True)
        context[int(identity)] = y, x, points, tree, count.astype(np.float32)
    return context


def _batches(points, tree, chunk_size):
    # Bound the temporary edge array without discarding neighbors in dense patches.
    sizes = tree.query_ball_point(points, RADIUS_M, return_length=True)
    ends = np.cumsum(sizes)
    first = 0
    while first < len(points):
        offset = ends[first] - sizes[first]
        stop = np.searchsorted(ends, offset + 262144, side="right")
        last = max(first + 1, min(first + chunk_size, stop))
        yield slice(first, last)
        first = last


def _neighbors(tree, points):
    rows = tree.query_ball_point(points, RADIUS_M, return_sorted=True)
    counts = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
    index = np.repeat(np.arange(len(points), dtype=np.int64), counts)
    return counts, index, np.concatenate(rows).astype(np.int64, copy=False)


def _initial_fit(points, weights, tree, query):
    """Weighted TLS in double precision. Each query is a member of its support."""
    counts, index, ids = _neighbors(tree, points[query])
    offsets = np.cumsum(counts) - counts
    p, w = points[ids], weights[ids].astype(np.float64)
    w /= np.maximum.reduceat(w, offsets)[index]
    w /= np.add.reduceat(w, offsets)[index]
    centers = np.add.reduceat(p * w[:, None], offsets, axis=0)
    d = p - centers[index]
    covariance = np.add.reduceat((w[:, None] * d)[:, :, None] * d[:, None, :], offsets, axis=0)
    values, vectors = np.linalg.eigh(covariance)
    low, mid, high = np.maximum(values, 0).T
    valid = (counts >= MIN_POINTS) & (mid > 1e-12) & (mid > 1e-8 * high)
    valid &= (mid - low) / np.maximum(mid, 1e-12) >= 0.05
    normal = vectors[:, :, 0]
    pivot = normal[np.arange(len(normal)), np.abs(normal).argmax(axis=1)]
    normal[pivot < 0] *= -1
    normal[~valid] = 0
    distance = np.sum(d * normal[index], axis=1)
    residual = np.sqrt(np.add.reduceat(w * distance**2, offsets))
    return normal, valid, residual


def _edges(pack, query_yx, group, positions):
    y, x, points, tree, counts = group
    coords = query_yx[positions]
    query = pack["points_C"][tuple(coords.T)].astype(np.float64)
    _, local, neighbor = _neighbors(tree, query)
    py, px = y[neighbor], x[neighbor]
    qy, qx = coords[local].T
    delta = (points[neighbor] - query[local]) / RADIUS_M
    ni = pack["local_normal"][qy, qx]
    nj = pack["local_normal"][py, px]
    density = counts[neighbor]
    geom = pack["confidence"][py, px]
    seg = pack["seg_score"][py, px]
    features = np.column_stack((
        delta, np.linalg.norm(delta, axis=1), np.sum(delta * ni, axis=1),
        geom, seg, np.minimum(density / 64, 4),
        np.minimum(pack["residual"][qy, qx] / 0.01, 10),
        np.abs(np.sum(ni * nj, axis=1)),
    )).astype(np.float32)
    return (features, positions[local], points[neighbor].astype(np.float32),
            np.maximum(geom * seg, 1e-6), density)


def support_edges(pack, query_yx, context=None):
    """Return edge features, query indices, XYZ, base weights and density.

    Query indices refer to the supplied (row, column) list. A single point can
    contribute different edge features to overlapping fits. Empty input gives None.
    """
    if not len(query_yx):
        return None
    query_yx = np.asarray(query_yx)
    context = support_context(pack) if context is None else context
    ids = pack["instances"][tuple(query_yx.T)]
    valid = pack["geometry_valid"][tuple(query_yx.T)]
    groups = [_edges(pack, query_yx, context[i], np.flatnonzero(valid & (ids == i)))
              for i in np.unique(ids[valid]) if i in context]
    return tuple(np.concatenate(values) for values in zip(*groups)) if groups else None


def fit_surfaces(pack, head, device, chunk_size):
    """Fit initial planes, then optionally refit them with the learned kernel."""
    shape = pack["instances"].shape
    normal = np.zeros((*shape, 3), np.float32)
    valid = np.zeros(shape, bool)
    residual = np.zeros(shape, np.float32)
    for group in support_context(pack).values():
        y, x, points, tree, _ = group
        weights = np.maximum(pack["confidence"][y, x] * pack["seg_score"][y, x], 1e-6)
        batches = list(_batches(points, tree, chunk_size))
        for batch in batches:
            at = y[batch], x[batch]
            normal[at], valid[at], residual[at] = _initial_fit(points, weights, tree, batch)

        if head is None:
            continue
        # Freeze every initial normal for this surface until all queries are scored.
        initial = dict(pack, local_normal=normal, residual=residual)
        outputs = []
        for batch in batches:
            queries = np.column_stack((y[batch], x[batch]))
            edges = _edges(initial, queries, group, np.arange(len(queries), dtype=np.int64))
            features, index, xyz, base, density = (torch.as_tensor(a, device=device) for a in edges)
            w = head(features, index, len(queries), base, density)
            fit = weighted_planes(xyz, w, index, len(queries))
            outputs.append(tuple(v.cpu().numpy() for v in fit))
        for batch, result in zip(batches, outputs):
            at = y[batch], x[batch]
            normal[at], valid[at], residual[at] = result
    return normal, valid, residual

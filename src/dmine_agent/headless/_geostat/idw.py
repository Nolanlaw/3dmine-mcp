"""Inverse-distance estimates with deterministic tie order and bounded scratch space."""

import math
from numbers import Real

import numpy as np
from scipy.spatial import cKDTree

from .anisotropy import _distances, _metric, _origin
from .search import _ball, _nearest
from .validation import _coordinates, _finite, _numeric_guard, _samples, _scale


def _weighted_mean(weights, values):
    scale = _scale(values)
    if scale == 1:
        return (values * weights).sum(axis=1) / weights.sum(axis=1)
    if values.ndim == 2:
        scale = np.abs(values).max(axis=1)
        scale[scale == 0] = 1
        values = values / scale[:, None]
    else:
        values = values / scale
    mean = (values * weights).sum(axis=1) / weights.sum(axis=1)
    return np.clip(mean, -1, 1) * scale


def _dense(points, grades, targets, power):
    # Canonical sample order avoids target-by-target sorting.
    order = np.lexsort(points.T[::-1])
    points, grades = points[order], grades[order]
    out = np.empty(len(targets))
    step = max(1, 262144 // len(points))
    for first in range(0, len(targets), step):
        d = _finite(_distances(targets[first:first + step], points), "IDW distances")
        nearest = d.min(axis=1, keepdims=True)
        hits = nearest[:, 0] == 0
        hit_indices = d[hits].argmin(axis=1)
        d[hits] = 1
        nearest[hits] = 1
        np.divide(nearest, d, out=d)
        np.power(d, power, out=d)
        result = _weighted_mean(d, grades)
        result[hits] = grades[hit_indices]
        out[first:first + step] = result
    return out


def _limited(points, grades, targets, power, neighbors):
    out = np.empty(len(targets))
    tree = cKDTree(points, compact_nodes=False, balanced_tree=False)
    d, idx, tied, boundary = _nearest(tree, targets, neighbors)
    hits = d[:, 0] == 0
    out[hits] = grades[idx[hits, 0]]
    regular = ~(hits | tied)
    # Only tied distances need secondary XYZ ordering. Interior ties are
    # resolved in one vectorized operation without a second tree traversal.
    interior = regular & (d[:, 1:] == d[:, :-1]).any(axis=1)
    if interior.any():
        subset = idx[interior]
        x, y, z = np.moveaxis(points[subset], -1, 0)
        order = np.lexsort((z, y, x, d[interior]), axis=1)
        idx[interior] = np.take_along_axis(subset, order, axis=1)
    if regular.all():
        return _weighted_mean((d[:, :1] / d) ** power, grades[idx])
    if regular.any():
        distances = d[regular]
        out[regular] = _weighted_mean((distances[:, :1] / distances) ** power, grades[idx[regular]])
    for i in np.flatnonzero(tied & ~hits):
        chosen, distances = _ball(tree, targets[i], boundary[i])
        x, y, z = points[chosen].T
        order = np.lexsort((z, y, x, distances))
        weights = (distances.min() / distances[order]) ** power
        out[i] = _weighted_mean(weights[None, :], grades[chosen[order]])[0]
    return out


@_numeric_guard
def idw_kernel(points, grades, targets, power, neighbors, anisotropy, *, sentinel=-99.0, allow_negative=False):
    """Validate list and ndarray callers once, before entering either hot loop."""
    points, grades = _samples(points, grades, sentinel=sentinel, allow_negative=allow_negative)
    targets = _coordinates(targets)
    if not isinstance(power, Real) or isinstance(power, bool) or not math.isfinite(power) or power <= 0:
        raise ValueError("IDW power must be positive and finite")
    if neighbors is not None and (type(neighbors) is not int or neighbors < 1):
        raise ValueError("IDW neighbor count must be positive")
    origin = None if anisotropy is None else _origin(points)
    points = _metric(points, anisotropy, origin)
    targets = _metric(targets, anisotropy, origin)
    if neighbors is None or neighbors >= len(points):
        out = _dense(points, grades, targets, power)
    else:
        out = _limited(points, grades, targets, power, neighbors)
    return _finite(out, "IDW prediction").tolist()

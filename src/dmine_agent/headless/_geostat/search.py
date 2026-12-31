"""Shared soft-k ties, radius queries and constrained kriging neighborhoods."""

from collections import defaultdict
import math
from numbers import Real

import numpy as np
from scipy.spatial import cKDTree

from .anisotropy import _SQRT_TINY, _distances, _metric
from .validation import _coordinates, _finite, _has_duplicates


def _boundary(distance):
    # 1e-12 is already wider than 16 binary64 epsilons. Zero stays exactly zero.
    return distance + 1e-12 * distance


def _nearest(tree, targets, k):
    """Query an extra neighbor to detect all ties at the search boundary."""
    d, idx = tree.query(targets, k=min(tree.n, k + 1), workers=4 if len(targets) >= 512 else 1)
    _finite(d, "neighbor distances")
    # A tree ranks squared distances. If they underflow, even its first
    # k+1 candidates can exclude the true nearest neighbor.
    for i in np.flatnonzero(d[:, 0] < _SQRT_TINY):
        if d[i, 1] >= _SQRT_TINY and np.array_equal(targets[i], tree.data[idx[i, 0]]):
            continue
        actual = np.hypot.reduce(tree.data - targets[i], axis=1)
        idx[i] = np.argsort(actual)[:k + 1]
        d[i] = actual[idx[i]]
    boundary = _boundary(d[:, k - 1])
    return d[:, :k], idx[:, :k], d[:, k] <= boundary, boundary


def _ball(tree, target, radius):
    if radius < _SQRT_TINY:
        idx = np.arange(tree.n)
    else:
        idx = np.asarray(tree.query_ball_point(target, np.nextafter(radius, np.inf)), dtype=np.intp)
    d = _distances(target[None, :], tree.data[idx])[0]
    use = d <= radius
    return idx[use], d[use]


def _hole_ids(hole_ids, n):
    ids = np.array(hole_ids, dtype=object, copy=True)
    if ids.shape != (n,):
        raise ValueError("one nonmissing hole identifier per sample required")
    original = {}
    for i, value in enumerate(ids):
        if isinstance(value, str):
            key = value.strip()
            if not key:
                raise ValueError("empty hole identifier")
            if original.setdefault(key, value) != value:
                raise ValueError(f"conflicting hole identifiers after trimming: {key!r}")
            ids[i] = key
        elif value is None or (isinstance(value, Real) and not math.isfinite(value)):
            raise ValueError("one nonmissing hole identifier per sample required")
        else:
            try:
                hash(value)
            except TypeError as exc:
                raise ValueError("a scalar hole identifier is required") from exc
    return ids


def _search_limits(n, neighbors, radius, minimum, per_hole, hole_ids, octant_max):
    if neighbors is not None and (type(neighbors) is not int or neighbors < 1):
        raise ValueError("kriging neighbor count must be positive")
    if radius is not None and (not math.isfinite(radius) or radius <= 0):
        raise ValueError("search radius must be positive and finite")
    if (type(minimum) is not int or minimum < 1
            or any(type(k) is not int or k < 1 for k in (per_hole, octant_max) if k is not None)):
        raise ValueError("positive sample, hole and octant limits required")
    if hole_ids is None:
        if per_hole is not None:
            raise ValueError("max_per_hole requires hole_ids")
        return None
    return _hole_ids(hole_ids, n)


def _octants(delta):
    return (delta >= 0) @ np.array([1, 2, 4])


def _select(coords, center, candidates, d, neighbors, radius, per_hole, ids, octant_max):
    """Greedy distance/XYZ selection. Hard caps precede the soft k boundary."""
    if radius is not None:
        use = d <= radius
        candidates, d = candidates[use], d[use]
    if per_hole is None and octant_max is None:
        if neighbors is not None and neighbors < len(d):
            limit = np.partition(d, neighbors - 1)[neighbors - 1]
            candidates = candidates[d <= _boundary(limit)]
        return candidates
    octants = _octants(coords[candidates] - center)
    counts = defaultdict(int)
    sectors = np.zeros(8, dtype=int)
    chosen = []
    boundary = math.inf
    x, y, z = coords[candidates].T
    for j in np.lexsort((z, y, x, d)):
        if d[j] > boundary:
            break
        i, octant = candidates[j], octants[j]
        if octant_max is not None and sectors[octant] >= octant_max:
            continue
        if per_hole is not None:
            if counts[ids[i]] >= per_hole:
                continue
            counts[ids[i]] += 1
        sectors[octant] += 1
        chosen.append(i)
        if len(chosen) == neighbors:
            boundary = _boundary(d[j])
    return np.asarray(chosen, dtype=np.intp)


def _supports(targets, anisotropy, origin=None):
    """N×3 denotes N point targets. Each nested matrix denotes one block."""
    try:
        array = np.asarray(targets, dtype=float)
    except ValueError:  # Different numbers of discretization points.
        array = None
    if array is not None and array.ndim == 2:
        return _metric(_coordinates(array), anisotropy, origin)
    if array is not None and array.ndim == 3:
        if array.shape[1:] == (1, 3):
            return _metric(_coordinates(array[:, 0]), anisotropy, origin)
        if not all(array.shape) or array.shape[-1] != 3 or not np.isfinite(array).all():
            raise ValueError("each kriging target must contain finite N×3 coordinates")
        x, y, z = np.moveaxis(array, -1, 0)
        order = np.lexsort((z, y, x), axis=1)
        sorted_xyz = np.take_along_axis(array, order[..., None], axis=1)
        if (sorted_xyz[:, 1:] == sorted_xyz[:, :-1]).all(axis=2).any():
            raise ValueError("block discretization points must be unique")
        return _metric(array, anisotropy, origin)
    blocks = []
    for target in targets:
        support = _coordinates(np.atleast_2d(target))
        if len(support) > 1 and _has_duplicates(support):
            raise ValueError("block discretization points must be unique")
        blocks.append(_metric(support, anisotropy, origin))
    if not blocks:
        raise ValueError("at least one kriging target required")
    return blocks


def _neighborhoods(coords, supports, neighbors, radius, per_hole, ids, octant_max):
    all_indices = np.arange(len(coords))
    points_only = isinstance(supports, np.ndarray) and supports.ndim == 2
    limited = neighbors is not None and neighbors < len(coords)
    capped = per_hole is not None or octant_max is not None
    if points_only and limited and not capped:
        tree = cKDTree(coords)
        d, idx, tied, boundary = _nearest(tree, supports, neighbors)
        for i, center in enumerate(supports):
            chosen, dist = _ball(tree, center, boundary[i]) if tied[i] else (idx[i], d[i])
            yield chosen if radius is None else chosen[dist <= radius]
    else:
        tree = cKDTree(coords) if points_only and radius is not None else None
        for support in supports:
            if tree is not None:
                candidates, d = _ball(tree, support, radius)
                center = support
            else:
                block = np.atleast_2d(support)
                center = block.mean(axis=0)
                candidates, d = all_indices, _finite(_distances(coords, block).mean(axis=1), "support distances")
            yield _select(coords, center, candidates, d, neighbors, radius, per_hole, ids, octant_max)

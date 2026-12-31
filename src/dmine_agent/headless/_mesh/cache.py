"""Content-addressed geometry snapshots. The caller owns the LRU and lock."""

from hashlib import blake2b
from sys import getsizeof

import numpy as np


class _Entry(tuple):
    """Keep the historical (report, groups, flips) tuple interface."""

    def __new__(cls, data, weight):
        entry = super().__new__(cls, data)
        entry.weight = weight
        return entry


def _bytes(value, remaining):
    # Count even shared small integers on every reference. This overestimates
    # retained memory and lets us stop walking oversized reports immediately.
    size = getsizeof(value)
    if isinstance(value, dict):
        size += _bytes(tuple(value.items()), remaining - size)
    elif isinstance(value, (tuple, list)):
        for child in value:
            if size > remaining:
                break
            size += _bytes(child, remaining - size)
    elif isinstance(value, np.ndarray) and not value.flags.owndata:
        size += value.nbytes
    return size


def _admit(cache, key, data, limit, budget, entry_limit):
    if limit <= 0 or data[0].get("self_intersections_truncated"):
        return
    allowance = min(entry_limit, budget - getsizeof(cache) - 256)
    # Include tuple subclass metadata and space for a new dictionary slot.
    weight = 512 + _bytes(key, allowance) + _bytes(data, allowance)
    if weight > allowance:
        return
    cache[key] = _Entry(data, weight)
    cache.move_to_end(key)
    used = getsizeof(cache) + sum(entry.weight for entry in cache.values())
    while len(cache) > limit or (cache and used > budget):
        used -= cache.popitem(last=False)[1].weight


def audit_data(points, indices, tolerance, *, compute, cache, lock, limit, budget, entry_limit):
    # Hash and audit the same snapshot, even if the caller later edits its arrays.
    points, indices = points.copy(order="C"), indices.copy(order="C")
    triangles = points[indices]
    scale = float(np.max(np.ptp(triangles, axis=(0, 1))))
    eps = max(scale * 1e-10, 1e-15) if tolerance is None else float(tolerance)
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("a positive length tolerance is required")
    key = (points.shape, indices.shape, eps, blake2b(points).digest(), blake2b(indices).digest())
    with lock:
        cached = cache.get(key)
        if cached is not None:
            cache.move_to_end(key)
            return cached
    data = compute(points, indices, triangles, eps)
    with lock:
        _admit(cache, key, data, limit, budget, entry_limit)
    return data

"""Matheron bins with sparse neighbor queries and bounded dense accumulation."""

import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .anisotropy import _metric, _origin, _radians
from .validation import _finite, _numeric_guard


_BLOCK = 64


def _tiles(n):
    for i in range(0, n, _BLOCK):
        for j in range(i, n, _BLOCK):
            yield slice(i, i + _BLOCK), slice(j, j + _BLOCK)


def _direction_filter(azimuth, dip, angle_tolerance, bandwidth):
    """Undirected cone and cylinder in original ENR coordinates."""
    if all(v is None for v in (azimuth, dip, angle_tolerance, bandwidth)):
        return None
    azimuth = 0 if azimuth is None else azimuth
    dip = 0 if dip is None else dip
    angle = 22.5 if angle_tolerance is None else angle_tolerance
    if (not math.isfinite(azimuth) or not -90 <= dip <= 90 or not 0 <= angle <= 90
            or bandwidth is not None and (not math.isfinite(bandwidth) or bandwidth < 0)):
        raise ValueError("invalid variogram direction, tolerance or bandwidth")
    a, d = map(_radians, (azimuth, dip))
    axis = np.array([math.sin(a) * math.cos(d), math.cos(a) * math.cos(d), math.sin(d)])
    sine = math.sin(_radians(angle))

    def accept(delta):
        h = np.linalg.norm(delta, axis=1)
        offset = np.linalg.norm(delta - (delta @ axis)[:, None] * axis, axis=1)
        limit = h * sine
        if bandwidth is not None:
            limit = np.minimum(limit, bandwidth)
        return offset <= limit + 8 * np.finfo(float).eps * h

    return accept


def _dense_pairs(coords, grades, points, direction, maximum, accumulate):
    """Pack successive upper-triangle pairs into two reusable 64×64 tiles.

    Traversing square coordinate tiles left to right interleaves 64 rows,
    changing the addition order of large grades. Pack rows in pdist order
    instead, without computing the diagonal or any lower triangle pairs.
    """
    distances = np.empty((_BLOCK, _BLOCK))
    differences = np.empty_like(distances)
    h, gamma = distances.ravel(), differences.ravel()
    n, used = len(coords), 0
    z = grades[:, None]
    for i in range(n - 1):
        j = i + 1
        while j < n:
            width = min(len(h) - used, n - j)
            if direction is not None:
                width = min(width, 512)
            stop = j + width
            section = slice(used, used + width)
            cdist(coords[i:i + 1], coords[j:stop], out=h[section][None, :])
            cdist(z[i:i + 1], z[j:stop], metric="sqeuclidean", out=gamma[section][None, :])
            if direction is not None:
                h[section][~direction(points[j:stop] - points[i])] = np.inf
            used += width
            j = stop
            if used == len(h) or (i == n - 2 and j == n):
                mask = h[:used] <= maximum
                if not mask.all():
                    take = np.flatnonzero(mask)
                    used = len(take)
                    h[:used] = h[take]
                    gamma[:used] = gamma[take]
                    del take
                if used:
                    gamma[:used] *= .5
                    accumulate(h[:used], gamma[:used])
                used = 0


def _sparse_pairs(coords, grades, points, direction, maximum, accumulate):
    n = len(coords)
    tree = cKDTree(coords, compact_nodes=False, balanced_tree=False)
    # A small radius can still enclose an entire dense cluster. Probe
    # occupancy for small clouds, count exactly before large allocations.
    radius = np.nextafter(maximum, np.inf)
    if n <= 4096:
        occupancy = tree.query_ball_point(coords[::max(n // 32, 1)], radius, return_length=True)
        density = occupancy.mean() - 1
    else:
        density = tree.count_neighbors(tree, radius) / n - 1
    if density > min(128, (n - 1) / 4):
        return False
    pairs = tree.query_pairs(radius, output_type="ndarray")
    # Compact (i, j) into row-major indices in the same buffer.
    # Integer sorting is faster than a structured two-key sort.
    keys = pairs.ravel()[:len(pairs)]
    for first in range(0, len(pairs), 1024):
        left, right = pairs[first:first + 1024].T
        keys[first:first + 1024] = left * n + right
    keys.sort()
    step = 1024 if direction is None else 512
    for first in range(0, len(keys), step):
        left, right = np.divmod(keys[first:first + step], n)
        delta = coords[left] - coords[right]
        np.square(delta, out=delta)
        h = np.sqrt(delta.sum(axis=1))
        use = h <= maximum
        if direction is not None:
            use &= direction(points[left] - points[right])
        accumulate(h[use], .5 * (grades[left[use]] - grades[right[use]]) ** 2)
    return True


@_numeric_guard
def variogram_kernel(points, grades, bins, max_lag, anisotropy, azimuth, dip, angle_tolerance, bandwidth):
    coords = _metric(points, anisotropy, None if anisotropy is None else _origin(points))
    direction = _direction_filter(azimuth, dip, angle_tolerance, bandwidth)
    n = len(coords)
    maximum = (max(float(cdist(coords[i], coords[j]).max()) for i, j in _tiles(n))
               if max_lag is None else float(max_lag))
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("max lag must be positive")
    counts = np.zeros(bins, dtype=np.intp)
    sums = np.zeros(bins)
    gamma = np.zeros(bins)

    # Seed each weighted bincount with the previous accumulator. Adding
    # independent tile sums would round differently from one long bincount.
    prefix = np.arange(bins)
    # Preserve the exact order and rounding of ordinary pdist/bincount.
    # For extreme grades allow a finite square, but never overflow a bin sum.
    extreme = max(abs(float(grades.min())), abs(float(grades.max()))) > 1e145
    divisor = 2.0 ** (n * (n - 1) // 2).bit_length() if extreme else 1.0

    def accumulate(h, differences):
        if extreme:
            _finite(differences, "variogram squared grade difference")
            differences /= divisor
        size = bins + len(h)
        work = np.empty(size)
        work[:bins] = prefix
        np.divide(h, maximum, out=work[bins:])
        work[bins:] *= bins
        lags = work.astype(np.intp)
        np.minimum(lags, bins - 1, out=lags)
        counts[:] += np.bincount(lags[bins:], minlength=bins)
        work[:bins], work[bins:] = sums, h
        sums[:] = np.bincount(lags, weights=work, minlength=bins)
        work[:bins], work[bins:] = gamma, differences
        gamma[:] = np.bincount(lags, weights=work, minlength=bins)

    sparse = (max_lag is not None and n >= _BLOCK
              and maximum <= .35 * math.hypot(*(np.ptp(col) for col in coords.T)))
    if not sparse or not _sparse_pairs(coords, grades, points, direction, maximum, accumulate):
        _dense_pairs(coords, grades, points, direction, maximum, accumulate)
    _finite(sums, "variogram lag sum")
    np.divide(gamma, counts, where=counts > 0, out=gamma)
    gamma *= divisor
    _finite(gamma, "variogram semivariance")
    return [{"bin": int(i), "lag": float(sums[i] / counts[i]), "gamma": float(gamma[i]),
             "pairs": int(counts[i])} for i in np.flatnonzero(counts)]

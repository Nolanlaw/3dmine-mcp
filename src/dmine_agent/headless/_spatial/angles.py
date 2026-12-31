"""Bounded-memory signed solid angle evaluation with a filtered exact pass."""

import numpy as np

from .exact import certify


def cancellation(numerator, denominator, product, na, nb, nc):
    # Each of the four denominator terms is at most |a||b||c|. Also bound
    # errors in the determinant formed with the face normal by the cube of
    # the longest ray (important near vertices and for ill-conditioned faces).
    longest = np.maximum(np.maximum(na, nb), nc)
    scale = (1e-10 * longest) * longest * longest
    # Across the negative real axis atan2 jumps by 2*pi. A determinant
    # sign error here can change the winding by a whole integer.
    branch_cut = (denominator < 0) & (np.abs(numerator) <= scale)
    return ((np.abs(denominator) <= 1e-10 * product) |
            (np.abs(denominator) + np.abs(numerator) <= scale) |
            branch_cut | ~np.isfinite(denominator) | (product < np.finfo(float).tiny))


def filtered_angles(points, triangles, normal):
    """Van Oosterom–Strackee. The leading dimensions may be broadcast or paired."""
    a, b, c = (triangles[..., k, :] - points for k in range(3))
    na, nb, nc = (np.linalg.norm(v, axis=-1) for v in (a, b, c))
    numerator = np.einsum("...i,...i->...", a, normal)
    product = na * nb * nc
    denominator = (product + np.einsum("...i,...i->...", a, b) * nc +
                   np.einsum("...i,...i->...", a, c) * nb + np.einsum("...i,...i->...", b, c) * na)
    return np.arctan2(numerator, denominator), cancellation(numerator, denominator, product, na, nb, nc)


def exact_winding_numbers(points, triangles, normals=None):
    """Bound both dimensions of the exact calculation, preserving face order."""
    points = np.asarray(points, dtype=float)
    triangles = np.asarray(triangles, dtype=float)
    suspect = np.zeros(len(points), dtype=bool)
    if normals is None:
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    result = np.zeros(len(points))
    for offset in range(0, len(triangles), 2048):
        faces = slice(offset, offset + 2048)
        step = 32768 // len(triangles[faces])
        for start in range(0, len(points), step):
            rows = slice(start, start + step)
            angles, risk = filtered_angles(points[rows, None], triangles[faces], normals[faces])
            suspect[rows] |= risk.any(axis=1)
            result[rows] += angles.sum(axis=1) / (2 * np.pi)
    return certify(points, triangles, result, suspect)

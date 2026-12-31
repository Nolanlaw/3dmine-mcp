"""Conservative half-space filter for small, validated closed shells."""

import numpy as np

from .exact import on_triangles


RELATIVE_TOLERANCE = 1e-12


def boundary_candidates(points, triangles, normals, eps):
    """Return ordinary plane candidates and definite exact incidences.

    In units of each axis's uncertainty, a rotated sliver can still be
    arbitrarily thin. A plane band alone then covers much of its interior.
    Use exact incidence there, including cases where the normal lost bits.
    """
    a, b, c = triangles.transpose(1, 0, 2)
    delta = points - a
    distance = np.abs(np.einsum("ij,ij->i", delta, normals))
    band = np.abs(normals) @ eps
    u, v = b - a, c - a
    scaled_u, scaled_v = u / eps, v / eps
    longest = np.maximum(np.abs(scaled_u).max(axis=1), np.abs(scaled_v).max(axis=1))
    area = np.abs(np.cross(scaled_u, scaled_v)).max(axis=1)
    # Compare a conservative cross-product roundoff bound with the
    # permissible relative normal error, in the same scaled coordinates.
    ill = area * RELATIVE_TOLERANCE <= 32 * np.finfo(float).eps * longest**2
    hits = np.zeros(len(points), dtype=bool)
    if ill.any():
        x, y = np.abs(u[ill]), np.abs(v[ill])
        permanent = x[:, [1, 2, 0]] * y[:, [2, 0, 1]] + x[:, [2, 0, 1]] * y[:, [1, 2, 0]]
        error = 32 * np.finfo(float).eps * np.einsum("ij,ij->i", permanent, np.abs(delta[ill]))
        ids = np.flatnonzero(ill)[distance[ill] <= band[ill] + error]
        hits[ids] = on_triangles(points[ids], triangles[ids])
    return (distance <= band) & ~ill, hits


def convex_planes(tree, eps):
    """Certify supporting planes once, declining thin or ambiguous geometry.

    A connected embedded closed mesh whose every face supports the convex
    hull bounds that hull. This test is only used after the manifold audit.
    """
    if len(tree.order) > 16:
        return None
    lo = tree.node_min[0]
    span = tree.node_max[0] - lo
    scale = span.max()
    if not 1e-80 < scale < 1e80 or span.min() < scale * 1e-6:
        return None
    a, b, c = tree.triangles.transpose(1, 0, 2)
    u, v = np.abs(b - a), np.abs(c - a)
    permanent = u[:, [1, 2, 0]] * v[:, [2, 0, 1]] + u[:, [2, 0, 1]] * v[:, [1, 2, 0]]
    normals = tree.normals
    # Include rounding in local subtraction, the normal, both dot products
    # and the final comparison. Coordinates of all probes are box-bounded.
    error = 64 * np.finfo(float).eps * (permanent @ span)
    delta = tree.triangles.reshape(-1, 3) - a[:, None]
    sides = np.einsum("ijk,ik->ij", delta, normals)
    sign = np.where(sides.min(axis=1) < -error, 1., -1.)
    near = sides * sign[:, None] >= -error[:, None]
    i, j = np.nonzero(near)
    # A vertex of the face, or an exactly axis-aligned plane, is coplanar
    # by construction. All other inconclusive cases use the general BVH.
    points = tree.triangles.reshape(-1, 3)[j]
    own = (points[:, None] == tree.triangles[i]).all(axis=2).any(axis=1)
    axis = ((a[i] == b[i]) & (a[i] == c[i]) & (a[i] == points)).any(axis=1)
    if not (own | axis).all() or (sides * sign[:, None] >= -error[:, None]).all(axis=1).any():
        return None
    outward = normals * sign[:, None]
    offset = np.einsum("ij,ij->i", a - lo, outward)
    return outward, offset, error + np.abs(outward) @ eps


def definite_sides(local_points, planes):
    """Return strictly inside and unresolved masks. All other probes are outside."""
    outward, offset, band = planes
    distance = outward @ local_points.T
    inside = (distance < (offset - band)[:, None]).all(axis=0)
    outside = (distance > (offset + band)[:, None]).any(axis=0)
    return inside, ~(inside | outside)


def convex_crossings(tree, box_lo, box_hi):
    """Test the two extreme corners for each certified supporting plane."""
    outward, offset, band = tree.convex_planes
    origin = tree.node_min[0]
    # Clip to the shell bounds to keep the precomputed roundoff bound valid.
    # Any point of contact must lie in this intersection.
    low = np.maximum(box_lo, origin) - origin
    high = np.minimum(box_hi, tree.node_max[0]) - origin
    overlap = (low <= high).all(axis=1)
    positive, negative = np.maximum(outward, 0), np.minimum(outward, 0)
    near = positive @ low.T + negative @ high.T
    far = positive @ high.T + negative @ low.T
    separated = (near > (offset + band)[:, None]).any(axis=0)
    interior = (far < (offset - band)[:, None]).all(axis=0)
    return overlap & ~separated & ~interior

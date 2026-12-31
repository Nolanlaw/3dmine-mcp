"""Shell measures in translated, power-of-two scaled coordinates."""

from math import frexp, fsum, isfinite, ldexp

import numpy as np


def _unit(span):
    # Binary rescaling does not introduce an extra rounding of input mantissas.
    return ldexp(1., frexp(float(span))[1] - 1) if span else 1.


def face_properties(points, canonical, eps):
    a, b, c = points[canonical].transpose(1, 0, 2)
    u, v = b - a, c - a
    scale = _unit(max(np.abs(u).max(), np.abs(v).max()))
    u /= scale
    v /= scale
    normal = np.cross(u, v)
    area2 = np.linalg.norm(normal, axis=1)
    longest = np.maximum.reduce([np.linalg.norm(edge, axis=1) for edge in (u, v, v - u)])
    valid = area2 > (eps / scale) * longest
    area = (fsum(area2) / 2 * scale) * scale
    return normal, valid, area if isfinite(area) else None


def mass_properties(triangles, components):
    """Integrate shells about local origins, preserving fsum for signed moments."""
    order = np.concatenate(components)
    sizes = np.fromiter(map(len, components), dtype=np.intp)
    starts = np.cumsum(sizes) - sizes
    origins = triangles[order[starts], 0]
    local = triangles[order] - np.repeat(origins, sizes, axis=0)[:, None]
    scale = _unit(np.max(np.abs(local)))
    local /= scale
    a, b, c = local.transpose(1, 0, 2)
    six_v = np.einsum("ij,ij->i", a, np.cross(b, c))
    slices = [slice(i, i + n) for i, n in zip(starts, sizes)]
    volumes = [fsum(six_v[s]) / 6 for s in slices]
    moments = np.array([[fsum(x[s]) / 24 for s in slices] for x in ((a + b + c).T * six_v)]).T
    reference = triangles[0, 0]
    moments += np.asarray(volumes)[:, None] * ((origins - reference) / scale)
    total = fsum(volumes)
    center = None
    if total:
        center = (reference + (np.array([fsum(x) for x in moments.T]) / total) * scale).tolist()
    volumes = [v * scale * scale * scale for v in volumes]
    if not all(map(isfinite, volumes)) or (center is not None and not all(map(isfinite, center))):
        raise OverflowError("mesh mass properties exceed finite range")
    return volumes, center

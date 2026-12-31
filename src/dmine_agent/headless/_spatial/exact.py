"""Signed ray crossings on the exact dyadic lattice of the input floats."""

from collections import Counter

import numpy as np


def _oriented_cycle(faces):
    # Open patches have a genuinely fractional winding number. Only a closed
    # oriented chain can be evaluated by counting signed ray crossings.
    boundary = Counter()
    for face in faces:
        for i, v in enumerate(face):
            u = face[i - 1]
            if u != v:
                boundary[min(u, v), max(u, v)] += 1 if u < v else -1
    return not any(boundary.values())


def _lattice(rows):
    # Each denominator is a power of two. Scaling by the largest denominator
    # therefore preserves every coordinate exactly, including subnormals.
    ratios = [[v.as_integer_ratio() for v in row] for row in rows]
    scale = max(d for row in ratios for _, d in row)
    return [tuple(n * (scale // d) for n, d in row) for row in ratios]


def _normal(a, b, c):
    x, y, z = (b[i] - a[i] for i in range(3))
    u, v, w = (c[i] - a[i] for i in range(3))
    return y*w - z*v, z*u - x*w, x*v - y*u


def _contains(face, q, axis, sense, perturb):
    x, y = (axis + 1) % 3, (axis + 2) % 3
    for i, b in enumerate(face):
        a = face[i - 1]
        dx, dy = b[x] - a[x], b[y] - a[y]
        side = dx * (q[y] - a[y]) - dy * (q[x] - a[x])
        if not side and perturb:
            # Lexicographic sign at (x + delta, y + delta**2). Shared edges
            # then have exactly one owner even for a ray through a vertex.
            side = -dy or dx
        if side * sense < 0:
            return False
    return True


def _on_face(face, normal, q):
    axis = max(range(3), key=lambda i: abs(normal[i]))
    return bool(normal[axis]) and _contains(face, q, axis, normal[axis], False)


def on_triangles(points, triangles):
    """Exact incidence for paired queries on poorly conditioned faces."""
    hits = np.zeros(len(points), dtype=bool)
    for k, (point, triangle) in enumerate(zip(points, triangles, strict=True)):
        a, b, c, q = _lattice([*triangle.tolist(), point.tolist()])
        normal = _normal(a, b, c)
        if sum(normal[i] * (a[i] - q[i]) for i in range(3)) == 0:
            hits[k] = _on_face((a, b, c), normal, q)
    return hits


def _ray(q, planes):
    winding = 0
    for face, normal in planes:
        a = face[0]
        height = sum(normal[i] * (a[i] - q[i]) for i in range(3))
        if height == 0:
            if _on_face(face, normal, q):
                return 0, True
        elif height * normal[2] > 0 and _contains(face, q, 2, normal[2], True):
            winding += 1 if normal[2] > 0 else -1
    return winding, False


def ray_locations(points, triangles):
    """Return integer winding and boundary flags, or None for an open patch."""
    vertices, ids = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    indices = ids.reshape(-1, 3).tolist()
    if not _oriented_cycle(indices):
        return None
    lattice = _lattice(vertices.tolist() + points.tolist())
    faces = (tuple(lattice[i] for i in row) for row in indices)
    planes = [(face, _normal(*face)) for face in faces]
    winding, boundary = zip(*(_ray(q, planes) for q in lattice[len(vertices):]))
    return np.array(winding, dtype=float), np.array(boundary)


def certify(points, triangles, values, suspect):
    """Replace only uncertain closed-shell probes, preserving orientation."""
    suspect |= ~np.isfinite(values) | (np.abs(values - np.rint(values)) > 1e-3)
    if suspect.any():
        exact = ray_locations(points[suspect], triangles)
        if exact is not None:
            values[suspect] = exact[0]
    return values

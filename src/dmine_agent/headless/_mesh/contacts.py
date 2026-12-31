"""Adaptive contact predicates and BVH candidate traversal."""

from fractions import Fraction
from sys import float_info

import numpy as np

from ..spatial_bvh import BVH3D


# Conservative first-stage orient2d/orient3d error bounds in units of roundoff.
# The exact pass converts the original binary64 coordinates, never rounded deltas.
_UNIT = float_info.epsilon / 2


def _det2(a, b, c):
    return (a[0] - c[0]) * (b[1] - c[1]), (a[1] - c[1]) * (b[0] - c[0])


def _orient2d(a, b, c):
    left, right = _det2(a, b, c)
    det = left - right
    if abs(det) > max(float_info.min, 4 * _UNIT * (abs(left) + abs(right))):
        return det
    left, right = _det2(*(tuple(map(Fraction, p)) for p in (a, b, c)))
    return left - right


def _det3(a, b, c, d):
    ax, ay, az = a[0] - d[0], a[1] - d[1], a[2] - d[2]
    bx, by, bz = b[0] - d[0], b[1] - d[1], b[2] - d[2]
    cx, cy, cz = c[0] - d[0], c[1] - d[1], c[2] - d[2]
    bc, cb, ca, ac, ab, ba = bx * cy, cx * by, cx * ay, ax * cy, ax * by, bx * ay
    det = az * (bc - cb) + bz * (ca - ac) + cz * (ab - ba)
    permanent = (abs(az) * (abs(bc) + abs(cb)) + abs(bz) * (abs(ca) + abs(ac)) +
                 abs(cz) * (abs(ab) + abs(ba)))
    return det, permanent


def _orient3d(a, b, c, d):
    det, permanent = _det3(a, b, c, d)
    if abs(det) > max(float_info.min, 8 * _UNIT * permanent):
        return det
    if any(a[k] == b[k] == c[k] == d[k] for k in range(3)):
        return 0
    return _det3(*(tuple(map(Fraction, p)) for p in (a, b, c, d)))[0]


def _straddles(a, b):
    return a <= 0 <= b or b <= 0 <= a


def _inside_triangle_2d(p, tri):
    sides = [_orient2d(tri[i - 1], tri[i], p) for i in range(3)]
    return min(sides) >= 0 or max(sides) <= 0


def _cross_2d(a, b, c, d):
    if any(max(a[k], b[k]) < min(c[k], d[k]) or max(c[k], d[k]) < min(a[k], b[k])
           for k in range(2)):
        return False
    return (_straddles(_orient2d(a, b, c), _orient2d(a, b, d)) and
            _straddles(_orient2d(c, d, a), _orient2d(c, d, b)))


def _coplanar_hit(left, right, drop, shared):
    # Shared vertices come first. A shared edge is legal only with opposite interiors.
    a, b = [[p[:drop] + p[drop + 1:] for p in tri] for tri in (left, right)]
    if shared == 2:
        return not _straddles(_orient2d(*a), _orient2d(*b))
    if (any(_inside_triangle_2d(p, b) for p in a[shared:]) or
            any(_inside_triangle_2d(p, a) for p in b[shared:])):
        return True
    # Incident edges at a common vertex only intersect there unless collinear;
    # collinear overlap already places a non-shared endpoint in the other triangle.
    return any(_cross_2d(a[i - 1], a[i], b[j - 1], b[j])
               for i in range(3) for j in range(3) if not shared or i == 2 or j == 2)


def _edge_hits(source, target, sides, shared):
    # A nontrivial intersection through a shared vertex extends to an opposite
    # edge of at least one triangle. That edge is farther than the accepted
    # altitude tolerance from the vertex. Avoid reconstructing noisy hit points.
    for i in ((2,) if shared else range(3)):
        if not _straddles(sides[i - 1], sides[i]) or sides[i - 1] == sides[i] == 0:
            continue
        p, q = source[i - 1], source[i]
        signs = [_orient3d(p, q, target[j - 1], target[j]) for j in range(3)]
        if min(signs) >= 0 or max(signs) <= 0:
            return True
    return False


def triangle_contact(points, first, second, drop):
    shared_ids = set(first).intersection(second)
    shared = len(shared_ids)
    if shared == 3:
        return True
    if shared:
        common = sorted(shared_ids)
        first = common + [i for i in first if i not in shared_ids]
        second = common + [i for i in second if i not in shared_ids]
    left, right = [points[i] for i in first], [points[i] for i in second]
    b = [_orient3d(*left, p) for p in right[shared:]]
    if min(b) > 0 or max(b) < 0:
        return False
    if not any(b):
        return _coplanar_hit(left, right, drop, shared)
    a = [_orient3d(*right, p) for p in left[shared:]]
    if min(a) > 0 or max(a) < 0:
        return False
    # An edge lying entirely in the other plane is covered by its endpoints
    # and by the other triangle's transverse edges.
    return (_edge_hits(left, right, [0] * shared + a, shared) or
            _edge_hits(right, left, [0] * shared + b, shared))


def _plane_separation(left, right):
    # _det3 also works on coordinate arrays. Use the same expression order,
    # permanent and underflow floor as the adaptive scalar predicate.
    det, permanent = _det3(left[:, 0], left[:, 1], left[:, 2], right)
    bound = np.maximum(float_info.min, 8 * _UNIT * permanent)
    positive, negative = det > bound, det < -bound
    return (positive.all(axis=0) | negative.all(axis=0), (positive | negative).all(axis=0))


def _possible_contacts(indices, canonical_triangles, first, second):
    a, b = indices[first].T, indices[second].T
    keep = np.zeros(len(first), dtype=bool)
    for vertex in a:
        keep |= (vertex == b[0]) | (vertex == b[1]) | (vertex == b[2])
    free = np.flatnonzero(~keep)
    # Keep the determinant temporaries cache-sized. As in _triangle_contact,
    # a certified separation by the first plane ends the test. Never use a
    # second plane to override uncertainty on the first one.
    for start in range(0, len(free), 4096):
        ids = free[start:start + 4096]
        left = np.ascontiguousarray(canonical_triangles[first[ids]].T)
        right = np.ascontiguousarray(canonical_triangles[second[ids]].T)
        separated, certain = _plane_separation(left, right)
        keep[ids] = ~separated
        test = certain & ~separated
        if test.any():
            j = np.flatnonzero(test)
            separated, _ = _plane_separation(right[:, :, j], left[:, :, j])
            keep[ids[j]] = ~separated
    return first[keep], second[keep]


def _aabb_batches(points, triangles, valid, eps, *, partition=None):
    ids = np.flatnonzero(valid)
    if partition is None:
        tree = BVH3D(triangles[ids])
        if len(ids) <= 256:
            batches = (tree.self_overlap_pairs(eps),)
        else:
            batches = tree._pair_batches(tree, eps, same=True)
        for first, second in batches:
            yield ids[first], ids[second]
    else:
        left, right = ids[ids < partition], ids[ids >= partition]
        a, b = BVH3D(triangles[left]), BVH3D(triangles[right])
        if len(left) * len(right) <= 32768:
            batches = (a.cross_overlap_pairs(b, eps),)
        else:
            batches = a._pair_batches(b, eps)
        for first, second in batches:
            yield left[first], right[second]


def contact_pairs(points, indices, triangles, normal, valid, eps, *, predicate, partition=None):
    canonical_triangles = points[indices]
    xyz = points.tolist()
    faces = indices.tolist()
    drop = np.argmax(np.abs(normal), axis=1).tolist()
    for first, second in _aabb_batches(points, triangles, valid, eps, partition=partition):
        first, second = _possible_contacts(indices, canonical_triangles, first, second)
        for i, j in zip(first.tolist(), second.tolist()):
            if predicate(xyz, faces[i], faces[j], drop[i]):
                yield i, j


def shells_intersect(left, right, *, predicate=triangle_contact):
    """Two independently validated shells have no shared topological features."""
    triangles = np.concatenate((left, right))
    points = triangles.reshape(-1, 3)
    faces = np.arange(len(points)).reshape(-1, 3)
    a, b, c = triangles.transpose(1, 0, 2)
    valid = np.ones(len(faces), dtype=bool)
    pairs = contact_pairs(points, faces, triangles, np.cross(b - a, c - a), valid, 0,
                          predicate=predicate, partition=len(left))
    return next(pairs, None) is not None

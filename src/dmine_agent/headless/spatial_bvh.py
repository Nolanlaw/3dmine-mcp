"""Flat, median-split triangle BVH and bounded-memory spatial queries."""

import numpy as np

from ._spatial.angles import cancellation, exact_winding_numbers, filtered_angles
from ._spatial.exact import certify
from ._spatial.planes import boundary_candidates


def _overlap(lo, hi, other_lo, other_hi, eps):
    # Avoid allocating a (..., 3) mask for the Cartesian products at the leaves.
    x, y, z = (eps, eps, eps) if np.isscalar(eps) else eps
    return ((lo[..., 0] <= other_hi[..., 0] + x) & (hi[..., 0] >= other_lo[..., 0] - x) &
            (lo[..., 1] <= other_hi[..., 1] + y) & (hi[..., 1] >= other_lo[..., 1] - y) &
            (lo[..., 2] <= other_hi[..., 2] + z) & (hi[..., 2] >= other_lo[..., 2] - z))


class BVH3D:
    """A snapshot of an (F, 3, 3) triangle array. Face IDs refer to input order."""

    def __init__(self, triangles, *, leaf_size=8):
        tri = np.array(triangles, dtype=float, order="C", copy=True)
        if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not np.isfinite(tri).all():
            raise ValueError("expected finite F×3×3 triangles")
        if not isinstance(leaf_size, (int, np.integer)) or not 4 <= leaf_size <= 8:
            raise ValueError("leaf_size must be an integer from 4 to 8")
        self.triangles = tri
        self.tri_min, self.tri_max = tri.min(axis=1), tri.max(axis=1)
        self.normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n = len(tri)
        self.order = np.arange(n)
        # All leaves have the same depth. Split each level in parallel, grouping
        # segments by their two possible lengths for argpartition.
        leaves = 1 << ((n - 1) // int(leaf_size)).bit_length() if n else 0
        total = max(0, 2 * leaves - 1)
        self.left = np.full(total, -1, dtype=np.intp)
        self.right = self.left.copy()
        self.start = np.zeros(total, dtype=np.intp)
        self.count = self.start.copy()
        self.node_min = np.empty((total, 3))
        self.node_max = np.empty((total, 3))
        self.centroid = np.empty((total, 3))
        self.area_normal_sum = np.empty((total, 3))
        self.area = np.empty(total)
        self.radius = np.empty(total)
        self._width = int(leaf_size)
        if not n:
            return

        # Store the final bounds in world coordinates. Accumulate centroid
        # moments relative to one vertex so a large offset does not dominate.
        origin = tri[0, 0]
        centers = (tri - origin).mean(axis=1)
        width = 1
        while width < leaves:
            level = np.arange(width - 1, 2 * width - 1)
            lo = self.start[level]
            lengths = np.diff(lo, append=n)
            self.left[level] = 2 * level + 1
            self.right[level] = 2 * level + 2
            self.start[self.left[level]] = lo
            self.start[self.right[level]] = lo + lengths // 2
            coords = centers[self.order]
            axis = (np.maximum.reduceat(coords, lo) - np.minimum.reduceat(coords, lo)).argmax(axis=1)
            for size in np.unique(lengths):
                mask = lengths == size
                positions = lo[mask, None] + np.arange(size)
                permutation = np.argpartition(coords[positions, axis[mask, None]], size // 2, axis=1)
                self.order[positions] = self.order[np.take_along_axis(positions, permutation, axis=1)]
            width *= 2

        bottom = slice(leaves - 1, total)
        starts = self.start[bottom]
        self.count[bottom] = np.diff(starts, append=n)
        self.node_min[bottom] = np.minimum.reduceat(self.tri_min[self.order], starts)
        self.node_max[bottom] = np.maximum.reduceat(self.tri_max[self.order], starts)
        # The exact solid angle uses (vertex - probe) with outward normals.
        # Store inward area vectors to use (probe - centroid) for the dipole.
        vectors = -.5 * self.normals[self.order]
        areas = np.linalg.norm(vectors, axis=1)
        self.area_normal_sum[bottom] = np.add.reduceat(vectors, starts)
        self.area[bottom] = np.add.reduceat(areas, starts)
        self.centroid[bottom] = np.add.reduceat(areas[:, None] * centers[self.order], starts)
        while width > 1:
            width //= 2
            parents = slice(width - 1, 2 * width - 1)
            children = slice(2 * width - 1, 4 * width - 1, 2)
            siblings = slice(2 * width, 4 * width - 1, 2)
            self.node_min[parents] = np.minimum(self.node_min[children], self.node_min[siblings])
            self.node_max[parents] = np.maximum(self.node_max[children], self.node_max[siblings])
            for buf in (self.area, self.area_normal_sum, self.centroid):
                buf[parents] = buf[children] + buf[siblings]
        empty = self.area == 0
        self.centroid /= np.where(empty, 1, self.area)[:, None]
        self.centroid += origin
        self.centroid[empty] = (self.node_min[empty] + self.node_max[empty]) * .5
        extent = np.maximum(self.node_max - self.centroid, self.centroid - self.node_min)
        self.radius = np.linalg.norm(extent, axis=1)

    def _leaf_ids(self, nodes):
        slots = np.arange(self._width)
        active = slots < self.count[nodes, None]
        return self.order[self.start[nodes, None] + np.where(active, slots, 0)], active

    def _pair_batches(self, other, eps, *, same=False):
        """Traverse pairs of subtrees, retaining only the upper half for a self query."""
        if not len(self.order) or not len(other.order):
            return
        stack = [(np.array([0]), np.array([0]))]
        while stack:
            a, b = stack.pop()
            keep = _overlap(self.node_min[a], self.node_max[a], other.node_min[b], other.node_max[b], eps)
            a, b = a[keep], b[keep]
            if not len(a):
                continue
            # Both frontiers stay at uniform depth, even for trees of unequal height.
            if self.count[a[0]] and other.count[b[0]]:
                i, valid_i = self._leaf_ids(a)
                j, valid_j = other._leaf_ids(b)
                hits = _overlap(self.tri_min[i, None], self.tri_max[i, None],
                                other.tri_min[j][:, None], other.tri_max[j][:, None], eps)
                hits &= valid_i[:, :, None] & valid_j[:, None, :]
                if same:
                    hits &= (a != b)[:, None, None] | (i[:, :, None] < j[:, None, :])
                k, u, v = np.nonzero(hits)
                if len(k):
                    x, y = i[k, u], j[k, v]
                    yield (np.minimum(x, y), np.maximum(x, y)) if same else (x, y)
                continue
            if not self.count[a[0]]:
                a, b = np.concatenate((self.left[a], self.right[a])), np.tile(b, 2)
            if not other.count[b[0]]:
                a, b = np.tile(a, 2), np.concatenate((other.left[b], other.right[b]))
            if same:
                upper = a <= b
                a, b = a[upper], b[upper]
            for start in range(0, len(a), 1024):
                stack.append((a[start:start + 1024], b[start:start + 1024]))

    @staticmethod
    def _collect(pairs):
        chunks = list(pairs)
        if not chunks:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
        return tuple(np.concatenate(group) for group in zip(*chunks))

    def self_overlap_pairs(self, eps=0.0):
        """Return each unordered overlapping face pair once, with first < second."""
        return self._collect(self._pair_batches(self, eps, same=True))

    def cross_overlap_pairs(self, other_bvh, eps=0.0):
        """Return pairs of input face IDs from this tree and the other tree."""
        return self._collect(self._pair_batches(other_bvh, eps))

    def _box_pairs(self, lo, hi, eps, done):
        """Stream sparse (query, face) hits, pruning satisfied queries as we go."""
        if not len(self.order):
            return
        if len(self.order) <= 16:
            # Tiny trees have at most a few leaves. Scalar boxes against entire
            # columns avoid materializing M×leaf_size copies of triangle bounds.
            for face in self.order:
                ids = np.flatnonzero(~done & _overlap(lo, hi, self.tri_min[face], self.tri_max[face], eps))
                if len(ids):
                    yield ids, np.full_like(ids, face)
            return
        for start in range(0, len(lo), 8192):
            ids = np.arange(start, min(start + 8192, len(lo)))
            stack = [(ids, np.zeros_like(ids))]
            while stack:
                rows, nodes = stack.pop()
                mask = ~done[rows] & _overlap(lo[rows], hi[rows], self.node_min[nodes],
                                              self.node_max[nodes], eps)
                rows, nodes = rows[mask], nodes[mask]
                if not len(rows):
                    continue
                if self.count[nodes[0]]:
                    faces, active = self._leaf_ids(nodes)
                    active &= _overlap(lo[rows, None], hi[rows, None],
                                       self.tri_min[faces], self.tri_max[faces], eps)
                    i, j = np.nonzero(active)
                    if len(i):
                        yield rows[i], faces[i, j]
                else:
                    children = np.concatenate((self.left[nodes], self.right[nodes]))
                    probes = np.tile(rows, 2)
                    for k in range(0, len(children), 8192):
                        stack.append((probes[k:k + 8192], children[k:k + 8192]))

    def boxes_intersect_any(self, box_lo, box_hi, eps=0.0):
        """Inclusive AABB overlap, expanding each triangle box by eps."""
        lo, hi = np.asarray(box_lo, float), np.asarray(box_hi, float)
        found = np.zeros(len(lo), dtype=bool)
        for ids, _ in self._box_pairs(lo, hi, eps, found):
            found[ids] = True
        return found

    def boxes_may_cross(self, lo, hi, eps):
        """Conservative second pass for slanted faces with large, mostly empty AABBs."""
        hit = np.zeros(len(lo), dtype=bool)
        for ids, faces in self._box_pairs(lo, hi, eps, hit):
            # The linear plane equation takes its extrema at opposite box
            # corners. Expand by eps and account for cross-product cancellation.
            a, b, c = self.triangles[faces].transpose(1, 0, 2)
            normal = self.normals[faces]
            upper = hi[ids] - a + eps
            lower = lo[ids] - a - eps
            pos = normal >= 0
            near = np.einsum("ij,ij->i", normal, np.where(pos, lower, upper))
            far = np.einsum("ij,ij->i", normal, np.where(pos, upper, lower))
            u, v = np.abs(b - a), np.abs(c - a)
            scale = u[:, [1, 2, 0]] * v[:, [2, 0, 1]] + u[:, [2, 0, 1]] * v[:, [1, 2, 0]]
            permanent = np.einsum("ij,ij->i", scale, np.maximum(np.abs(lower), np.abs(upper)))
            bound = np.maximum(np.finfo(float).tiny, 32 * np.finfo(float).eps * permanent)
            hit[ids[~((near > bound) | (far < -bound))]] = True
        return hit

    def point_boundary_mask(self, points, eps):
        """Normal distance inside the projection, otherwise closest edge distance."""
        points = np.asarray(points, float)
        scalar = np.isscalar(eps)
        found = np.zeros(len(points), dtype=bool)
        for ids, faces in self._box_pairs(points, points, eps, found):
            normal = self.normals[faces]
            if scalar:
                plane = np.einsum("ij,ij->i", points[ids] - self.triangles[faces, 0], normal)
                near = np.abs(plane) <= eps * np.linalg.norm(normal, axis=1)
            else:
                near, exact = boundary_candidates(points[ids], self.triangles[faces], normal, eps)
                found[ids[exact]] = True
            if not near.any():
                continue
            ids, faces, normal = ids[near], faces[near], normal[near]
            inside = np.any(normal != 0, axis=1)
            edge_hit = np.zeros(len(ids), dtype=bool)
            for k in range(3):
                a = self.triangles[faces, k]
                edge = self.triangles[faces, (k + 1) % 3] - a
                delta = points[ids] - a
                inside &= np.einsum("ij,ij->i", np.cross(edge, delta), normal) >= 0
                if not scalar:
                    # Measure distance to the edge in the same anisotropic
                    # metric, so an X offset cannot inflate a vertical gap.
                    delta, edge = delta / eps, edge / eps
                length2 = np.einsum("ij,ij->i", edge, edge)
                t = np.einsum("ij,ij->i", delta, edge) / np.where(length2 == 0, 1, length2)
                closest = delta - np.clip(t, 0, 1)[:, None] * edge
                edge_hit |= np.einsum("ij,ij->i", closest, closest) <= (eps ** 2 if scalar else 1.)
            found[ids[inside | edge_hit]] = True
        return found

    def _small_winding(self, points):
        """Exact solid angles, reusing each shared vertex displacement and norm."""
        vertices, ids = np.unique(self.triangles.reshape(-1, 3), axis=0, return_inverse=True)
        faces = ids.reshape(-1, 3).tolist()
        winding = np.empty(len(points))
        suspect = np.zeros(len(points), dtype=bool)
        step = min(8192, 131072 // len(vertices))
        for start in range(0, len(points), step):
            subset = slice(start, start + step)
            delta = vertices.T.copy()[:, :, None] - points[subset].T.copy()[:, None, :]
            length = np.sqrt(delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2)
            angles = np.empty((len(faces), delta.shape[2]))
            for k, (i, j, h) in enumerate(faces):
                a, b, c = delta[:, i], delta[:, j], delta[:, h]
                na, nb, nc = length[i], length[j], length[h]
                num = np.einsum("ij,i->j", a, self.normals[k])
                product = na * nb * nc
                den = (product + np.einsum("ij,ij->j", a, b) * nc +
                       np.einsum("ij,ij->j", a, c) * nb + np.einsum("ij,ij->j", b, c) * na)
                suspect[subset] |= cancellation(num, den, product, na, nb, nc)
                np.arctan2(num, den, out=angles[k])
            winding[subset] = angles.sum(axis=0) / (2 * np.pi)
        return certify(points, self.triangles, winding, suspect)

    def winding_numbers(self, points, *, beta=2.0, exact_threshold=64):
        """Fast signed winding with conservative re-evaluation at the ±1/2 decision."""
        points = np.asarray(points, float)
        if 0 < len(self.order) <= min(64, exact_threshold) and len(points) >= 512:
            return self._small_winding(points)
        if len(self.order) <= exact_threshold or not len(self.order):
            return exact_winding_numbers(points, self.triangles, self.normals)
        result = np.zeros(len(points))
        error = np.zeros(len(points))
        suspect = np.zeros(len(points), dtype=bool)
        for start in range(0, len(points), 4096):
            ids = np.arange(start, min(start + 4096, len(points)))
            stack = [(ids, np.zeros_like(ids))]
            while stack:
                rows, nodes = stack.pop()
                delta = points[rows] - self.centroid[nodes]
                dist = np.linalg.norm(delta, axis=1)
                radius = self.radius[nodes]
                far = dist > max(beta, 1.) * radius
                if far.any():
                    d, r = dist[far], radius[far]
                    n = nodes[far]
                    dot = np.einsum("ij,ij->i", delta[far], self.area_normal_sum[n])
                    np.add.at(result, rows[far], dot / (4 * np.pi * d ** 3))
                    # The Jacobian of x/|x|³ has operator norm 2/|x|³. Integrating
                    # along the displacement from the node center bounds the error
                    # by area * (1/(d-r)² - 1/d²), including cancellation of normals.
                    bound = self.area[n] * r * (2 * d - r) / (4 * np.pi * (d * (d - r)) ** 2)
                    np.add.at(error, rows[far], bound)
                    rows, nodes = rows[~far], nodes[~far]
                if not len(rows):
                    continue
                if self.count[nodes[0]]:
                    faces, active = self._leaf_ids(nodes)
                    i, j = np.nonzero(active)
                    f = faces[i, j]
                    angle, risk = filtered_angles(points[rows[i]], self.triangles[f], self.normals[f])
                    suspect[rows[i[risk]]] = True
                    np.add.at(result, rows[i], angle / (2 * np.pi))
                else:
                    children = np.concatenate((self.left[nodes], self.right[nodes]))
                    probes = np.tile(rows, 2)
                    for k in range(0, len(children), 4096):
                        stack.append((probes[k:k + 4096], children[k:k + 4096]))
        # Closeness to an integer alone does not certify the classification.
        # A dipole may differ from an integer by its certified error.
        # Resolve leaf cancellation even when the total looks integral.
        check = (suspect | (np.abs(result - np.rint(result)) > np.minimum(.15, error + 1e-3)) |
                 (np.abs(np.abs(result) - .5) <= error + 1e-12) |
                 ~np.isfinite(result) | ~np.isfinite(error))
        if check.any():
            result[check] = exact_winding_numbers(points[check], self.triangles, self.normals)
        return result

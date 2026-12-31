"""Mesh input validation and linear-space edge and vertex connectivity."""

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np


def _numeric_array(rows):
    # NumPy promotes mixed bool/int sequences before dtype checks can see them.
    if isinstance(rows, (list, tuple)):
        for row in rows:
            if isinstance(row, np.ndarray):
                if row.dtype.kind not in "iuf":
                    raise ValueError("expected real numeric mesh data")
            elif isinstance(row, (tuple, list)) and any(isinstance(v, (bool, np.bool_)) for v in row):
                raise ValueError("boolean mesh coordinates and indices are invalid")
    values = np.asarray(rows)
    if values.dtype.kind not in "iuf":
        raise ValueError("expected real numeric mesh data")
    return values


def mesh(vertices, faces):
    points, indices = _numeric_array(vertices).astype(float, copy=False), _numeric_array(faces)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("vertices must be a finite N×3 array")
    if (indices.ndim != 2 or indices.shape[1] != 3 or len(indices) == 0 or
            indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= len(points))):
        raise ValueError("faces must be valid integer triangle indices")
    return points, indices.astype(np.intp, copy=False)


@dataclass(slots=True)
class _TopologyCSR:
    edges: np.ndarray
    owners: np.ndarray  # sorted half-edge IDs, 3 * face + corner
    starts: np.ndarray
    counts: np.ndarray
    forward: np.ndarray
    indptr: np.ndarray
    neighbors: np.ndarray
    same: np.ndarray
    split: list

    def edge_list(self, mask):
        return list(map(tuple, self.edges[mask].tolist()))


def _split_vertices(u, v, owners, starts, forward):
    """Each corner represents its face in the link of its vertex.

    Union corresponding endpoints along each run of equal undirected edges.
    Two remaining roots with the same vertex ID identify disconnected fans.
    """
    corner = np.arange(len(u))
    nxt = corner + 1 - 3 * (corner % 3 == 2)
    same_run = np.ones(len(u), dtype=bool)
    same_run[starts] = False
    j = np.flatnonzero(same_run)
    a, b = owners[j - 1], owners[j]
    swap = forward[a] != forward[b]
    # Repeated corners within a degenerate face still represent just one face.
    repeated = np.flatnonzero(u == v)
    x = np.concatenate((a, nxt[a], repeated))
    y = np.concatenate((np.where(swap, nxt[b], b), np.where(swap, b, nxt[b]), nxt[repeated]))
    parent = corner.copy()
    while len(x):
        np.minimum.at(parent, np.maximum(x, y), np.minimum(x, y))
        while not np.array_equal(parent, parent[parent]):
            parent = parent[parent]
        x, y = parent[x], parent[y]
        different = x != y
        x, y = x[different], y[different]
    roots, counts = np.unique(u[parent == corner], return_counts=True)
    return roots[counts > 1].tolist()


def topology_csr(indices, n_vertices):
    indices = np.asarray(indices, dtype=np.int64)
    u = indices.ravel()
    v = indices[:, [1, 2, 0]].ravel()
    forward = u < v
    keys = np.minimum(u, v) * n_vertices + np.maximum(u, v)
    owners = np.argsort(keys, kind="stable")
    ordered = keys[owners]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    counts = np.diff(starts, append=len(owners))
    edges = np.column_stack(np.divmod(ordered[starts], n_vertices))
    split = _split_vertices(u, v, owners, starts, forward)

    # A run with more than two owners is already nonmanifold. A star
    # preserves connectivity without materializing k*(k-1)/2 constraints.
    two = starts[counts == 2]
    left, right = owners[two], owners[two + 1]
    many = counts > 2
    if many.any():
        lengths = counts[many] - 1
        roots = np.repeat(starts[many], lengths)
        offsets = np.arange(len(roots)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        rest = roots + 1 + offsets
        left = np.concatenate((left, owners[roots]))
        right = np.concatenate((right, owners[rest]))
    distinct = left // 3 != right // 3
    # Stable insertion order matches the historical BFS even on inconsistent meshes.
    order = np.argsort(left[distinct], kind="stable")
    left, right = left[distinct][order], right[distinct][order]
    src = np.column_stack((left, right)).ravel() // 3
    dst = src.reshape(-1, 2)[:, ::-1].ravel()
    same = np.repeat(forward[left] == forward[right], 2)
    order = np.argsort(src, kind="stable")
    indptr = np.r_[0, np.cumsum(np.bincount(src, minlength=len(indices)))]
    return _TopologyCSR(edges, owners, starts, counts, forward, indptr, dst[order], same[order], split)


def topology(faces, *, build=topology_csr):
    """Compatibility view for callers that inspect edge owners and adjacency."""
    edges, adjacent = defaultdict(list), defaultdict(list)
    if not len(faces):
        return edges, adjacent, []
    graph = build(faces, int(np.max(faces)) + 1)
    for k in np.argsort(graph.owners[graph.starts]):
        start = graph.starts[k]
        run = graph.owners[start:start + graph.counts[k]]
        edges[tuple(graph.edges[k].tolist())] = list(zip((run // 3).tolist(), graph.forward[run].tolist()))
    links = list(zip(graph.neighbors.tolist(), graph.same.tolist()))
    for i, (lo, hi) in enumerate(zip(graph.indptr, graph.indptr[1:])):
        if lo != hi:
            adjacent[i] = links[lo:hi]
    return edges, adjacent, graph.split


def csr_components(graph):
    # Scalar NumPy indexing in a BFS is substantially slower than list indexing.
    ptr, neighbors, same = graph.indptr.tolist(), graph.neighbors.tolist(), graph.same.tolist()
    flips = [None] * (len(ptr) - 1)
    groups, orientable = [], []
    for start, seen in enumerate(flips):
        if seen is not None:
            continue
        group, consistent = [start], True
        flips[start] = False
        for face in group:
            for k in range(ptr[face], ptr[face + 1]):
                dest = neighbors[k]
                requested = flips[face] ^ same[k]
                if flips[dest] is None:
                    flips[dest] = requested
                    group.append(dest)
                elif flips[dest] != requested:
                    consistent = False
        groups.append(group)
        orientable.append(consistent)
    return groups, np.asarray(flips, dtype=bool), orientable


def components(n_faces, adjacent):
    flips, components = {}, []
    orientable = []
    for start in range(n_faces):
        if start in flips:
            continue
        queue, group = deque([start]), []
        orientable.append(True)
        flips[start] = False
        while queue:
            face = queue.popleft()
            group.append(face)
            for neighbor, same in adjacent[face]:
                requested = flips[face] ^ same
                if neighbor not in flips:
                    flips[neighbor] = requested
                    queue.append(neighbor)
                elif flips[neighbor] != requested:
                    orientable[-1] = False
        components.append(group)
    return components, flips, orientable


def euler(indices, graph, components, orientable, split):
    """Count referenced vertices once globally and once per edge-connected component."""
    sizes = np.fromiter(map(len, components), dtype=np.intp)
    labels = np.empty(len(indices), dtype=np.intp)
    labels[np.concatenate(components)] = np.repeat(np.arange(len(sizes)), sizes)
    owners = labels[graph.owners[graph.starts] // 3]
    closed = np.asarray(orientable, dtype=bool)
    closed[owners[graph.counts != 2]] = False
    if split:
        closed[labels[np.isin(indices, split).any(axis=1)]] = False
    used = np.unique(indices * len(sizes) + labels[:, None])
    vertices = np.bincount(used % len(sizes), minlength=len(sizes))
    chis = (vertices - np.bincount(owners, minlength=len(sizes)) + sizes).tolist()
    genera = [(2 - chi) // 2 if ok else None for chi, ok in zip(chis, closed)]
    return len(np.unique(indices)) - len(graph.edges) + len(indices), chis, genera

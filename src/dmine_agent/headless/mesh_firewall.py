"""Closed orientable 2-manifold and triangle contact checks."""

from collections import OrderedDict
from copy import deepcopy
from math import frexp, fsum, isfinite
from threading import RLock

import numpy as np
from shapely.geometry import Polygon

from . import _mesh as geometry
from .spatial_bvh import exact_winding_numbers


# Historical inspection and patch points. Call sites below resolve these
# globals at run time and pass the active policy to the shared kernels.
_mesh = geometry.mesh
_topology_csr = geometry.topology_csr
_components = geometry.components
_csr_components = geometry.csr_components
_triangle_contact = geometry.triangle_contact
_mass_properties = geometry.mass_properties


def _topology(faces):
    return geometry.topology(faces, build=_topology_csr)


def _winding_numbers(points, triangles):
    """Van Oosterom–Strackee signed solid angles for off-surface probes."""
    return exact_winding_numbers(points, triangles)


def _target_windings(triangles, components):
    # Embedded disjoint shells can only nest if the entire inner box fits.
    n = len(components)
    if n == 1:
        return [1]
    order = np.concatenate(components)
    sizes = np.fromiter(map(len, components), dtype=np.intp)
    starts = np.cumsum(sizes) - sizes
    low = np.minimum.reduceat(triangles.min(axis=1)[order], starts)
    high = np.maximum.reduceat(triangles.max(axis=1)[order], starts)
    signs = np.ones(n, dtype=np.int8)
    for start in range(0, n, 256):
        rows = slice(start, start + 256)
        fits = ((low[:, None, 0] <= low[rows, 0]) & (high[:, None, 0] >= high[rows, 0]))
        for axis in (1, 2):
            fits &= ((low[:, None, axis] <= low[rows, axis]) &
                     (high[:, None, axis] >= high[rows, axis]))
        np.fill_diagonal(fits[start:], False)
        for j, k in zip(*np.nonzero(fits)):
            i = start + k
            probe = triangles[order[starts[i]], :1]
            if abs(_winding_numbers(probe, triangles[components[j]])[0]) >= .5:
                signs[i] *= -1
    return signs.tolist()


def _shells_intersect(left, right):
    return geometry.shells_intersect(left, right, predicate=_triangle_contact)


def shells_intersect(left, right):
    """Check contact between independently validated reserve shells."""
    return _shells_intersect(left, right)


_AUDIT_CACHE = OrderedDict()
_AUDIT_LOCK = RLock()
_CACHE_LIMIT = 64
_CACHE_MAX_BYTES = 32 * 1024 * 1024
_CACHE_MAX_ENTRY_BYTES = 8 * 1024 * 1024


def _audit_data(points, indices, tolerance):
    return geometry.audit_data(points, indices, tolerance, compute=_compute_audit,
                               cache=_AUDIT_CACHE, lock=_AUDIT_LOCK, limit=_CACHE_LIMIT,
                               budget=_CACHE_MAX_BYTES, entry_limit=_CACHE_MAX_ENTRY_BYTES)


def audit_data(points, indices, tolerance=None):
    """Read-only shared audit, components and flips for internal consumers."""
    return _audit_data(points, indices, tolerance)


def audit_mesh(vertices, faces, *, tolerance=None) -> dict:
    """Return an isolated audit report.

    Nonmanifold duplicate-face reports exceeding the detail limit include
    self_intersections_truncated and the exact self_intersection_count.
    """
    report, _, _ = _audit_data(*_mesh(vertices, faces), tolerance)
    return deepcopy(report)


def _intersections(points, canonical, triangles, normal, valid, eps, nonmanifold):
    # At extreme scales only the broad phase needs rescaling. Keep original
    # binary64 coordinates for the adaptive exact contact predicates.
    _, exponent = frexp(float(np.max(np.abs(triangles))))
    if abs(exponent) > 240:
        triangles = np.ldexp(triangles, -exponent)
        eps = np.ldexp(eps, -exponent)

    def pairs(mask):
        return geometry.contact_pairs(points, canonical, triangles, normal, mask, eps,
                                      predicate=_triangle_contact)

    return geometry.intersections(canonical, valid, pairs, nonmanifold)


def _measures(triangles, components):
    try:
        with np.errstate(over="raise", invalid="raise"):
            volumes, center = _mass_properties(triangles, components)
            total = fsum(volumes)
    except (OverflowError, FloatingPointError):
        return [], None, None
    if not isfinite(total):
        return [], None, None
    return volumes, center, total


def _compute_audit(points, indices, triangles, eps):
    canonical = np.sort(indices, axis=1)
    cross, valid, area = geometry.face_properties(points, canonical, eps)
    graph = _topology_csr(indices, len(points))
    components, flips, orientations = _csr_components(graph)
    split = graph.split
    chi, chis, genera = geometry.euler(indices, graph, components, orientations, split)
    opened = graph.edge_list(graph.counts == 1)
    nonmanifold = graph.edge_list(graph.counts > 2)
    two = graph.starts[graph.counts == 2]
    direction = graph.forward[graph.owners]
    same = direction[two] == direction[two + 1]
    winding = list(map(tuple, graph.edges[graph.counts == 2][same].tolist()))
    orientable = all(orientations) and not nonmanifold
    intersections, pair_count = _intersections(points, canonical, triangles, cross, valid, eps, nonmanifold)
    degenerate = np.flatnonzero(~valid).tolist()
    closed = not (opened or nonmanifold or split)
    watertight = closed and not degenerate
    embedded = watertight and orientable and not intersections
    volumes, center, total = [], None, None
    if watertight and not winding:
        volumes, center, total = _measures(triangles, components)
    reversed_shells = []
    if embedded and volumes:
        for index, (volume, sign) in enumerate(zip(volumes, _target_windings(triangles, components))):
            if volume * sign <= eps * eps * eps:
                reversed_shells.append(index)
    accepted = embedded and area is not None and center is not None and not (winding or reversed_shells)
    report = {
        "ok": accepted, "watertight": watertight, "orientable": orientable,
        "topologically_closed": closed, "embedded_manifold": embedded, "valid_solid": accepted,
        "euler_characteristic": chi, "component_euler_characteristics": chis,
        "genus": sum(genera) if None not in genera else None, "component_genera": genera,
        "surface_area": area, "centroid": center if accepted else None,
        "open_edges": opened, "nonmanifold_edges": nonmanifold,
        "nonmanifold_vertices": split, "zero_area_faces": degenerate,
        "self_intersections": intersections, "winding_edges": winding,
        "reversed_shells": reversed_shells, "components": len(components),
        "component_signed_volumes": volumes, "signed_volume": total,
    }
    if pair_count is not None:
        report.update(self_intersection_count=pair_count, self_intersections_truncated=True)
    # Only the CSR traversal result is needed for a later repair, not the graph.
    return report, components, flips


def repair_winding(vertices, faces, *, tolerance=None) -> np.ndarray:
    points, indices = _mesh(vertices, faces)
    report, groups, flips = _audit_data(points, indices, tolerance)
    if not report["embedded_manifold"]:
        raise ValueError("winding repair requires closed, non-degenerate, non-intersecting shells")
    if report["ok"]:
        return indices.copy()
    fixed = indices.copy()
    fixed[flips] = fixed[flips, ::-1]
    triangles = points[fixed]
    volumes, _, _ = _measures(triangles, groups)
    if not volumes:
        raise ValueError("mesh mass properties exceed finite range")
    for group, volume, sign in zip(groups, volumes, _target_windings(triangles, groups)):
        if volume * sign < 0:
            fixed[group] = fixed[group, ::-1]
    if not audit_mesh(points, fixed, tolerance=tolerance)["ok"]:
        raise ValueError("mesh did not pass after winding repair")
    return fixed


def normalize_contour(vertices, *, clockwise=False) -> np.ndarray:
    contour = np.asarray(vertices, dtype=float)
    if contour.ndim != 2 or contour.shape[1] != 2 or not np.isfinite(contour).all():
        raise ValueError("contour must be a finite N×2 array")
    if len(contour) and np.array_equal(contour[0], contour[-1]):
        contour = contour[:-1]
    if len(contour) < 3 or len(np.unique(contour, axis=0)) != len(contour):
        raise ValueError("simple contour requires at least three distinct vertices")
    polygon = Polygon(contour)
    if not polygon.is_valid or polygon.area == 0:
        raise ValueError("contour is self-intersecting or degenerate")
    return (contour[::-1] if polygon.exterior.is_ccw == clockwise else contour).copy()

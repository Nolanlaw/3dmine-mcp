"""Independent checks for the 2017.5 topic evidence and reserve grids."""

from dataclasses import dataclass, field
from itertools import chain, product
import math

import numpy as np

from ._mesh import mesh
from ._spatial.planes import RELATIVE_TOLERANCE, convex_crossings, convex_planes, definite_sides
from ._topics.geometry import (_elevation_planes, audit_alignment_intersections, audit_pit_excavation,
                               audit_topic_geometry)
from ._topics.reports import (audit_block_volume, audit_pit_report, audit_schedule, audit_schedule_periods,
                              audit_ventilation, read_alignment_strings)
from .mesh_firewall import audit_data, repair_winding, shells_intersect
from .spatial_bvh import BVH3D


__all__ = [
    "audit_alignment_intersections", "audit_block_volume", "audit_pit_excavation", "audit_pit_report",
    "audit_reserve_grid", "audit_schedule", "audit_schedule_periods", "audit_topic_geometry",
    "audit_ventilation", "read_alignment_strings", "_elevation_planes",
]


_OUTSIDE, _INSIDE, _BOUNDARY = 0, 1, 2


def _shell_epsilon(bvh):
    lo, hi = bvh.node_min[0], bvh.node_max[0]
    magnitude = np.maximum(np.abs(lo), np.abs(hi))
    return np.maximum((hi - lo) * RELATIVE_TOLERANCE, 2 * np.spacing(magnitude))


def _boundary_points(points, triangles, eps):
    return BVH3D(triangles).point_boundary_mask(points, eps)


def _point_locations(points, triangles, *, bvh=None):
    """Classify a closed shell, excluding all boundary probes from the winding test."""
    tree = BVH3D(triangles) if bvh is None else bvh
    lo, hi = tree.node_min[0], tree.node_max[0]
    eps = _shell_epsilon(tree)
    result = np.full(len(points), _OUTSIDE, dtype=np.int8)
    ids = np.flatnonzero(((lo - eps <= points) & (points <= hi + eps)).all(axis=1))
    planes = getattr(tree, "convex_planes", None)
    if planes is not None and len(ids):
        inside, unresolved = definite_sides(points[ids] - lo, planes)
        result[ids[inside]] = _INSIDE
        ids = ids[unresolved]
    if len(ids):
        boundary = tree.point_boundary_mask(points[ids], eps)
        result[ids[boundary]] = _BOUNDARY
        active = ids[~boundary]
        if len(active):
            result[active] = np.abs(tree.winding_numbers(points[active])) >= .5
    return result


def _inside_vertical(points, vertices, faces):
    """Compatibility entry point for callers of the former vertical ray test."""
    return _point_locations(np.asarray(points, dtype=float), np.asarray(vertices, dtype=float)[faces]) == _INSIDE


@dataclass
class _ReserveShell:
    triangles: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    sign: int  # +1 ore, -1 signed cavity, 0 explicit subtraction
    bvh: BVH3D = field(init=False, repr=False)

    def __post_init__(self):
        self.bvh = BVH3D(self.triangles)
        self.bvh.convex_planes = convex_planes(self.bvh, _shell_epsilon(self.bvh))

    def encloses(self, other):
        if not ((self.lo < other.lo) & (other.hi < self.hi)).all():
            return False
        # A single interior witness suffices only when the connected shell
        # does not cross the cavity wall, including at concave recesses.
        witness = _point_locations(other.triangles[0, :1], self.triangles, bvh=self.bvh)[0]
        return witness == _INSIDE and not shells_intersect(self.triangles, other.triangles)


def _reserve_shells(surfaces, void_surfaces):
    seen = set()
    shells = []
    for explicit, source in ((False, surfaces), (True, void_surfaces)):
        for surface in source:
            vertices, faces = mesh(surface["vertices"], surface["faces"])
            report, groups, _ = audit_data(vertices, faces, None)
            if not report["embedded_manifold"]:
                raise ValueError("reserve surface must be a closed orientable manifold")
            if report["winding_edges"]:
                # A single unoriented shell has no coherent negative sense.
                # Never flip a consistently wound cavity into a positive solid.
                if report["components"] != 1:
                    raise ValueError("ambiguous winding of a multi-shell reserve surface")
                faces = repair_winding(vertices, faces)
                report, groups, _ = audit_data(vertices, faces, None)
            if not report["component_signed_volumes"] or report["surface_area"] is None:
                raise ValueError("reserve shell has nonfinite mass properties")
            if report["components"] == 1:
                groups = [slice(None)]
            for group, volume in zip(groups, report["component_signed_volumes"], strict=True):
                if not math.isfinite(volume) or not volume:
                    raise ValueError("reserve shell has invalid volume")
                sign = 0 if explicit else (1 if volume > 0 else -1)
                triangles = vertices[faces[group]]
                # Ignore face order, cyclic permutations and vertex numbering, but
                # keep opposite senses distinct so coincident ore and void cancel.
                key = sign, frozenset(tuple(sorted(map(tuple, tri))) for tri in triangles.tolist())
                if key in seen:
                    continue
                seen.add(key)
                shells.append(_ReserveShell(triangles, triangles.min(axis=(0, 1)),
                                            triangles.max(axis=(0, 1)), sign))
    return shells


def _reserve_fractions(centre, size, shells, divisions):
    positive = [s for s in shells if s.sign > 0]
    cavities = [s for s in shells if s.sign < 0]
    explicit = [s for s in shells if s.sign == 0]
    # A positive shell wholly nested in a signed cavity can restore an island.
    # Merely overlapping ore shells must never override a subtraction.
    islands = [[i for i, ore in enumerate(positive) if void.encloses(ore)] for void in cavities]
    needed = {i for group in islands for i in group}
    eligible = np.zeros(len(centre), dtype=bool)
    low, high = centre - size / 2, centre + size / 2
    for shell in positive:
        eligible |= ((low <= shell.hi) & (shell.lo <= high)).all(axis=1)
    fractions = np.zeros(len(centre))
    if not eligible.any():
        return fractions

    def selected(points):
        net_winding = np.zeros(len(points), dtype=np.int32)
        excluded = np.zeros(len(points), dtype=bool)
        island_hits = {}
        for i, shell in enumerate(positive):
            inside = _point_locations(points, shell.triangles, bvh=shell.bvh) == _INSIDE
            net_winding += inside
            if i in needed:
                island_hits[i] = inside
        for shell, nested in zip(cavities, islands):
            where = _point_locations(points, shell.triangles, bvh=shell.bvh)
            net_winding -= where == _INSIDE
            cut = where != _OUTSIDE
            for i in nested:
                cut &= ~island_hits[i]
            excluded |= cut
        for shell in explicit:
            excluded |= _point_locations(points, shell.triangles, bvh=shell.bvh) != _OUTSIDE
        return (net_winding > 0) & ~excluded

    # Broadcast only after every shell is separated by its expanded AABB or
    # a certified plane interval. The centre uses the same filtered predicates
    # and exact fallback as the individual samples of a crossing block.
    crossing = np.zeros(len(centre), dtype=bool)
    if divisions > 1:
        for shell in shells:
            tree = shell.bvh
            if tree.convex_planes is not None:
                for start in range(0, len(centre), 8192):
                    rows = slice(start, start + 8192)
                    crossing[rows] |= eligible[rows] & convex_crossings(tree, low[rows], high[rows])
                continue
            ids = np.flatnonzero(eligible & ~crossing)
            if not len(ids):
                break
            eps = _shell_epsilon(tree)
            hits = ids[tree.boxes_intersect_any(low[ids], high[ids], eps)]
            # A single oblique face of a tetrahedron can span the entire grid.
            if len(hits) > len(ids) // 5:
                hits = hits[tree.boxes_may_cross(low[hits], high[hits], eps)]
            crossing[hits] = True
    pure = np.flatnonzero(eligible & ~crossing)
    if len(pure):
        fractions[pure] = selected(centre[pure])
    ids = np.flatnonzero(crossing)
    if len(ids):
        offsets = (np.arange(divisions) + .5) / divisions - .5
        samples = np.array(list(product(offsets, repeat=3)))
        for start in range(0, len(ids), 2048):
            subset = ids[start:start + 2048]
            points = (centre[subset, None] + size[subset, None] * samples).reshape(-1, 3)
            fractions[subset] = selected(points).reshape(len(subset), len(samples)).mean(axis=1)
    return fractions


def audit_reserve_grid(rows, surfaces, *, divisions, ore_label, default_density,
                       category_map: dict[str, bool] | None = None, void_surfaces=None):
    """Sample the ore union minus cavities and report mass-weighted percent grades.

    Negative shells allow positive nested islands. Explicit voids always subtract.
    Boundary samples do not count as interior. Zero ore mass has no defined grade.
    """
    if type(divisions) is not int or not 1 <= divisions <= 3:
        raise ValueError("reserve divisions must be an integer from 1 to 3")
    if type(default_density) not in {int, float} or not math.isfinite(default_density) or default_density <= 0:
        raise ValueError("default density must be finite and positive")
    if min(map(len, rows), default=0) < 9:
        raise ValueError("invalid reserve block grid")
    values = chain.from_iterable(row[:8] for row in rows)
    raw = np.fromiter(values, dtype=float, count=8 * len(rows)).reshape(-1, 8)
    if not np.isfinite(raw).all() or (raw[:, 3:6] <= 0).any():
        raise ValueError("invalid reserve block grid")
    # Only the missing-value sentinel requests the supplied nominal density.
    grade, density = raw[:, 6], np.where(raw[:, 7] == -99, default_density, raw[:, 7])
    if (density <= 0).any():
        raise ValueError("block density must be finite and positive")
    label = str(ore_label).strip().casefold()
    if category_map is not None and not isinstance(category_map, dict):
        raise ValueError("category_map must map category names to booleans")
    categories = {}
    for key, value in (category_map or {}).items():
        normalized = str(key).strip().casefold()
        if type(value) is not bool or categories.get(normalized, value) != value:
            raise ValueError("invalid or conflicting category mapping")
        categories[normalized] = value
    if categories:
        labels = (str(row[8]).strip().casefold() for row in rows)
        ore = np.array([categories.get(key, key == label) for key in labels])
    else:
        ore = np.array([str(row[8]).strip().casefold() == label for row in rows])
    shells = _reserve_shells(surfaces, () if void_surfaces is None else void_surfaces)
    if not shells:
        raise ValueError("reserve grid requires at least one shell")
    size = raw[:, 3:6]
    fractions = _reserve_fractions(raw[:, :3], size, shells, divisions)
    return _reserve_totals(size, fractions, density, grade, ore, divisions)


def _reserve_totals(size, fractions, density, grade, ore, divisions):
    with np.errstate(over="ignore", invalid="ignore"):
        volume = fractions * np.prod(size, axis=1)
        mass = volume * density
    if (not np.isfinite(volume).all() or not np.isfinite(mass).all() or
            ((mass > 0) & ore & ((grade < 0) | (grade > 100))).any()):
        raise ValueError("selected ore mass or grade is invalid")
    try:
        tonnes = math.fsum(mass[ore])
        metal = math.fsum(mass[ore] * (grade[ore] / 100))
        totals = {"volume_m3": math.fsum(volume), "ore_tonnes": tonnes,
                  "other_tonnes": math.fsum(mass[~ore]), "metal_tonnes": metal,
                  "grade_percent": metal / tonnes * 100 if tonnes else None}
    except OverflowError as exc:
        raise ValueError("reserve totals exceed finite range") from exc
    if not all(math.isfinite(x) for x in totals.values() if x is not None):
        raise ValueError("reserve totals exceed finite range")
    return totals | {"sample_divisions": divisions, "selected_cells": int(np.count_nonzero(volume))}

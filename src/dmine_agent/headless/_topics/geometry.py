"""Independent checks of topic geometry, excavation and alignment crossings."""

from collections import Counter, defaultdict
import math

import numpy as np
from shapely import STRtree, area, centroid, get_x, get_y, intersection, polygons, unary_union

from .._mesh import csr_components, mesh, topology_csr
from ..mesh_firewall import audit_mesh, repair_winding


def audit_topic_geometry(report):
    """Recompute surface area, face inclination and closed-shell volume from triangles."""
    if report["schema"] != "dmine-topic-geometry/v1":
        raise ValueError("unsupported topic geometry report")
    summaries = []
    for surface in report["surfaces"]:
        vertices, faces = mesh(surface["vertices"], surface["faces"])
        if surface["closed"]:
            checked = audit_mesh(vertices, faces)
            if not checked["embedded_manifold"]:
                raise ValueError("claimed closed surface is not a closed orientable manifold")
            if not checked["ok"]:
                faces = repair_winding(vertices, faces)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        magnitude = np.hypot.reduce(normal, axis=1)
        if not np.isfinite(magnitude).all():
            raise ValueError("topic surface area exceeds finite range")
        usable = magnitude > 0
        if not usable.any():
            raise ValueError("topic surface has no nondegenerate triangles")
        incline = np.degrees(np.arctan2(np.hypot(normal[usable, 0], normal[usable, 1]),
                                       np.abs(normal[usable, 2])))
        edges = Counter(tuple(sorted((x, y))) for a_id, b_id, c_id in faces
                        for x, y in ((a_id, b_id), (b_id, c_id), (c_id, a_id)))
        volume = surface.get("volume_m3")
        residual = independent = None
        if surface["closed"] and volume and volume > 0:
            origin = a[0]
            signed = np.einsum("ij,ij->i", a - origin, np.cross(b - origin, c - origin))
            independent = abs(math.fsum(signed)) / 6
            residual = abs(independent - volume) / volume
        summaries.append({"vertices": len(vertices), "triangles": len(faces), "closed": surface["closed"],
                          "boundary_edges": sum(count == 1 for count in edges.values()),
                          "non_manifold_edges": sum(count > 2 for count in edges.values()),
                          "xyz_bounds": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
                          "area_m2": float(math.fsum(magnitude) / 2),
                          "elevation_m": [float(vertices[:, 2].min()), float(vertices[:, 2].max())],
                          "max_face_inclination_deg": float(incline.max()), "native_volume_m3": volume,
                          "independent_volume_m3": independent, "volume_relative_residual": residual})
    return summaries


def _elevation_planes(surface):
    """Precompute the affine (barycentric) elevation interpolant on each XY triangle."""
    vertices, faces = mesh(surface["vertices"], surface["faces"])
    triangles = vertices[faces]
    origin = triangles[:, 0]
    edges = triangles[:, 1:] - origin[:, None]
    planar = edges[:, :, :2]
    if np.any(np.linalg.det(planar) == 0):
        raise ValueError("pit and terrain must be finite elevation triangulations")
    slopes = np.linalg.solve(planar, edges[:, :, 2, None])[:, :, 0]
    tiles = polygons(triangles[:, :, :2])
    tree = STRtree(tiles)
    a, b = tree.query(tiles, predicate="intersects")
    pairs = a < b
    if np.any(area(intersection(tiles[a[pairs]], tiles[b[pairs]])) > 1e-8):
        raise ValueError("overlapping triangles in elevation triangulation")
    return origin, slopes, tiles, tree


def audit_pit_excavation(pit, ground):
    """Integrate the two piecewise-linear elevations over the pit's plan footprint."""
    pit_origin, pit_slopes, pit_tiles, _ = _elevation_planes(pit)
    ground_origin, ground_slopes, ground_tiles, tree = _elevation_planes(ground)
    i, j = tree.query(pit_tiles, predicate="intersects")
    shared = intersection(pit_tiles[i], ground_tiles[j])
    weights = area(shared)
    nonempty = weights > 0
    i, j, weights = i[nonempty], j[nonempty], weights[nonempty]
    shared = shared[nonempty]
    # Check the union and the multiplicity separately. Equal areas alone allow
    # a double-covered region to cancel a hole on the same pit triangle.
    order = np.argsort(i, kind="stable")
    ends = np.cumsum(np.bincount(i, minlength=len(pit_tiles)))
    start = 0
    for tile, stop in zip(pit_tiles, ends):
        ids = order[start:stop]
        start = stop
        covered = unary_union(shared[ids])
        if tile.difference(covered).area > 1e-8:
            raise ValueError("native terrain leaves a gap in the pit footprint")
        if math.fsum(weights[ids]) - covered.area > 1e-8:
            raise ValueError("native terrain covers the pit footprint more than once")
    centers = centroid(shared)
    xy = np.stack((get_x(centers), get_y(centers)), axis=1)
    ground_z = ground_origin[j, 2] + np.sum((xy - ground_origin[j, :2]) * ground_slopes[j], axis=1)
    pit_z = pit_origin[i, 2] + np.sum((xy - pit_origin[i, :2]) * pit_slopes[i], axis=1)
    footprint = area(pit_tiles)
    # A linear height difference integrates exactly as its centroid value times area.
    volume = math.fsum(weights * (ground_z - pit_z))
    return {"footprint_m2": math.fsum(footprint), "terrain_referenced_net_cut_m3": volume}


def _segment_contacts(start, finish, seg_len, triangles):
    """Yield face identity, oriented direction and local parameter for each transverse hit."""
    low, high = np.minimum(start, finish), np.maximum(start, finish)
    # Use local units so a sub-micrometre segment does not hit the absolute
    # determinant floor merely because a crossing was split at a vertex.
    unit = min(1., seg_len)
    ray = (finish - start) / unit
    for surface_id, (a, e1, e2, minimum, maximum) in enumerate(triangles):
        ids = np.flatnonzero(((minimum <= high) & (maximum >= low)).all(axis=1))
        if not len(ids):
            continue
        b, c = e1[ids] / unit, e2[ids] / unit
        cross = np.cross(ray, c)
        det = np.einsum("ij,ij->i", b, cross)
        scale = np.linalg.norm(ray) * np.linalg.norm(b, axis=1) * np.linalg.norm(c, axis=1)
        transversal = abs(det) > np.maximum(1e-18, scale * 1e-12)
        ids, b, c, cross, det = (v[transversal] for v in (ids, b, c, cross, det))
        rel = (start - a[ids]) / unit
        u = np.einsum("ij,ij->i", rel, cross) / det
        q = np.cross(rel, b)
        v = (q @ ray) / det
        t = np.einsum("ij,ij->i", c, q) / det
        valid = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t >= -1e-9) & (t <= 1 + 1e-9)
        for k in np.flatnonzero(valid):
            yield (surface_id, ids[k], det[k] > 0), float(t[k])


def _crossing_count(hits, length):
    # At a grazing edge, one face is entered and another left at the very
    # same station. A transverse pass has a consistent sense on that surface.
    events, station = [], -math.inf
    for s, (surface, _, direction) in sorted(hits):
        if not events or s - station > 32 * math.ulp(length):
            station = s
            events.append(set())
        events[-1].add((surface, direction))
    return sum(any((surface, not sense) not in event for surface, sense in event) for event in events)


def audit_alignment_intersections(polylines, surfaces):
    """Count crossings at distinct chainages along each alignment."""
    segments, intersections, degenerate = 0, 0, 0
    length = []
    bounds = []
    triangles = []
    for surface in surfaces:
        vertices, faces = mesh(surface["vertices"], surface["faces"])
        _, flips, _ = csr_components(topology_csr(faces, len(vertices)))
        xyz = vertices[faces]
        reverse = np.flatnonzero(flips)
        xyz[reverse] = xyz[reverse, ::-1]
        a, b, c = xyz.transpose(1, 0, 2)
        triangles.append((a, b - a, c - a, xyz.min(axis=1), xyz.max(axis=1)))
    for line in polylines:
        points = np.asarray(line["vertices"], dtype=float)
        if not len(points):
            degenerate += 1
            continue
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("invalid existing polyline geometry")
        bounds.append(points)
        if len(points) < 2:
            degenerate += 1
            continue
        if line["closed"] and not np.array_equal(points[0], points[-1]):
            points = np.vstack((points, points[0]))
        chainage = 0.
        hits = []
        incoming, outgoing = defaultdict(set), defaultdict(set)
        for start, finish in zip(points, points[1:]):
            offset = finish - start
            seg_len = float(np.linalg.norm(offset))
            segments += 1
            length.append(seg_len)
            if not seg_len:
                continue
            for direction, t in _segment_contacts(start, finish, seg_len, triangles):
                if t <= 1e-9:
                    outgoing[chainage].add(direction)
                elif t >= 1 - 1e-9:
                    incoming[chainage + seg_len].add(direction)
                else:
                    hits.append((chainage + t * seg_len, direction))
            chainage += seg_len
        if line["closed"]:
            incoming[0.].update(incoming.pop(chainage, ()))
        # Matching signed directions on both sides of the same face exclude
        # endpoint-only contacts, rebounds and runs along the boundary.
        hits.extend((s, direction) for s, before in incoming.items()
                    for direction in before.intersection(outgoing.get(s, ())))
        intersections += _crossing_count(hits, chainage)
    points = np.concatenate(bounds) if bounds else None
    return {"polylines": len(polylines), "segments": segments, "alignment_length_m": math.fsum(length),
            "xyz_bounds": None if points is None else [points.min(axis=0).tolist(), points.max(axis=0).tolist()],
            "transverse_boundary_intersections": intersections, "degenerate_polylines": degenerate}

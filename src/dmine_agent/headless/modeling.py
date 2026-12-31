"""Independent geometry checks for fresh VisualMine modeling products."""

from math import ceil, floor, fsum, isfinite

import numpy as np
from scipy.spatial import Delaunay
from shapely import get_parts, hausdorff_distance, line_merge, points as xy_points
from shapely.geometry import LineString, Polygon
from shapely.ops import triangulate, unary_union

from ._mesh import components as _components, mesh as _mesh, topology as _topology
from .mesh_firewall import audit_mesh, repair_winding
from .topic_audit import _elevation_planes, audit_topic_geometry, read_alignment_strings

MODEL_TOLERANCE_M = 2e-5


def one_surface(report):
    summaries = audit_topic_geometry(report)
    if len(summaries) != 1:
        raise ValueError("expected one native surface")
    return report["surfaces"][0], summaries[0]


def verify_surface_reopen(first, second):
    source, _ = one_surface(first)
    reopened, summary = one_surface(second)
    if source["closed"] != reopened["closed"] or source["faces"] != reopened["faces"]:
        raise ValueError("fresh native surface topology changed on reopen")
    original = np.asarray(source["vertices"])
    current = np.asarray(reopened["vertices"])
    if original.shape != current.shape:
        raise ValueError("fresh native surface vertex count changed on reopen")
    drift = float(np.max(np.linalg.norm(original - current, axis=1)))
    if drift > MODEL_TOLERANCE_M:
        raise ValueError(f"native surface drift {drift:g} m exceeds export precision")
    return summary | {"coordinate_drift_m": drift}


def strings(path):
    return [np.asarray(row["vertices"], dtype=float)[:, [1, 0, 2]] for row in read_alignment_strings(path)]


def verify_strings_reopen(first, second):
    left, right = strings(first), strings(second)
    if len(left) != len(right) or any(a.shape != b.shape for a, b in zip(left, right)):
        raise ValueError("native string topology changed on reopen")
    drift = max(float(np.max(np.linalg.norm(a - b, axis=1))) for a, b in zip(left, right, strict=True))
    if drift > MODEL_TOLERANCE_M:
        raise ValueError(f"native strings drifted {drift:g} m on reopen")
    return right, drift


def terrain(points, surface):
    sites = np.asarray(points, dtype=float)
    vertices, triangles = _mesh(surface["vertices"], surface["faces"])
    by_point = {tuple(point): i for i, point in enumerate(sites)}
    if len(sites) != len(vertices) or len(by_point) != len(sites) or set(map(tuple, vertices)) != by_point.keys():
        raise ValueError("native terrain vertices differ from the surveyed spot elevations")
    faces = {tuple(sorted(by_point[tuple(vertices[i])] for i in face)) for face in triangles}
    if len(faces) != len(triangles):
        raise ValueError("duplicate or reversed faces in terrain triangulation")
    expected = {tuple(sorted(face)) for face in Delaunay(sites[:, :2]).simplices}
    if faces != expected:
        raise ValueError("native terrain and independent XY triangulation differ")
    return {"vertices": len(vertices), "triangles": len(faces),
            "elevation_m": [float(sites[:, 2].min()), float(sites[:, 2].max())]}


def _polylines(lines):
    lines = [np.asarray(line, dtype=float) for line in lines]
    if any(line.ndim != 2 or line.shape[1] != 3 or len(line) < 2 or not np.isfinite(line).all()
           for line in lines):
        raise ValueError("expected finite XYZ polylines")
    return lines


def contours(lines, elevation, step, terrain_surface=None):
    lines = _polylines(lines)
    if not isfinite(step) or step <= 0:
        raise ValueError("expected positive contour spacing")
    levels = sorted({float(np.median(line[:, 2])) for line in lines})
    low, high = elevation
    expected = [i * step for i in range(ceil(low / step), floor(high / step) + 1) if low < i * step < high]
    if any(np.ptp(line[:, 2]) > MODEL_TOLERANCE_M for line in lines) or levels != expected:
        raise ValueError("native contour levels disagree with the interior terrain elevations")
    if terrain_surface is not None:
        origin, slopes, _, tree = _elevation_planes(terrain_surface)
        for line in lines:
            probes = np.vstack((line, (line[:-1] + line[1:]) / 2))
            i, j = tree.query(xy_points(probes[:, :2]), predicate="intersects")
            if len(np.unique(i)) != len(probes):
                raise ValueError("contour lies outside the terrain footprint")
            z = origin[j, 2] + np.sum((probes[i, :2] - origin[j, :2]) * slopes[j], axis=1)
            if np.any(abs(z - probes[i, 2]) > max(MODEL_TOLERANCE_M, 1e-3)):
                raise ValueError("contour disagrees with interpolated terrain elevations")
    return {"polylines": len(lines), "levels_m": levels, "spacing_m": step}


def section(surface, lines, northing=None):
    lines = _polylines(lines)
    points = np.concatenate(lines)
    northing = float(np.median(points[:, 1])) if northing is None else float(northing)
    if not isfinite(northing) or np.max(np.abs(points[:, 1] - northing)) > MODEL_TOLERANCE_M:
        raise ValueError("native section is outside the specified east-west slice")
    vertices, faces = _mesh(surface["vertices"], surface["faces"])
    y = vertices[faces, 1]
    crossing = (y.min(axis=1) <= northing) & (y.max(axis=1) >= northing)
    segments = []
    for triangle in vertices[faces[crossing]]:
        intersections = {}
        for start, end in zip(triangle, np.roll(triangle, -1, axis=0), strict=True):
            a, b = start[1] - northing, end[1] - northing
            if a == 0:
                intersections[tuple(start[[0, 2]])] = None
            if (a < 0 < b) or (b < 0 < a):
                # Evaluate a shared cut edge in the same direction on both faces.
                if a > 0:
                    start, end, a, b = end, start, b, a
                xyz = start + (end - start) * (a / (a - b))
                intersections[tuple(xyz[[0, 2]])] = None
        if len(intersections) == 2:
            segments.append(LineString(list(intersections)))
    native = unary_union([LineString(line[:, [0, 2]]) for line in lines])
    independent = unary_union(segments)
    if independent.is_empty or native.is_empty or not independent.length:
        raise ValueError("section does not intersect the source shell")
    deviation = 0. if native.equals(independent) else float(hausdorff_distance(native, independent, densify=1 / 16))
    if not isfinite(deviation) or deviation > .02:
        raise ValueError(f"native lines disagree with L0 section by {deviation:g} m")
    if abs(native.length - independent.length) / independent.length > 1e-3:
        raise ValueError("native section length differs from the source slice")
    native_loops = sorted(part.is_closed for part in get_parts(line_merge(native)))
    source_loops = sorted(part.is_closed for part in get_parts(line_merge(independent)))
    if native_loops != source_loops:
        raise ValueError("native section components or closure differ from the source slice")
    return {"polylines": len(lines), "northing_m": northing, "length_m": native.length,
            "independent_length_m": independent.length, "hausdorff_m": deviation}


def tunnel(surface, summary):
    volume = summary.get("native_volume_m3")
    if type(volume) not in {int, float} or not isfinite(volume) or volume <= 0:
        raise ValueError("native tunnel volume must be finite and positive")
    report = audit_mesh(surface["vertices"], surface["faces"])
    if not surface["closed"] or not report["embedded_manifold"]:
        raise ValueError(f"native tunnel failed manifold or self-intersection audit: {report}")
    checked = report
    if not checked["ok"]:
        faces = repair_winding(surface["vertices"], surface["faces"])
        checked = audit_mesh(surface["vertices"], faces)
    residual = abs(checked["signed_volume"] - volume) / volume
    if not checked["ok"] or residual > 1e-6:
        raise ValueError(f"native tunnel volume or winding differs: {residual:g}")
    return {"native_volume_m3": volume, "independent_volume_m3": checked["signed_volume"],
            "volume_relative_residual": residual, "self_intersections": 0,
            "watertight": True, "l0_winding_normalized": not report["ok"]}


def bench(surface, rings):
    """Check that the slope connects the exact toe and crest, then integrate the capped volume."""
    toe, crest = sorted(rings, key=lambda ring: float(np.mean(ring[:, 2])))
    if not all(np.array_equal(ring[0], ring[-1]) for ring in (toe, crest)):
        raise ValueError("bench toe and crest must be closed rings")
    polygons = [Polygon(ring[:, :2]) for ring in (toe, crest)]
    if not all(p.is_valid and p.area > 0 for p in polygons) or not polygons[1].covers(polygons[0]):
        raise ValueError("bench crest must enclose its toe footprint")
    vertices, faces = _mesh(surface["vertices"], surface["faces"])
    edges, adjacent, split = _topology(faces)
    groups, _, _ = _components(len(faces), adjacent)
    if len(groups) != 1:
        raise ValueError("bench mesh contains disconnected extraneous component")
    rim = {edge for edge, owners in edges.items() if len(owners) == 1}
    boundary = {v for edge in rim for v in edge}
    if split or any(len(owners) > 2 for owners in edges.values()) or len(boundary) != len(toe) + len(crest) - 2:
        raise ValueError("native bench mesh has unexpected rim topology")
    design_edges = set()
    cap_faces = []
    for ring, polygon in zip((toe, crest), polygons, strict=True):
        distances = np.linalg.norm(ring[:-1, None] - vertices, axis=2)
        ids = distances.argmin(axis=1)
        if any(i not in boundary for i in ids) or np.max(distances[np.arange(len(ids)), ids]) > MODEL_TOLERANCE_M:
            raise ValueError("native bench rim differs from the design boundaries")
        design_edges.update(tuple(sorted((a, b))) for a, b in zip(ids, np.roll(ids, -1)))
        lookup = {tuple(point[:2]): int(i) for point, i in zip(ring[:-1], ids, strict=True)}
        triangles = [triangle for triangle in triangulate(polygon) if polygon.covers(triangle)]
        if abs(fsum(triangle.area for triangle in triangles) - polygon.area) > 1e-6:
            raise ValueError("bench cap triangles do not cover the footprint")
        cap_faces.extend([lookup[point] for point in list(triangle.exterior.coords)[:3]] for triangle in triangles)

    if rim != design_edges:
        raise ValueError("bench boundary edges must match the toe and crest rings")
    mesh = np.concatenate((faces, np.asarray(cap_faces)))
    # The native rim is saved on a 10 μm coordinate grid. Near-parallel
    # cap/side intersections at common vertices need the readback tolerance.
    initial = audit_mesh(vertices, mesh, tolerance=MODEL_TOLERANCE_M)
    if initial["components"] != 1 or not initial["embedded_manifold"]:
        raise ValueError("design slope and caps do not make a closed earthwork envelope")
    oriented = repair_winding(vertices, mesh, tolerance=MODEL_TOLERANCE_M)
    triangles = vertices[oriented]
    origin = triangles[0, 0]
    a, b, c = (triangles - origin).transpose(1, 0, 2)
    volume = fsum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6
    integral = fsum(triangles[:, :, 2].mean(axis=1) * np.cross(b - a, c - a)[:, 2]) / 2
    if volume <= 0 or abs(integral - volume) / volume > 1e-6:
        raise ValueError("bench earthwork volume disagrees with the signed vertical integral")
    return {"toe_area_m2": polygons[0].area, "crest_area_m2": polygons[1].area,
            "height_m": float(np.mean(crest[:, 2]) - np.mean(toe[:, 2])),
            "elevation_m": [float(vertices[:, 2].min()), float(vertices[:, 2].max())],
            "earthwork_envelope_m3": volume, "vertical_integral_m3": integral,
            "intersection_tolerance_m": MODEL_TOLERANCE_M,
            "rim_vertices": len(boundary)}

"""Surpac ASCII STR and DTM exchange profiles."""

import csv
from io import StringIO
from math import isfinite

from ...headless.mesh_firewall import audit_mesh
from . import check_triangle


STR_NULL = "0, 0.000, 0.000, 0.000,"
STR_END = STR_NULL + " END"
DTM_CHECKSUM_FIELDS = ";algorithm=standard;fields=x,y"


def write_str(stem, points, kind, encoding):
    string = 32000 if kind == "mesh" else 1
    rows = [f"{stem},01-Jan-00,,", "0,0,0,0,0,0,0", *[f"{string},{y},{x},{z}," for x, y, z in points],
            STR_NULL, STR_END]
    return ("\r\n".join(rows) + "\r\n").encode(encoding)


def read_str(raw, kind, encoding):
    rows = list(csv.reader(StringIO(raw.decode(encoding, errors="strict"))))
    expected = "32000" if kind == "mesh" else "1"
    if len(rows) < 4 or rows[1][:1] != ["0"] or rows[-1][:1] != ["0"] or rows[-1][-1].strip() != "END":
        raise ValueError("unexpected single-string profile")
    data = rows[2:-1]
    if data and tuple(cell.strip() for cell in data[-1]) == ("0", "0.000", "0.000", "0.000", ""):
        data = data[:-1]
    if not data or any(len(row) < 4 or row[0].strip() != expected for row in data):
        raise ValueError("unexpected single-string profile")
    return [[float(x), float(y), float(z)] for _, y, x, z, *_ in data]


def surpac_xy_checksum(points):
    """Surpac 2020 standard X/Y checksum over companion STR coordinate records."""
    columns = [0] * 8
    for x, y, _ in points:
        for coordinate in (x, y):
            # printf %8.3f, using only the first eight columns. Space, sign
            # and decimal point contribute 9, independently in each column.
            for i, char in enumerate(f"{float(coordinate):8.3f}"[:8]):
                columns[i] += int(char) if char in "0123456789" else 9
    return "".join(str(value % 10) for value in columns) + "00"


def dtm_neighbours(faces):
    """Return 1-based neighbours across edges AB, BC and CA, or 0 at a boundary."""
    links = [[0, 0, 0] for _ in faces]
    edges = {}
    for triangle, (a, b, c) in enumerate(faces):
        for side, pair in enumerate(((a, b), (b, c), (c, a))):
            edge = tuple(sorted(pair))
            previous = edges.setdefault(edge, (triangle, side))
            if previous == (triangle, side):
                continue
            other, other_side = previous
            if links[other][other_side]:
                raise ValueError("Surpac DTM cannot encode an edge shared by more than two triangles")
            links[triangle][side] = other + 1
            links[other][other_side] = triangle + 1
    return links


def _dtm_topology(points, faces):
    if not len(faces):
        raise ValueError("empty DTM")
    seen = set()
    for face in faces:
        check_triangle(face, len(points))
        key = tuple(sorted(face))
        if key in seen:
            raise ValueError("duplicate faces in DTM")
        seen.add(key)
    links = dtm_neighbours(faces)
    audit = audit_mesh(points, faces)
    if audit["zero_area_faces"]:
        raise ValueError("degenerate triangle in DTM")
    if audit["nonmanifold_vertices"] or audit["self_intersections"] or not audit["orientable"]:
        raise ValueError("DTM requires a non-intersecting orientable surface")
    closed = all(all(row) for row in links)
    if closed:
        if audit["winding_edges"]:
            raise ValueError("inconsistent edge directions in closed DTM")
        # audit_mesh integrates each connected shell about a local origin and
        # also detects inverted components hidden by a positive total volume.
        volume = audit["signed_volume"]
        if not audit["ok"] or volume is None or not isfinite(volume) or volume <= 0:
            raise ValueError("inverted or non-positive volume closed shell cannot be exported as solid")
    closure = "closed=yes,direction=solid" if closed else "closed=no"
    return links, f"neighbours=yes,validated=true,{closure},algorithm=legacy"


def write_dtm(stem, points, faces, encoding):
    links, metadata = _dtm_topology(points, faces)
    rows = [f"{stem}.str,{surpac_xy_checksum(points)}{DTM_CHECKSUM_FIELDS}", STR_END,
            "OBJECT, 1, ", f"TRISOLATION, 1, {metadata}"]
    for i, (face, neighbours) in enumerate(zip(faces, links, strict=True), 1):
        fields = (i, *(v + 1 for v in face), *neighbours, "")
        rows.append(", ".join(map(str, fields)))
    return ("\r\n".join([*rows, "END"]) + "\r\n").encode(encoding)


def read_dtm(raw, stem, points, encoding):
    rows = [[cell.strip() for cell in row] for row in
            csv.reader(StringIO(raw.decode(encoding, errors="strict")), strict=True) if row]
    if (len(rows) < 6 or rows[1][0] != "0" or rows[1][-1] != "END" or
            rows[2] != ["OBJECT", "1", ""] or rows[3][:2] != ["TRISOLATION", "1"] or rows[-1] != ["END"]):
        raise ValueError("invalid native ASCII DTM layout")
    header = ",".join(rows[0])
    legacy = header == f"{stem}.str,0{DTM_CHECKSUM_FIELDS}"
    if not legacy and header != f"{stem}.str,{surpac_xy_checksum(points)}{DTM_CHECKSUM_FIELDS}":
        raise ValueError("DTM companion filename or XY checksum differs")
    faces, links = [], []
    for i, row in enumerate(rows[4:-1], 1):
        if len(row) != 8 or row[-1] != "":
            raise ValueError("invalid native ASCII DTM triangle record")
        triangle, a, b, c, n1, n2, n3 = map(int, row[:7])
        if (triangle != i or len({a, b, c}) != 3 or not all(1 <= v <= len(points) for v in (a, b, c))):
            raise ValueError("invalid native ASCII DTM vertex reference")
        faces.append([a-1, b-1, c-1])
        links.append([n1, n2, n3])
    if legacy:
        # This unvalidated profile makes no solid claim and has no adjacency.
        metadata = "neighbours=no,validated=false,algorithm=standard"
        expected = [[0, 0, 0] for _ in faces]
    else:
        expected, metadata = _dtm_topology(points, faces)
    if ",".join(rows[3][2:]) != metadata or links != expected:
        raise ValueError("DTM closure or neighbour topology differs")
    return faces

"""Native vector codecs, including the paired DXF and SVG profiles."""

from math import isfinite
from xml.etree import ElementTree as ET

from ._formats import check_triangle as _check_triangle
from ._formats.mapgis import LINE_STYLE, MAPGIS, read_mapgis, write_mapgis
from ._formats.surpac import (DTM_CHECKSUM_FIELDS, STR_END, STR_NULL, dtm_neighbours, read_dtm,
                              read_str, surpac_xy_checksum, write_dtm, write_str)


__all__ = [
    "DTM_CHECKSUM_FIELDS", "LINE_STYLE", "MAPGIS", "STR_END", "STR_NULL", "SVG", "dtm_neighbours",
    "read_dtm", "read_dxf", "read_mapgis", "read_str", "read_svg", "surpac_xy_checksum",
    "write_dtm", "write_dxf", "write_mapgis", "write_str", "write_svg",
]

SVG = "http://www.w3.org/2000/svg"


def write_svg(features, encoding):
    points = [point for feature in features for point in feature["coordinates"]]
    x, y, _ = zip(*points) if points else ([0], [0], [0])
    width, height = max(max(x) - min(x), 1), max(max(y) - min(y), 1)
    stroke = min(width, height) / 100
    svg = ET.Element("svg", {"xmlns": SVG, "viewBox": f"{min(x) - stroke} {-max(y) - stroke} "
                         f"{width + 2*stroke} {height + 2*stroke}",
                         "width": "160mm", "height": "110mm"})
    plot = ET.SubElement(svg, "g", {"transform": "scale(1,-1)", "fill": "none",
                                   "stroke": "#213728", "stroke-width": str(stroke)})
    for index, feature in enumerate(features, 1):
        coords = feature["coordinates"]
        if feature["kind"] == "point":
            a, b, _ = coords[0]
            ET.SubElement(plot, "circle", {"id": f"g{index}", "cx": str(a), "cy": str(b), "r": str(stroke)})
        else:
            ET.SubElement(plot, "polyline", {"id": f"g{index}", "points": " ".join(
                f"{a},{b}" for a, b, _ in coords), "stroke": "none" if feature["kind"] == "mesh" else "#213728"})
            for i, face in enumerate(feature["faces"], 1):
                ET.SubElement(plot, "polygon", {"id": f"g{index}-f{i}", "points": " ".join(
                    f"{coords[j][0]},{coords[j][1]}" for j in face)})
    return ET.tostring(svg, encoding="unicode").encode(encoding)


def read_svg(raw, labels, encoding):
    text = raw.decode(encoding, errors="strict")
    if "<!" in text:
        raise ValueError("SVG declarations are outside the exchange profile")
    svg = ET.fromstring(text)
    group, = list(svg)
    if svg.tag != f"{{{SVG}}}svg" or group.tag != f"{{{SVG}}}g" or group.get("transform") != "scale(1,-1)":
        raise ValueError("unexpected SVG profile")
    rows = iter(group)

    def element(tag, identity):
        row = next(rows, None)
        if row is None or row.tag != f"{{{SVG}}}{tag}" or row.get("id") != identity:
            raise ValueError("unexpected SVG element")
        return row

    result = []
    for i, label in enumerate(labels, 1):
        if label["kind"] == "point":
            row = element("circle", f"g{i}")
            points = [[float(row.attrib["cx"]), float(row.attrib["cy"])]]
        else:
            row = element("polyline", f"g{i}")
            points = [list(map(float, point.split(","))) for point in row.get("points", "").split()]
            for n, face in enumerate(label["faces"], 1):
                triangle = element("polygon", f"g{i}-f{n}")
                if [list(map(float, p.split(","))) for p in triangle.attrib["points"].split()] != [points[j] for j in face]:
                    raise ValueError("SVG triangle topology differs")
        result.append(points)
    if next(rows, None) is not None:
        raise ValueError("unexpected trailing SVG geometry")
    return result


def _dxf_header(encoding):
    pairs = [(0, "SECTION"), (2, "HEADER"), (9, "$ACADVER"), (1, "AC1021" if encoding == "utf-8" else "AC1015"),
             (9, "$INSUNITS"), (70, "6")]
    if encoding == "gb18030":
        pairs += [(9, "$DWGCODEPAGE"), (3, "ANSI_936")]
    return pairs + [(0, "ENDSEC"), (0, "SECTION"), (2, "ENTITIES")]


def _check_dxf_mesh(faces, vertex_count):
    if type(vertex_count) is not int or vertex_count < 3:
        raise ValueError("invalid DXF mesh vertex count")
    used = set()
    for face in faces:
        _check_triangle(face, vertex_count)
        used.update(face)
    if len(used) != vertex_count:
        raise ValueError("DXF mesh contains unreferenced vertices")


def write_dxf(features, encoding):
    pairs = _dxf_header(encoding)
    for index, feature in enumerate(features, 1):
        layer = (8, f"g{index}")
        kind, coords = feature["kind"], feature["coordinates"]
        if kind == "point":
            pairs += [(0, "POINT"), layer, *zip((10, 20, 30), coords[0])]
        elif kind in ("line", "polygon"):
            flag = 8 | (1 if kind == "polygon" else 0)
            pairs += [(0, "POLYLINE"), layer, (66, 1), (70, flag), (10, 0), (20, 0), (30, 0)]
            for point in coords:
                pairs += [(0, "VERTEX"), layer, (70, 32), *zip((10, 20, 30), point)]
            pairs += [(0, "SEQEND"), layer]
        elif kind == "mesh":
            _check_dxf_mesh(feature["faces"], len(coords))
            for a, b, c in feature["faces"]:
                pairs += [(0, "3DFACE"), layer]
                for i, vertex in enumerate((a, b, c, c)):
                    pairs.extend(zip((10+i, 20+i, 30+i), coords[vertex], strict=True))
        else:
            raise ValueError("unsupported DXF feature kind")
    return ("\r\n".join(f"{key}\r\n{value}" for key, value in pairs + [(0, "ENDSEC"), (0, "EOF")]) +
            "\r\n").encode(encoding)


def read_dxf(raw, labels, encoding):
    lines = raw.decode(encoding, errors="strict").splitlines()
    pairs = [(int(a), b) for a, b in zip(lines[::2], lines[1::2], strict=True)]
    expected_header = _dxf_header(encoding)
    if pairs[:len(expected_header)] != expected_header or pairs[-2:] != [(0, "ENDSEC"), (0, "EOF")]:
        raise ValueError("DXF requires a supported encoding and INSUNITS=6 (metres)")
    entities = []
    for key, value in pairs[len(expected_header):-2]:
        if key == 0:
            entities.append((value, {}))
        elif not entities or key in entities[-1][1]:
            raise ValueError("invalid DXF entity fields")
        else:
            entities[-1][1][key] = value
    rows = iter(entities)

    def record(kind, layer):
        category, props = next(rows, (None, {}))
        if category != kind or props.get(8) != layer:
            raise ValueError(f"missing DXF {kind} in {layer}")
        return props

    def coordinate(props, i=0):
        try:
            xyz = [float(props[axis + i]) for axis in (10, 20, 30)]
        except KeyError as exc:
            raise ValueError("incomplete DXF coordinate") from exc
        if not all(map(isfinite, xyz)):
            raise ValueError("nonfinite DXF coordinate")
        return xyz

    result = []
    for i, label in enumerate(labels, 1):
        layer, kind = f"g{i}", label["kind"]
        if kind == "point":
            points = [coordinate(record("POINT", layer))]
        elif kind in ("line", "polygon"):
            polyline = record("POLYLINE", layer)
            if polyline.get(70) != str(8 | (1 if kind == "polygon" else 0)):
                raise ValueError("incorrect DXF polyline closure")
            points = [coordinate(record("VERTEX", layer)) for _ in range(label["vertex_count"])]
            record("SEQEND", layer)
        elif kind == "mesh":
            _check_dxf_mesh(label["faces"], label["vertex_count"])
            points = [None] * label["vertex_count"]
            for a, b, c in label["faces"]:
                data = record("3DFACE", layer)
                # A triangular 3DFACE repeats corner C. Check that repetition
                # and every shared vertex against the same sidecar index.
                for j, index in enumerate((a, b, c, c)):
                    xyz = coordinate(data, j)
                    if points[index] is not None and points[index] != xyz:
                        raise ValueError("DXF triangle topology differs")
                    points[index] = xyz
        else:
            raise ValueError("unsupported DXF feature kind")
        result.append(points)
    if next(rows, None) is not None:
        raise ValueError("unexpected trailing DXF entities")
    return result

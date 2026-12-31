"""Explicit text and vector profiles for geo-icd/v2."""

from shapely import from_wkt, to_wkt
from shapely.geometry import LineString, Point, Polygon

from ._common import decode_json, json_bytes
from ._formats.tables import (BLOCK, DRILL, csv_text as _csv_text, read_csv as _read_csv,
                              table_in as _table_in, tables_out as _tables_out, validate_tables)
from .vectors import (read_dtm, read_dxf, read_mapgis, read_str, read_svg,
                      write_dtm, write_dxf, write_mapgis, write_str, write_svg)


__all__ = ["BLOCK", "DRILL", "KINDS", "TARGETS", "read_payload", "validate_tables", "write_payload"]

TARGETS = {"dmine", "surpac", "mapgis", "arcgis", "coreldraw", "wps"}
KINDS = {"point": "Point", "line": "LineString", "polygon": "Polygon", "mesh": "MultiPolygon"}


def _geometry(feature):
    kind, p = feature["kind"], feature["coordinates"]
    coords = {"point": lambda: p[0], "line": lambda: p, "polygon": lambda: [p],
              "mesh": lambda: [[[*[p[i] for i in face], p[face[0]]]] for face in feature["faces"]]}[kind]()
    return {"type": KINDS[kind], "coordinates": coords}


def _geometry_points(geometry, label):
    if geometry["type"] != KINDS[label["kind"]]:
        raise ValueError("GeoJSON geometry type differs from manifest")
    p = geometry["coordinates"]
    kind = label["kind"]
    if kind == "point":
        return [p]
    if kind == "line":
        return p
    if kind == "polygon":
        return _single(p)
    faces = label["faces"]
    points = [None] * label["vertex_count"]
    for polygon, triangle in zip(p, faces, strict=True):
        a, b, c, d = _single(polygon)
        if a != d:
            raise ValueError("triangle ring must be closed")
        for i, point in zip(triangle, (a, b, c), strict=True):
            if points[i] is not None and points[i] != point:
                raise ValueError("mesh rendering changed shared vertices")
            points[i] = point
    if any(point is None for point in points):
        raise ValueError("triangle mesh contains unreferenced vertices")
    return points


def _single(values):
    value, = values
    return value


def _wkt(feature):
    kind, points = feature["kind"], feature["coordinates"]
    if kind == "mesh":
        return f"MULTIPOINT Z ({', '.join('(' + ' '.join(map(str, p)) + ')' for p in points)})"
    geometry = {"point": lambda: Point(points[0]), "line": lambda: LineString(points),
                "polygon": lambda: Polygon(points)}[kind]()
    return to_wkt(geometry, rounding_precision=-1, output_dimension=3, trim=True)


def _validate_wkt(raw, encoding, features):
    rows = _read_csv(raw, encoding)
    if not rows or rows[0] != ["id", "wkt"] or len(rows) != len(features) + 1:
        raise ValueError("missing WKT rows")
    for row, feature in zip(rows[1:], features, strict=True):
        identity, wkt = row
        actual = from_wkt(wkt)
        target = from_wkt(_wkt(feature))
        if identity != feature["id"] or not actual.has_z or to_wkt(actual, rounding_precision=-1) != to_wkt(
                target, rounding_precision=-1):
            raise ValueError("WKT disagrees with the decoded geometry")


def write_payload(doc, reference, target, encoding):
    if target not in TARGETS:
        raise ValueError("unknown exchange target")
    if target in {"surpac", "mapgis", "coreldraw"} and reference.xy_unit != "metre":
        raise ValueError("engineering vector profile requires projected metres")
    features = doc["features"]
    files, _ = _tables_out(doc, encoding, target)
    descriptors = [{"id": x["id"], "kind": x["kind"], "semantic": x["semantic"], "faces": x["faces"],
                    "geology": x["geology"], "assays": x["assays"], "vertex_count": len(x["coordinates"])}
                   for x in features]
    if target in {"dmine", "wps"}:
        files["geometry.json"] = json_bytes(features)
    elif target == "arcgis":
        from pyproj import CRS

        files["mine.geojson"] = json_bytes({"type": "FeatureCollection", "features": [
            {"type": "Feature", "id": x["id"], "properties": x["geology"], "geometry": _geometry(x)} for x in features]})
        files["mine.crs.wkt"] = CRS.from_epsg(reference.horizontal_crs_epsg).to_wkt().encode("utf-8")
        files["mine.wkt.csv"] = _csv_text([["id", "wkt"]] + [[x["id"], _wkt(x)] for x in features]).encode(encoding)
    elif target == "coreldraw":
        files["section.svg"] = write_svg(features, encoding)
        files["section.dxf"] = write_dxf(features, encoding)
    elif target == "surpac":
        for i, x in enumerate(features, 1):
            stem = f"g{i}"
            files[stem + ".str"] = write_str(stem, x["coordinates"], x["kind"], encoding)
            if x["kind"] == "mesh":
                files[stem + ".dtm"] = write_dtm(stem, x["coordinates"], x["faces"], encoding)
    else:
        files.update(write_mapgis(features, encoding))
    if target == "mapgis":
        for label, feature in zip(descriptors, features, strict=True):
            label["z"] = [p[2] for p in feature["coordinates"]]
    if target in {"wps", "surpac"}:
        files["audit.json"] = json_bytes({"blocks": doc["blocks"], "assay_units": doc["facets"]["assay_units"]})
    return files, descriptors


def _read_geometry(files, target, encoding, labels, reference):
    if target in {"dmine", "wps"}:
        return decode_json(files["geometry.json"])
    if target == "mapgis":
        coordinates = read_mapgis(files, labels, encoding)
    elif target == "coreldraw":
        coordinates = read_dxf(files["section.dxf"], labels, encoding)
        compare = read_svg(files["section.svg"], labels, encoding)
        if [[p[:2] for p in record] for record in coordinates] != compare:
            raise ValueError("SVG and DXF plan coordinates differ")
    elif target == "arcgis":
        from pyproj import CRS

        crs = CRS.from_wkt(files["mine.crs.wkt"].decode("utf-8", errors="strict"))
        if crs != CRS.from_epsg(reference.horizontal_crs_epsg):
            raise ValueError("WKT spatial reference conflicts with EPSG")
        raw = decode_json(files["mine.geojson"])
        if raw["type"] != "FeatureCollection":
            raise ValueError("ArcGIS requires an ordered feature collection")
        coordinates = []
        for record, label in zip(raw["features"], labels, strict=True):
            if (record["type"], record["id"], record["properties"]) != ("Feature", label["id"], label["geology"]):
                raise ValueError("feature identity or attributes differ")
            coordinates.append(_geometry_points(record["geometry"], label))
    elif target == "surpac":
        coordinates = []
        for i, label in enumerate(labels, 1):
            stem = f"g{i}"
            points = read_str(files[stem + ".str"], label["kind"], encoding)
            if (label["kind"] == "mesh" and
                    read_dtm(files[stem + ".dtm"], stem, points, encoding) != label["faces"]):
                raise ValueError("DTM triangles differ")
            coordinates.append(points)
    else:
        raise ValueError("unknown exchange target")
    results = []
    for label, points in zip(labels, coordinates, strict=True):
        if len(points) != label["vertex_count"]:
            raise ValueError("geometry vertex count differs")
        results.append({key: label[key] for key in ("id", "kind", "semantic", "faces", "geology", "assays")} |
                       {"coordinates": points})
    if target == "arcgis":
        _validate_wkt(files["mine.wkt.csv"], encoding, results)
    return results


def read_payload(files, manifest, reference):
    target, encoding = manifest["target"], manifest["encoding"]
    features = _read_geometry(files, target, encoding, manifest["descriptors"], reference)
    facets = manifest["facets"]
    _, units = _tables_out({"facets": facets, "blocks": [], "drillholes": {}}, encoding, target)
    drill = {name: _table_in(files[f"{name}.csv"], columns, encoding, units) for name, columns in DRILL.items()
             if f"{name}.csv" in files}
    blocks = _table_in(files["blocks.csv"], BLOCK, encoding, units)
    if target == "surpac" and decode_json(files["block-manifest.json"]) != {
            "columns": list(BLOCK), "units": units, "assay_units": facets["assay_units"]}:
        raise ValueError("invalid block manifest")
    if target in {"wps", "surpac"} and decode_json(files["audit.json"]) != {
            "blocks": blocks, "assay_units": facets["assay_units"]}:
        raise ValueError("reserve audit JSON and CSV differ")
    return features, drill, blocks

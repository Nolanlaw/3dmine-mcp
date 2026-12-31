"""Schema, validation and CSV serialization of drillhole and block tables."""

import csv
from io import StringIO

from ...headless.crs_guard import check_point
from .._common import _number, _require_keys, _validate_assays, decode_json, json_bytes


DRILL = {"collar": ("hole_id", "x", "y", "z", "length"),
         "survey": ("hole_id", "depth", "azimuth", "dip"),
         "assay": ("hole_id", "from", "to", "assays"),
         "geology": ("hole_id", "from", "to", "lithology")}
BLOCK = ("id", "x", "y", "z", "dx", "dy", "dz", "assays")


def _blocks(blocks, reference, assay_units):
    for row in blocks:
        _require_keys(row, BLOCK)
        point = [row[k] for k in "xyz"]
        if not all(map(_number, point)) or not all(_number(row[k]) and row[k] > 0 for k in ("dx", "dy", "dz")):
            raise ValueError("blocks require valid centre coordinates and dimensions")
        check_point(point, reference)
        _validate_assays(row["assays"], assay_units)
    if any(type(row["id"]) is not str or not row["id"] for row in blocks) or len(
            {row["id"] for row in blocks}) != len(blocks):
        raise ValueError("invalid or duplicate block identifier")


def _collars(drill, reference):
    collars = {}
    for row in drill.get("collar", []):
        _require_keys(row, DRILL["collar"])
        hole, length = row["hole_id"], row["length"]
        point = [row[k] for k in "xyz"]
        if (type(hole) is not str or not hole or hole in collars or
                not _number(length) or length <= 0 or not all(map(_number, point))):
            raise ValueError("invalid or duplicate drillhole collar")
        check_point(point, reference)
        collars[hole] = length
    return collars


def _station(row, length):
    if (not all(_number(row[k]) for k in ("depth", "azimuth", "dip")) or
            not (0 <= row["depth"] <= length and 0 <= row["azimuth"] < 360 and -90 <= row["dip"] <= 90)):
        raise ValueError("invalid drillhole survey station")


def _interval(name, row, length, assay_units):
    if (not all(_number(row[k]) for k in ("from", "to")) or
            not 0 <= row["from"] < row["to"] <= length):
        raise ValueError("invalid drillhole interval")
    if name == "assay":
        _validate_assays(row["assays"], assay_units)
    elif type(row["lithology"]) is not str:
        raise ValueError("invalid lithology")


def validate_tables(drill, blocks, reference, assay_units):
    if drill and (drill.keys() != DRILL.keys() or any(type(rows) is not list for rows in drill.values())):
        raise ValueError("require the four collar, survey, assay and geology tables")

    _blocks(blocks, reference, assay_units)
    collars = _collars(drill, reference)
    for name in ("survey", "assay", "geology"):
        for row in drill.get(name, []):
            _require_keys(row, DRILL[name])
            hole = row["hole_id"]
            if type(hole) is not str or hole not in collars:
                raise ValueError("drillhole row has no matching collar")
            if name == "survey":
                _station(row, collars[hole])
            else:
                _interval(name, row, collars[hole], assay_units)


def csv_text(rows):
    stream = StringIO(newline="")
    csv.writer(stream, lineterminator="\r\n").writerows(rows)
    return stream.getvalue()


def read_csv(raw, encoding):
    return list(csv.reader(StringIO(raw.decode(encoding, errors="strict"), newline=""), strict=True))


def _table_out(rows, columns, encoding, units):
    # UTF-8/GB18030 text cells are JSON scalars or objects. Formula-like strings remain quoted literals.
    return csv_text([columns, [units.get(key, "") for key in columns]] +
                     [[json_bytes(row[key]).decode() for key in columns] for row in rows]).encode(encoding)


def table_in(raw, columns, encoding, units):
    header, declarations, *rows = read_csv(raw, encoding)
    if header != list(columns) or declarations != [units.get(key, "") for key in columns]:
        raise ValueError("table header and unit row must match the contract")
    return [dict(zip(columns, (decode_json(cell.encode("utf-8")) for cell in row), strict=True)) for row in rows]


def tables_out(doc, encoding, target):
    units = doc["facets"]["units"]
    metric = {axis: units["xy"] if axis in "xy" else units["z"] for axis in "xyz"}
    unit_keys = metric | {"dx": units["xy"], "dy": units["xy"], "dz": units["z"],
                          "depth": "metre", "length": "metre", "from": "metre", "to": "metre",
                          "azimuth": "degree", "dip": "degree", "assays": "geo-icd/v2:assay_units"}
    files = {f"{key}.csv": _table_out(rows, DRILL[key], encoding, unit_keys) for key, rows in doc["drillholes"].items()}
    files["blocks.csv"] = _table_out(doc["blocks"], BLOCK, encoding, unit_keys)
    if target == "surpac":
        files["block-manifest.json"] = json_bytes({"columns": list(BLOCK), "units": unit_keys,
                                                  "assay_units": doc["facets"]["assay_units"]})
    return files, unit_keys

"""Native BLK, 3DM and 3DS headers and geometry."""

from collections import Counter
import io
import math
from pathlib import Path
import re
import struct

BLK_MAGIC = {"3DMine_Block_Model_2.0", "3DMine块体模型 2.0版"}
SOLID_MAGIC = "3DMine_2011_Bin"
_BLOCK_PREFIX = struct.Struct("<2i10dBI")
_HEADER_LIMIT = 256 * 1024


def _read_exact(stream, length, field):
    if stream.tell() + length > _HEADER_LIMIT:
        raise ValueError("native binary header exceeds byte limit")
    data = stream.read(length)
    if len(data) != length:
        raise ValueError(f"truncated {field}")
    return data


def _string(stream):
    length = _read_exact(stream, 1, "string length")[0]
    if not length:
        raise ValueError("invalid length-prefixed string")
    return _read_exact(stream, length, "length-prefixed string").decode("gb18030")


def block_header(path: Path) -> dict:
    with Path(path).open("rb") as stream:
        signature = _string(stream)
        if signature not in BLK_MAGIC:
            raise ValueError("unrecognized 3DMine block format")
        slots = _BLOCK_PREFIX.unpack(_read_exact(stream, _BLOCK_PREFIX.size, "block header"))
        if not all(math.isfinite(value) for value in slots[2:12]):
            raise ValueError("nonfinite block header")
        flag, count = slots[-2:]
        if count > 256:
            raise ValueError("unsupported legacy block attribute dictionary")
        fields, names = [], set()
        for _ in range(count):
            field = _string(stream)
            key = field.strip().casefold()
            if not key or "\0" in key or key in names:
                raise ValueError(f"invalid or duplicate block attribute name {field!r}")
            names.add(key)
            code, = struct.unpack("<I", _read_exact(stream, 4, "block attribute storage code"))
            if not 1 <= code <= 16:
                raise ValueError(f"invalid storage code {code} for block attribute {field!r}")
            fields.append({"name": field, "storage_code": code})
        boundary = stream.tell()
        size = stream.seek(0, io.SEEK_END)
    return {"format": signature, "file_bytes": size, "header_int32_slots": list(slots[:2]),
            "header_float64_slots": list(slots[2:12]), "header_byte": flag, "fields": fields,
            "decoded_bytes": boundary, "opaque_payload_bytes": size - boundary,
            "validation_level": "DICTIONARY_VALID",
            "decode_scope": "observed header and attribute dictionary"}


def _text_version(stream, kind):
    descriptor = stream.readline(65536).strip()
    match = re.fullmatch(r"file_version=(3DMine_[0-9]{4})", stream.readline(128).strip())
    if not match or ", 3DMine " not in descriptor:
        raise ValueError(f"unrecognized 3DMine text {kind} header")
    return match[1]


def _text_solid_header(stream, size):
    version = _text_version(stream, "solid")
    if version != "3DMine_2009":
        raise ValueError("unsupported text solid version")
    surfaces = vertices = faces = 0
    # Each surface starts a new zero-based vertex table. Its 'solids' row
    # switches to triangle indices, and End closes that table.
    local_vertices = 0
    local_faces = None
    for number, line in enumerate(stream, 3):
        line = line.strip()
        if not line:
            continue
        if line == "End":
            if not local_faces:
                raise ValueError(f"empty or unexpected 3DM surface end at line {number}")
            surfaces += 1
            vertices += local_vertices
            faces += local_faces
            local_vertices, local_faces = 0, None
        elif line.startswith("solids,"):
            # The last field can contain free-form annotations with commas.
            fields = line.split(",", 12)
            if (local_vertices < 3 or local_faces is not None or len(fields) != 13 or
                    not all(math.isfinite(float(v)) for v in fields[1:9])):
                raise ValueError(f"invalid 3DM surface header at line {number}")
            local_faces = 0
        elif local_faces is None:
            xyz = line.removesuffix(",").split(",")
            if len(xyz) != 3 or not all(math.isfinite(float(v)) for v in xyz):
                raise ValueError(f"invalid 3DM vertex at line {number}")
            local_vertices += 1
        else:
            face = tuple(map(int, line.split(",")))
            if len(face) != 3 or len(set(face)) != 3 or min(face) < 0 or max(face) >= local_vertices:
                raise ValueError(f"invalid 3DM face at line {number}")
            local_faces += 1
    if not surfaces or local_vertices:
        raise ValueError("missing 3DM surface or End terminator")
    return {"format": version, "file_bytes": size, "surface_records": surfaces,
            "vertex_records": vertices, "face_records": faces,
            "decode_scope": "text surface boundaries, vertex coordinates and local triangle indices",
            "validation_level": "PAYLOAD_STRUCTURE_VALID"}


def solid_header(path: Path) -> dict:
    with Path(path).open("rb") as stream:
        size = stream.seek(0, io.SEEK_END)
        stream.seek(0)
        magic = bytes([len(SOLID_MAGIC)]) + SOLID_MAGIC.encode("ascii")
        if stream.read(len(magic)) != magic:
            stream.seek(0)
            with io.TextIOWrapper(stream, encoding="gb18030") as text:
                return _text_solid_header(text, size)
        reserved, = struct.unpack("<I", _read_exact(stream, 4, "solid header"))
        first_class = _string(stream)
        if not re.fullmatch(r"Ac[A-Za-z0-9_]+", first_class):
            raise ValueError("unsupported first solid entity header")
        boundary = stream.tell()
    return {"format": SOLID_MAGIC, "file_bytes": size, "first_entity_class": first_class,
            "reserved_word": reserved,
            "decoded_bytes": boundary, "opaque_payload_bytes": size - boundary,
            "decode_scope": "signature and first entity class"}


def _line_styles(records):
    styles = 0
    for number, line in records:
        if not line.strip():
            continue
        fields = line.strip().removesuffix(",").split(",")
        # The two optional trailing fields are the line type and style name.
        values = list(map(float, fields[:9]))
        if len(fields) == 8 and not any(values):
            return styles
        if len(fields) not in (9, 10, 11) or not all(map(math.isfinite, values)):
            raise ValueError(f"invalid 3DS style record at line {number}")
        styles += 1
    raise ValueError("missing 3DS point-section separator")


def _line_extensions(records):
    types = Counter()
    for number, line in records:
        if not line.strip():
            continue
        header = re.fullmatch(r"(Db[A-Za-z0-9_]+),([0-9]+),", line.strip())
        if not header or not (length := int(header[2])):
            raise ValueError(f"invalid 3DS entity header at line {number}")
        # The length counts physical lines, including empty names and labels.
        for _ in range(length):
            if next(records, None) is None:
                raise ValueError(f"truncated 3DS entity at line {number}")
        types[header[1]] += 1
    return types


def _scan_3ds(path, points=None):
    counts = Counter()
    lo, hi = [math.inf] * 3, [-math.inf] * 3
    separators = 0
    pending = False
    with Path(path).open(encoding="gb18030", newline="") as stream:
        size = stream.seek(0, io.SEEK_END)
        stream.seek(0)
        version = _text_version(stream, "line")
        records = enumerate(stream, 3)
        styles = _line_styles(records)
        for number, line in records:
            line = line.strip()
            if not line:
                continue
            if line == "end_of_model_file":
                break
            fields = line.removesuffix(",").split(",")
            values = list(map(float, fields[:4]))
            if len(values) != 4 or not all(map(math.isfinite, values)) or not values[0].is_integer():
                raise ValueError(f"invalid 3DS point record at line {number}")
            if not any(values):
                # Some exports append line style attributes to the terminator.
                if not pending or len(fields) not in (4, 8, 10, 11):
                    raise ValueError(f"unexpected 3DS polyline terminator at line {number}")
                separators += 1
                pending = False
                continue
            if len(fields) != 4 and not (len(fields) in (8, 9) and fields[4] == "ID"):
                raise ValueError(f"unsupported 3DS point attributes at line {number}")
            record_id, north, east, z = values
            pending = True
            counts[int(record_id)] += 1
            xyz = [east, north, z]
            if points is not None:
                points.append(xyz)
            lo = list(map(min, lo, xyz))
            hi = list(map(max, hi, xyz))
        if pending:
            raise ValueError("missing 3DS polyline terminator")
        extensions = _line_extensions(records)
    return {"format": version, "file_bytes": size, "style_records": styles,
            "separator_records": separators, "vertex_records": counts.total(),
            "record_ids": {str(key): value for key, value in sorted(counts.items())},
            "axis_order": "E_N_Z_UP", "raw_column_order": "N_E_Z",
            "xyz_bounds": [lo, hi] if counts else None,
            "raw_xyz_bounds": [[n, e, z] for e, n, z in (lo, hi)] if counts else None,
            "extended_entity_types": dict(sorted(extensions.items())),
            "extended_entity_records": extensions.total(),
            "validation_level": "PAYLOAD_STRUCTURE_VALID",
            "decode_scope": "styles, standard points, polyline terminators and extended entity lengths"}


def line_header(path: Path) -> dict:
    return _scan_3ds(path)


def read_3ds_xyz(path: Path) -> list[list[float]]:
    """Read standard point records in ENU order, excluding extension payloads."""
    points = []
    _scan_3ds(path, points)
    return points


def audit_native(path: Path) -> dict:
    path = Path(path)
    readers = {".blk": block_header, ".3dm": solid_header, ".3ds": line_header}
    if path.suffix.lower() not in readers:
        raise ValueError("expected .blk, .3dm or .3ds")
    return readers[path.suffix.lower()](path)

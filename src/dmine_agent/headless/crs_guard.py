"""Explicit CGCS2000 and local spatial contracts and strict text-DXF import checks."""

from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import re

from ..cas import atomic_write


@dataclass(frozen=True)
class SpatialReference:
    horizontal_crs_epsg: int
    axis_order: str = "E_N_Z_UP"
    xy_unit: str = "metre"
    z_unit: str = "metre"

    def __post_init__(self):
        epsg = self.horizontal_crs_epsg
        if type(epsg) is not int or not 4490 <= epsg <= 4554:
            raise ValueError("CGCS2000 EPSG 4490–4554 required")
        expected = ("LON_LAT_Z_UP", "degree") if epsg == 4490 else ("E_N_Z_UP", "metre")
        if (self.axis_order, self.xy_unit) != expected or self.z_unit != "metre":
            raise ValueError("axis order or unit conflicts with the declared CGCS2000 CRS")

    @property
    def easting_prefix(self):
        epsg = self.horizontal_crs_epsg
        if 4491 <= epsg <= 4501:
            return epsg - 4478
        return epsg - 4488 if 4513 <= epsg <= 4533 else 0

    def metadata(self) -> dict:
        from pyproj import CRS

        crs = CRS.from_epsg(self.horizontal_crs_epsg)
        params = {p.name: p.value for p in crs.coordinate_operation.params} if crs.is_projected else {}
        return {**asdict(self), "false_easting_m": params.get("False easting"),
                "central_meridian_deg": params.get("Longitude of natural origin")}


def _finite_xyz(coordinate):
    values = tuple(coordinate)
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ValueError("expected a finite 3D coordinate")
    return values


@lru_cache(maxsize=1)
def _linear_units():
    from pyproj.database import get_units_map

    return {key: unit.name for unit in get_units_map(category="linear").values()
            for key in (unit.name, unit.proj_short_name) if key}


@dataclass(frozen=True)
class LocalEngineeringCRS:
    """Independent mine grid. The origin alone does not establish an EPSG tie."""

    name: str
    unit: str = "metre"
    axis_order: str = "E_N_Z_UP"
    origin_enr: tuple[float, float, float] | None = None
    rotation_deg: float = 0.0
    scale_factor: float = 1.0
    vertical_datum: str | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("a local engineering grid needs a name")
        if not isinstance(self.unit, str) or self.unit not in _linear_units() or self.axis_order != "E_N_Z_UP":
            raise ValueError("a local grid requires a linear unit and E_N_Z_UP axes")
        if self.origin_enr is not None:
            object.__setattr__(self, "origin_enr", _finite_xyz(self.origin_enr))
        if not math.isfinite(self.rotation_deg) or not 0 < self.scale_factor < math.inf:
            raise ValueError("local rotation must be finite and scale must be positive and finite")
        if self.vertical_datum is not None and (
                not isinstance(self.vertical_datum, str) or not self.vertical_datum.strip()):
            raise ValueError("invalid local vertical datum")

    @property
    def xy_unit(self):
        return _linear_units()[self.unit]

    def metadata(self) -> dict:
        return asdict(self)


def assert_same_crs(left: SpatialReference | LocalEngineeringCRS,
                    right: SpatialReference | LocalEngineeringCRS) -> None:
    if left != right:
        if isinstance(left, LocalEngineeringCRS) or isinstance(right, LocalEngineeringCRS):
            raise ValueError("different engineering grids require an explicit coordinate transformation")
        if {left.horizontal_crs_epsg, right.horizontal_crs_epsg} == {4528, 4549}:
            raise ValueError("EPSG:4528/4549 mismatch: 40,000,000 m false-easting prefix")
        raise ValueError("different CGCS2000 declarations require explicit reprojection")


@lru_cache(maxsize=65)
def _zone_parameters(reference):
    from pyproj import CRS, Transformer

    crs = CRS.from_epsg(reference.horizontal_crs_epsg)
    transform = Transformer.from_crs(crs, 4490, always_xy=True)
    metadata = reference.metadata()
    return transform, crs.area_of_use.bounds, metadata["central_meridian_deg"], metadata["false_easting_m"]


def check_zone_bounds(coordinate, reference: SpatialReference) -> dict:
    """Compare inverse-projected longitude and latitude with the EPSG bounding box."""
    if not isinstance(reference, SpatialReference):
        raise ValueError("a local grid has no EPSG zone bounds")
    x, y, _ = _finite_xyz(coordinate)
    transform, (west, south, east, north), meridian, false_easting = _zone_parameters(reference)
    lon, lat = transform.transform(x, y, errcheck=True)
    # Allow for inverse-projection roundoff exactly on a shared zone boundary.
    tol = 1e-10
    inside = west - tol <= lon <= east + tol and south - tol <= lat <= north + tol
    return {"in_zone_bounds": bool(inside), "lon_deg": lon, "lat_deg": lat,
            "central_meridian_deg": meridian,
            "east_offset_from_cm_m": None if false_easting is None else x - false_easting}


def check_point(coordinate, reference: SpatialReference | LocalEngineeringCRS, *, strict_zone=False) -> tuple:
    values = _finite_xyz(coordinate)
    if isinstance(reference, LocalEngineeringCRS):
        if strict_zone:
            raise ValueError("a local grid has no EPSG zone bounds")
        return values
    x, y, _ = values
    if reference.horizontal_crs_epsg == 4490:
        if not (-180 <= x <= 180 and -90 <= y <= 90):
            raise ValueError("longitude and latitude outside geographic bounds")
    else:
        if not (reference.easting_prefix * 1_000_000 <= x < (reference.easting_prefix + 1) * 1_000_000
                and 0 <= y < 10_000_000):
            raise ValueError("projected coordinate conflicts with declared false-easting prefix or northing")
    if strict_zone and not check_zone_bounds(values, reference)["in_zone_bounds"]:
        raise ValueError(f"coordinate outside EPSG:{reference.horizontal_crs_epsg} zone bounds")
    return values


def reproject(coordinate, source: SpatialReference, target: SpatialReference) -> tuple:
    if isinstance(source, LocalEngineeringCRS) or isinstance(target, LocalEngineeringCRS):
        raise ValueError("local grids require an explicit tie to the target CRS")
    x, y, z = check_point(coordinate, source)
    from pyproj import Transformer

    transform = Transformer.from_crs(source.horizontal_crs_epsg, target.horizontal_crs_epsg, always_xy=True)
    east, north = transform.transform(x, y, errcheck=True)
    return check_point((east, north, z), target)


def read_sidecar(path: Path) -> SpatialReference:
    data = json.loads(path.read_bytes())
    if data.pop("schema", None) != "geo-icd/crs-v1":
        raise ValueError("unexpected CRS sidecar schema")
    return SpatialReference(**data)


def write_sidecar(path: Path, reference: SpatialReference) -> None:
    if not isinstance(reference, SpatialReference):
        raise ValueError("geo-icd/crs-v1 requires an EPSG spatial reference")
    content = {"schema": "geo-icd/crs-v1", **asdict(reference)}
    atomic_write(path, (json.dumps(content, indent=2) + "\n").encode())


def _dxf_variables(pairs):
    starts = [i + 2 for i in range(len(pairs) - 1)
              if pairs[i] == (0, b"SECTION") and pairs[i + 1] == (2, b"HEADER")]
    if len(starts) != 1:
        raise ValueError("exactly one DXF HEADER section is required")
    start, = starts
    finish = next((i for i in range(start, len(pairs)) if pairs[i][0] == 0), None)
    if finish is None or pairs[finish][1] != b"ENDSEC":
        raise ValueError("unterminated DXF HEADER")
    expected = {b"$ACADVER": 1, b"$DWGCODEPAGE": 3, b"$INSUNITS": 70}
    variables = {}
    for i in range(start, finish):
        code, name = pairs[i]
        if code != 9 or name not in expected:
            continue
        if i + 1 >= finish or pairs[i + 1][0] != expected[name]:
            raise ValueError(f"incomplete or invalid {name.decode('ascii')} declaration")
        if name in variables:
            raise ValueError(f"duplicate {name.decode('ascii')} declaration")
        variables[name] = pairs[i + 1][1]
    return variables


def audit_dxf(path: Path, reference: SpatialReference | LocalEngineeringCRS) -> dict:
    raw = Path(path).read_bytes()
    if b"\0" in raw:
        raise ValueError("binary DXF or NUL bytes are outside the text DXF contract")
    if reference.xy_unit != "metre":
        raise ValueError("DXF geometry requires a projected CRS in metres")
    # Group codes and HEADER names are ASCII. Do not guess the encoding from
    # entity strings, or let an entity override the declared file version.
    lines = raw.splitlines()
    pairs = []
    for i in range(0, len(lines) - 1, 2):
        code = lines[i].strip()
        if not re.fullmatch(rb"[+-]?[0-9]+", code):
            raise ValueError(f"invalid DXF group code at line {i + 1}")
        pairs.append((int(code), lines[i + 1].strip()))
    variables = _dxf_variables(pairs)
    version = variables.get(b"$ACADVER")
    if version is not None and not re.fullmatch(rb"AC[0-9]{4}", version):
        raise ValueError("invalid $ACADVER declaration")
    modern = version is not None and int(version[2:]) >= 1021
    encoding = "utf-8" if modern else "gb18030"
    raw.decode(encoding, errors="strict")
    if len(lines) % 2:
        raise ValueError("incomplete DXF group-code pair")
    units = variables.get(b"$INSUNITS", b"")
    if not units.isdigit() or int(units, 10) != 6:
        raise ValueError("DXF requires exactly one $INSUNITS=6 (metres)")
    codepage = variables.get(b"$DWGCODEPAGE")
    allowed = ({b"UTF-8", b"ANSI_936", b"ASCII"} if modern else
               {b"ANSI_936", b"CP936", b"GB18030", b"GBK", b"ASCII"})
    if codepage is not None and codepage.upper() not in allowed:
        raise ValueError(f"DXF $DWGCODEPAGE conflicts with the {encoding} import contract")
    return {"encoding": encoding, "insunits": 6, "crs": reference.metadata()}

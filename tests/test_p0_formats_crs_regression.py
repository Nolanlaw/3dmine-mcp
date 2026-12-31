"""Wave 1 format, coordinate and mass-conservation oracles (A25–A33, B19–B20)."""

from io import BytesIO, StringIO
from pathlib import Path
import struct
from unittest.mock import patch

import numpy as np
import pytest

from dmine_agent.headless import blk_parser as native, crs_guard as crs, modeling
from dmine_agent.interchange import export_bundle, facets_for, formats, validate, vectors


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / ".wave1/demo"
TOPICS = ROOT / ".wave2/demo-topics"
CENTRAL = crs.SpatialReference(4549)
V = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
F = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]


def test_native_fixtures_and_binary_boundaries():
    files = [p for p in TOPICS.iterdir() if p.suffix in {".blk", ".3ds", ".3dm"}]
    assert len(files) == 10
    reports = {p.name: native.audit_native(p) for p in files}
    assert all(r["format"] for r in reports.values())
    for name, counts in (("pit-shells.3dm", (6, 75582, 122958)), ("ug-development.3dm", (265, 5863, 10666))):
        report = reports[name]
        assert report["format"] == "3DMine_2009"
        assert report["validation_level"] == "PAYLOAD_STRUCTURE_VALID"
        assert report["file_bytes"] == (TOPICS / name).stat().st_size
        assert (report["surface_records"], report["vertex_records"], report["face_records"]) == counts
    for name, kind, count, styles in (("ug-centerlines", "DbPolyArc", 12, 1),
                                      ("ug-schedule", "DbUgSchedularBranch", 19, 0),
                                      ("vent-network", "DbVentBranch", 30, 1)):
        report = reports[name + ".3ds"]
        assert kind in report["extended_entity_types"]
        assert report["extended_entity_records"] == count
        assert report["style_records"] == styles
        assert report["vertex_records"] == 0 and report["xyz_bounds"] is None
    solid = native.audit_native(DEMO / "07_矿体.3dm")
    assert (solid["format"], solid["first_entity_class"], solid["decoded_bytes"]) == (
        "3DMine_2011_Bin", "AcDbFace", 29)
    block = native.audit_native(DEMO / "02_块体模型.blk")
    pit = reports["pit-blocks.blk"]
    assert (block["decoded_bytes"], pit["decoded_bytes"]) == (142, 144)
    assert {block["format"], pit["format"]} == {"3DMine_Block_Model_2.0", "3DMine块体模型 2.0版"}
    assert block["validation_level"] == pit["validation_level"] == "DICTIONARY_VALID"


def _block(raw):
    with patch.object(Path, "open", return_value=BytesIO(raw)):
        return native.block_header("memory.blk")


def test_binary_solid_boundary_does_not_imply_decoded_payload():
    prefix = (DEMO / "07_矿体.3dm").read_bytes()[:29]
    with patch.object(Path, "open", return_value=BytesIO(prefix[:-1])):
        with pytest.raises(ValueError, match="truncated"):
            native.solid_header("memory.3dm")
    with patch.object(Path, "open", return_value=BytesIO(prefix)):
        report = native.solid_header("memory.3dm")
    assert report["decoded_bytes"] == 29 and report["opaque_payload_bytes"] == 0


def _dictionary(fields):
    magic = b"3DMine_Block_Model_2.0"
    prefix = struct.pack("<2i10dBI", 8, 8, *([0.0] * 10), 0, len(fields))
    records = [bytes([len(name)]) + name + struct.pack("<I", code) for name, code in fields]
    return bytes([len(magic)]) + magic + prefix + b"".join(records)


def test_block_reads_complete_dictionary_without_payload():
    raw = (DEMO / "02_块体模型.blk").read_bytes()
    assert _block(raw)["decoded_bytes"] == 142
    with pytest.raises(ValueError, match="truncated"):
        _block(raw[:141])
    fields = [(f"attribute_{i:03}".ljust(135, "_").encode(), 1 + i % 16) for i in range(256)]
    header = _dictionary(fields)
    result = _block(header + b"payload")
    assert result["decoded_bytes"] == len(header) > 32768
    assert result["opaque_payload_bytes"] == 7
    assert [(f["name"].encode(), f["storage_code"]) for f in result["fields"]] == fields
    with pytest.raises(ValueError, match="duplicate"):
        _block(_dictionary([(b"TFe", 2), (b"tfe", 4)]))
    for code in (0, 17, 0xFFFFFFFF):
        with pytest.raises(ValueError, match="storage"):
            _block(_dictionary([(b"TFe", code)]))


def test_3ds_enu_matches_modeling_and_preserves_raw_columns():
    path = DEMO / "08_矿体线.3ds"
    report = native.line_header(path)
    xyz = np.vstack(modeling.strings(path))
    np.testing.assert_array_equal(native.read_3ds_xyz(path), xyz)
    assert report["axis_order"] == "E_N_Z_UP" and report["raw_column_order"] == "N_E_Z"
    assert (report["vertex_records"], report["style_records"], report["separator_records"]) == (1697, 3, 18)
    bounds = np.array([xyz.min(0), xyz.max(0)])
    np.testing.assert_array_equal(report["xyz_bounds"], bounds)
    np.testing.assert_array_equal(report["raw_xyz_bounds"], bounds[:, [1, 0, 2]])


def test_3ds_terminators_and_extension_lengths(tmp_path):
    path = tmp_path / "test.3ds"
    lines = (DEMO / "08_矿体线.3ds").read_bytes().splitlines()
    path.write_bytes(b"\n".join([*lines, b"end_of_model_file"]))
    assert native.line_header(path)["vertex_records"] == 1697
    for suffix in ([], [b"end_of_model_file"]):
        path.write_bytes(b"\n".join(lines[:-1] + suffix))
        with pytest.raises(ValueError, match="terminator"):
            native.line_header(path)
    path.write_bytes(b"\n".join((TOPICS / "ug-schedule.3ds").read_bytes().splitlines()[:-1]))
    with pytest.raises(ValueError, match="truncated"):
        native.line_header(path)


@pytest.mark.parametrize("ending", [b"0,1,3\nEnd", b"0,1,2"])
def test_2009_solid_rejects_missing_end_and_bad_local_references(tmp_path, ending):
    path = tmp_path / "test.3dm"
    header = (TOPICS / "ug-development.3dm").read_bytes().splitlines()[:25]
    path.write_bytes(b"\n".join([*header[:5], header[-1], ending]))
    with pytest.raises(ValueError):
        native.solid_header(path)


def test_2009_solid_empty_surface_declaration():
    header = (TOPICS / "ug-development.3dm").read_bytes().splitlines()[:5]
    raw = b"\n".join([*header, b"solids,", b"0,1,2", b"End"])
    with patch.object(Path, "open", return_value=BytesIO(raw)):
        with pytest.raises(ValueError, match="surface header"):
            native.solid_header("memory.3dm")


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "gb18030", "cp936"])
def test_block_text_explicit_and_auto(tmp_path, encoding):
    path = tmp_path / "blocks.csv"
    path.write_bytes("X,Y,Z,品位\n1,2,3,4\n1,2,3,6\n".encode(encoding))
    for declared in (None, encoding):
        result = native.block_text_stats(path, encoding=declared)
        assert result["encoding"] == (declared or ("gb18030" if encoding == "cp936" else encoding))
        assert result["columns"] == ["x", "y", "z", "品位"]
        assert result["statistics"]["品位"]["mean"] == 5


def test_block_text_in_memory_and_ascii(tmp_path):
    text = "X,Y,Z,TFe\n0,1,2,-99\n1,2,3,0\n"
    for bom in ("", "\ufeff"):
        with patch.object(Path, "open", return_value=StringIO(bom + text)):
            assert native.block_text_stats("x.csv")["statistics"]["tfe"] == dict(
                count=1, missing=1, min=0, max=0, mean=0)
    path = tmp_path / "blocks.csv"
    path.write_bytes(text.encode())
    assert native.block_text_stats(path)["encoding"] == "gb18030"


def test_block_text_checks_non_ascii_beyond_header_and_honours_encoding(tmp_path):
    path = tmp_path / "blocks.csv"
    for encoding in ("utf-8", "gb18030"):
        path.write_bytes(b"X,Y,Z,type\n" + b"1,2,3,ore\n" * 4000 + "1,2,3,矿\n".encode(encoding))
        report = native.block_text_stats(path)
        assert report["encoding"] == encoding and report["rows"] == 4001
    with pytest.raises(UnicodeDecodeError):
        native.block_text_stats(path, encoding="utf-8")
    # These UTF-8 bytes also spell 品位 under GB18030. An explicit codec wins.
    path.write_bytes("X,Y,Z,Ʒλ\n1,2,3,4\n".encode("utf-8"))
    assert native.block_text_stats(path, encoding="utf-8")["columns"][-1] == "Ʒλ".casefold()


def _audit_dxf(raw):
    with patch.object(Path, "read_bytes", return_value=raw):
        return crs.audit_dxf(Path("memory.dxf"), CENTRAL)


@pytest.mark.parametrize("version,encoding", [("AC1015", "gb18030"), ("AC1021", "utf-8"),
                                               ("AC1024", "utf-8"), ("AC1027", "utf-8"), ("AC1032", "utf-8")])
def test_dxf_version_selects_strict_decoder(version, encoding):
    base = vectors.write_dxf([], encoding).replace(b"AC1021", version.encode())
    assert _audit_dxf(base)["encoding"] == encoding
    for word in ("矿体", "中文", "矿"):
        data = base.replace(b"0\r\nEOF", b"999\r\n" + word.encode(encoding) + b"\r\n0\r\nEOF")
        detected = _audit_dxf(data)["encoding"]
        assert detected == encoding and word in data.decode(detected)
    with pytest.raises(UnicodeDecodeError):
        _audit_dxf(base + b"\x81")


def test_dxf_variable_boundaries_and_codepages():
    base = vectors.write_dxf([], "utf-8")
    units = b"9\r\n$INSUNITS\r\n70\r\n6\r\n"
    assert _audit_dxf(base.replace(b"70\r\n6", b"70\r\n06"))["insunits"] == 6
    for invalid in (b"", units * 2, units + b"9\r\n$INSUNITS\r\n", units.replace(b"70", b"1"),
                    units.replace(b"6", b"4"), units.replace(b"6", b"6.0")):
        with pytest.raises(ValueError, match="INSUNITS"):
            _audit_dxf(base.replace(units, invalid))
    page = b"9\r\n$DWGCODEPAGE\r\n3\r\n"
    for allowed in (b"ASCII", b"UTF-8", b"ANSI_936"):
        assert _audit_dxf(base.replace(units, units + page + allowed + b"\r\n"))["encoding"] == "utf-8"
    for invalid in (page[:-3], page + b"ANSI_1252\r\n", (page + b"ASCII\r\n") * 2):
        with pytest.raises(ValueError, match="DWGCODEPAGE"):
            _audit_dxf(base.replace(units, units + invalid))
    with pytest.raises(ValueError, match="DWGCODEPAGE"):
        _audit_dxf(vectors.write_dxf([], "gb18030").replace(b"ANSI_936", b"UTF-8"))
    with pytest.raises(ValueError, match="binary"):
        _audit_dxf(b"\0" + base)


def test_dxf_header_cannot_borrow_another_section_or_use_python_number_syntax():
    raw = vectors.write_dxf([], "utf-8")
    with pytest.raises(ValueError, match="HEADER"):
        _audit_dxf(raw.replace(b"0\r\nENDSEC\r\n", b"", 1))
    with pytest.raises(ValueError, match="group.code"):
        _audit_dxf(raw.replace(b"70\r\n6", b"7_0\r\n6"))
    with pytest.raises(ValueError, match="ACADVER"):
        _audit_dxf(raw.replace(b"1\r\nAC1021", b"3\r\nAC1021"))
    without_version = raw.replace(b"9\r\n$ACADVER\r\n1\r\nAC1021\r\n", b"")
    spoof = without_version.replace(b"2\r\nENTITIES", b"2\r\nENTITIES\r\n9\r\n$ACADVER\r\n1\r\nAC1032")
    assert _audit_dxf(spoof)["encoding"] == "gb18030"


def test_zone_bounds_are_opt_in_with_explicit_local_coordinates():
    zone = crs.SpatialReference(4528)
    p = (40500000, 4000000, 30)
    q = crs.reproject(p, zone, CENTRAL)
    assert q == pytest.approx((500000, 4000000, 30))
    for point, ref in ((p, zone), (q, CENTRAL)):
        assert crs.check_point(point, ref, strict_zone=True) == point
        report = crs.check_zone_bounds(point, ref)
        assert report["in_zone_bounds"] and report["central_meridian_deg"] == 120
        assert report["lon_deg"] == pytest.approx(120) and report["lat_deg"] == pytest.approx(36.130293)
        assert report["east_offset_from_cm_m"] == pytest.approx(0)
    for point in ((1, 1, 0), (900000, 4000000, 1), (500000, 1, 1)):
        assert crs.check_point(point, CENTRAL) == point
        assert not crs.check_zone_bounds(point, CENTRAL)["in_zone_bounds"]
        with pytest.raises(ValueError, match="zone"):
            crs.check_point(point, CENTRAL, strict_zone=True)
    local = crs.LocalEngineeringCRS(name="井下", origin_enr=q, rotation_deg=12, vertical_datum="矿山基准")
    assert local.unit == "metre" and local.axis_order == "E_N_Z_UP"
    assert crs.check_point((-12, 4, 5), local) == (-12, 4, 5)
    with pytest.raises(ValueError):
        crs.LocalEngineeringCRS("井下", scale_factor=0)
    with pytest.raises(ValueError):
        crs.reproject((1, 1, 0), local, CENTRAL)


def test_local_grid_does_not_claim_epsg_or_accept_angular_units(tmp_path):
    grid = crs.LocalEngineeringCRS("矿区", unit="m", origin_enr=[100, 200, 300])
    assert grid.xy_unit == "metre" and grid.origin_enr == (100, 200, 300)
    assert "horizontal_crs_epsg" not in grid.metadata()
    with pytest.raises(ValueError, match="linear"):
        crs.LocalEngineeringCRS("矿区", unit="degree")
    with pytest.raises(ValueError, match="EPSG"):
        crs.write_sidecar(tmp_path / "local.json", grid)
    with pytest.raises(ValueError):
        crs.assert_same_crs(grid, CENTRAL)
    with pytest.raises(ValueError):
        crs.check_point((0, 0, 0), grid, strict_zone=True)


def test_dtm_solid_orientation_and_readback_at_large_offset():
    points = (np.array(V) + [40500000, 4000000, 100]).tolist()
    raw = vectors.write_dtm("g", points, F, "ascii")
    assert b"closed=yes,direction=solid" in raw
    assert vectors.read_dtm(raw, "g", points, "ascii") == F
    with pytest.raises(ValueError, match="volume"):
        vectors.write_dtm("g", points, [face[::-1] for face in F], "ascii")
    with pytest.raises(ValueError, match="winding|direction"):
        vectors.write_dtm("g", points, [F[0][::-1], *F[1:]], "ascii")
    # The STR checksum only covers XY. Reflecting Z must still invalidate the signed volume.
    with pytest.raises(ValueError, match="volume"):
        vectors.read_dtm(raw, "g", [[x, y, -z] for x, y, z in points], "ascii")


@pytest.mark.parametrize("faces", [[F[0], F[0]], [F[0], F[0][::-1]], [[0, 0, 1]], [[-1, 1, 2]],
                                   [[0, 1, 5]], [[0, 1, 4]], [[0, 1, 2.0]], []])
def test_dtm_rejects_duplicate_degenerate_and_invalid_triangles(faces):
    with pytest.raises(ValueError):
        vectors.write_dtm("g", [*V, [2, 0, 0]], faces, "ascii")


def test_read_dtm_rejects_duplicate_faces_even_with_matching_neighbours():
    raw = (f"g.str,{vectors.surpac_xy_checksum(V)};algorithm=standard;fields=x,y\r\n"
           "0,0,0,0,END\r\nOBJECT,1,\r\n"
           "TRISOLATION,1,neighbours=yes,validated=true,closed=yes,direction=solid,algorithm=legacy\r\n"
           "1,1,2,3,2,2,2,\r\n2,1,2,3,1,1,1,\r\nEND\r\n").encode()
    with pytest.raises(ValueError, match="duplicate faces in DTM"):
        vectors.read_dtm(raw, "g", V, "ascii")


def test_dxf_disconnected_mesh_readback_without_synthetic_lines():
    points = V + (np.array(V) + 100).tolist()
    faces = F + (np.array(F) + 4).tolist()
    mesh = dict(kind="mesh", coordinates=points, faces=faces)
    label = dict(kind="mesh", vertex_count=len(points), faces=faces)
    raw = vectors.write_dxf([mesh, mesh], "utf-8")
    assert b"POLYLINE" not in raw and b"VERTEX" not in raw and raw.count(b"3DFACE") == 16
    assert vectors.read_dxf(raw, [label, label], "utf-8") == [points, points]
    for code in (b"10", b"13"):
        with pytest.raises(ValueError):
            vectors.read_dxf(raw.replace(code + b"\r\n0\r\n", code + b"\r\n8\r\n", 1), [label, label], "utf-8")
    with pytest.raises(ValueError):
        vectors.read_dxf(raw, [dict(label, vertex_count=9), label], "utf-8")
    with pytest.raises(ValueError):
        vectors.write_dxf([dict(mesh, coordinates=points + [[0, 9, 1]])], "utf-8")


def _document(unit, value, location):
    units = {"Cu": {"unit": unit, "role": "grade", "source": "lab"}}
    xyz = dict(x=500000, y=4000000, z=0)
    feature = dict(id="P", kind="point", coordinates=[list(xyz.values())], faces=[], semantic="ore",
                   geology={}, assays={})
    sample = {"hole_id": "H", "from": 0, "to": 1, "assays": {}}
    block = dict(xyz, id="B", dx=1, dy=1, dz=1, assays={})
    {"feature": feature, "drillhole": sample, "block": block}[location]["assays"]["Cu"] = value
    return dict(schema="geo-icd/v2", facets=facets_for(CENTRAL, source_sha256="a"*64, assay_units=units),
                features=[feature], blocks=[block], drillholes=dict(
                    collar=[dict(xyz, hole_id="H", length=2)], survey=[], assay=[sample], geology=[]))


@pytest.mark.parametrize("where", ["feature", "drillhole", "block"])
@pytest.mark.parametrize("unit,limit,bad", [("percent", 100, 105), ("percent", 100, 300),
                                             ("fraction", 1, 1.01), ("g/t", 1_000_000, 2_000_000)])
def test_geo_icd_grade_limits_in_all_assay_locations(where, unit, limit, bad):
    for value in (0, limit):
        assert validate(_document(unit, value, where))[1] == CENTRAL
    for value in (-1, bad):
        doc = _document(unit, value, where)
        with pytest.raises(ValueError, match="grade"):
            export_bundle(doc, "dmine")
        if where != "feature":
            with pytest.raises(ValueError, match="grade"):
                formats.validate_tables(doc["drillholes"], doc["blocks"], CENTRAL,
                                        {"Cu": {"unit": unit, "role": "grade"}})

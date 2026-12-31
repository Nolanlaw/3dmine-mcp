"""Chapter 14 of the 3DMine audit. Each pytest item corresponds to one MR, A or B oracle."""

from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from dmine_agent import protocol_fsm, sdk, surfaces
from dmine_agent.executors import native_workspace
from dmine_agent.headless import blk_parser, crs_guard, geostat_cross as geo
from dmine_agent.headless import mdb_drillhole as drill, mesh_firewall, modeling, topic_audit
from dmine_agent.headless.mdb_drillhole import Interval, Station
from dmine_agent.interchange import formats, vectors
from dmine_agent.qa.metamorphic_suite import FACES as BOX_FACES, box, run_suite


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / ".wave1/demo"
TOPICS = ROOT / ".wave2/demo-topics"


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11, equal_nan=False)


def _assert_rejected(operation, *args, **kwargs):
    """The audit accepts ValueError, a blocked receipt or an explicit negative verdict."""
    try:
        result = operation(*args, **kwargs)
    except ValueError:
        return
    assert isinstance(result, dict) and (result.get("status") == "blocked" or result.get("ok") is False), result


def test_mr_six_metamorphic_relations():
    assert len(run_suite()) == 6


# Resources and drillholes

BLOCK = dict(id="A", x=1, y=1, z=1, dx=1, dy=1, dz=1, SG=2, volume_m3=1, grade=10)


def _resource(rows, unit="percent", cutoff=0):
    evidence = dict.fromkeys(
        ("density_basis", "classification_basis", "economic_extraction_basis", "competent_person"), "fixture"
    )
    return geo.resource_audit(rows, standard="JORC 2012", category="Measured", evidence=evidence,
                              grade_unit=unit, cutoff=cutoff)


@pytest.mark.parametrize(("unit", "grade"), [
    pytest.param("percent", 10, id="A-unit-percent"),
    pytest.param("fraction", .1, id="A-unit-fraction"),
    pytest.param("g/t", 100_000, id="A-unit-g/t"),
])
def test_contained_metal_at_cutoff(unit, grade):
    report = _resource([BLOCK | {"grade": grade}], unit, cutoff=grade)
    _close(report["contained_metal_tonnes"], .2)


@pytest.mark.parametrize(("rows", "unit"), [
    pytest.param([BLOCK | {"SG": 0}], "percent", id="A-sg"),
    pytest.param([BLOCK | {"grade": 2_000_000}], "g/t", id="A-gt"),
    pytest.param([BLOCK, BLOCK], "percent", id="A-id"),
    pytest.param([BLOCK, BLOCK | {"id": "B"}], "percent", id="A-xyz"),
    pytest.param([BLOCK, BLOCK | dict(id="B", parent="A", dx=.5, dy=.5, dz=.5, volume_m3=.125)],
                 "percent", id="A-parent"),
    pytest.param([BLOCK | {"category": "Inferred"}], "percent", id="A-class"),
    pytest.param([BLOCK | {"volume_m3": 2}], "percent", id="A-dims"),
])
def test_reject_invalid_resource_blocks(rows, unit):
    _assert_rejected(_resource, rows, unit)


def test_a_touch_adjacent_blocks_both_contribute():
    _close(_resource([BLOCK, BLOCK | dict(id="B", x=2)])["tonnes"], 4)


def test_a_arc_quarter_turn():
    trace = drill.minimum_curvature([0, 0, 0], [Station(0, 90, -90), Station(100, 90, 0)])
    _close(trace[-1]["enr"], [200 / math.pi, 0, -200 / math.pi])


def test_a_180_ambiguous_reversal():
    _assert_rejected(drill.minimum_curvature, [0, 0, 0], [Station(0, 0, 0), Station(1, 180, 0)])


def test_a_comp_zero_missing_and_gap_lengths():
    intervals = [Interval(0, 1, -99), Interval(1, 2, 0), Interval(2, 3, None), Interval(4, 5, 10)]
    row = drill.composite(intervals, 5)[0]
    fields = ("grade", "sampled_length", "missing_grade_length", "gap_length")
    _close([row[key] for key in fields], [5, 2, 2, 1])


def test_a_gap_clipped_to_requested_domain():
    issues = drill.interval_issues([Interval(0, 1), Interval(6, 7)], start=2, end=5)
    assert issues["gaps"] == [(2, 5)]


@pytest.mark.parametrize("intervals", [
    pytest.param([Interval(0, 1, 1), Interval(.9, 2, 3)], id="A-overlap"),
    pytest.param([Interval(0, 1, -999), Interval(1, 2, 10)], id="A-sentinel"),
])
def test_reject_invalid_composites(intervals):
    _assert_rejected(drill.composite, intervals, 2)


def test_a_smalloverlap_never_double_counts_length():
    try:
        rows = drill.composite([Interval(0, 1, 1), Interval(.99999995, 2, 3)], 2)
    except ValueError:
        return
    _close(rows[0]["sampled_length"], 2)


def test_a_emptymdb_virtual_reader_blocks_empty_collars(tmp_path):
    virtual = tmp_path / "mem.mdb"
    tables = {name: {"rows": []} for name in ("定位表", "测斜表", "化验表", "岩性表", "组合样表")}
    with sdk.Workspace(tmp_path) as workspace:
        workspace._assets["db"] = sdk._Asset(virtual, sdk.DataBinding("mdb", "0" * 64))
        plan = sdk.MineClient(workspace).plan("test").add(
            "a", "drillhole.mdb_audit@1", inputs={"mdb_ref": "db"}
        ).as_dict()
        with patch.object(workspace, "path_for", return_value=virtual) as resolve, \
                patch.object(drill, "read_mdb", return_value=tables) as read:
            result = workspace.run(plan)
        resolve.assert_called_once_with("db", "mdb")
        read.assert_called_once_with(virtual)
        assert result["status"] == "blocked"
        assert result["outputs"]["a"]["audit"]["empty_collars"] is True
        with pytest.raises(PermissionError, match="^workspace asset changed after registration$"):
            workspace.run(plan)


def test_a_dl_missing_detection_limit():
    result = surfaces.ToolService(None).call("dmine_drillhole_composite", {
        "length": 1, "intervals": [dict(start=0, end=1, grade="<DL")],
    })
    assert result["status"] in ("blocked", "error")


# Variograms

POINTS = [[0, 0, 0], [1, 0, 0], [3, 0, 0]]
LAGS = np.arange(7., 11.)
GAMMA = .3 + 2.7 * (1.5 * LAGS / 12 - .5 * (LAGS / 12) ** 3)
PAIRS = np.array([1, 4, 9, 16])


def test_a_matheron_pair_sum():
    bins = geo.experimental_variogram(POINTS, [2, 4, 10], bins=3)
    assert sum(row["pairs"] * row["gamma"] for row in bins) == 52


def _fit(values):
    rows = [dict(lag=x, gamma=y, pairs=n) for x, y, n in zip(LAGS, values, PAIRS, strict=True)]
    return geo.fit_variogram(rows, "spherical")


def test_a_fit_spherical_range():
    assert abs(_fit(GAMMA)["variogram"]["range"] - 12) < 1e-4


def test_a_wrmse_normalizes_by_total_pair_weight():
    observed = GAMMA + [.1, 0, .2, 0]
    fit = _fit(observed)
    error = geo.Variogram(**fit["variogram"]).semivariance(LAGS) - observed
    _close(fit["weighted_rmse"], np.sqrt(np.average(error ** 2, weights=PAIRS)))


# Coordinate systems, interchange and the ten native Wave 2 examples

REFERENCE = crs_guard.SpatialReference(4549)
NATIVE_FILES = (
    "metal-blocks.blk", "metal-orebody.3dm", "pit-blocks.blk", "pit-shells.3dm",
    "ring-orebody.3dm", "ring-tunnel.3dm", "ug-centerlines.3ds", "ug-development.3dm",
    "ug-schedule.3ds", "vent-network.3ds",
)


def test_a_zone_remove_false_easting_prefix():
    result = crs_guard.reproject([40_500_000, 4_000_000, 30], crs_guard.SpatialReference(4528), REFERENCE)
    _close(result, [500_000, 4_000_000, 30])


def _audit_dxf(raw):
    with patch.object(Path, "read_bytes", return_value=raw):
        return crs_guard.audit_dxf(ROOT / "mem.dxf", REFERENCE)


def test_a_dxf8_utf8_round_trip():
    assert _audit_dxf(vectors.write_dxf([], "utf-8"))["encoding"] == "utf-8"


@pytest.mark.parametrize(("old", "new"), [
    pytest.param(b"70\r\n6", b"70\r\n4", id="A-DXFmm"),
    pytest.param(b"0\r\nENDSEC", b"9\r\n$INSUNITS\r\n0\r\nENDSEC", id="A-DXFdup"),
])
def test_dxf_rejects_invalid_units(old, new):
    raw = vectors.write_dxf([], "utf-8")
    assert old in raw
    _assert_rejected(_audit_dxf, raw.replace(old, new, 1))


def test_a_fixtures_native_inventory():
    files = sorted(p.name for p in TOPICS.iterdir() if p.suffix in (".3dm", ".blk", ".3ds"))
    assert len(files) == 10
    assert files == list(NATIVE_FILES)


@pytest.mark.parametrize("name", NATIVE_FILES, ids=lambda name: f"A-{name}")
def test_native_file_format(name):
    assert blk_parser.audit_native(TOPICS / name)["format"]


def test_a_3ds_bounds_match_string_coordinates():
    path = DEMO / "08_矿体线.3ds"
    points = np.vstack(modeling.strings(path))
    _close(blk_parser.audit_native(path)["xyz_bounds"], [points.min(axis=0), points.max(axis=0)])


def test_a_3dmreal_binary_header_size():
    assert blk_parser.audit_native(DEMO / "07_矿体.3dm")["decoded_bytes"] == 29


def test_a_vent_snapped_network_balances():
    report = topic_audit.audit_ventilation(TOPICS / "vent-network.3ds", snap_m=.002)
    assert report["max_internal_residual_m3_s"] == 0


def test_a_schedule_alignment_length():
    report = topic_audit.audit_schedule(TOPICS / "ug-schedule.3ds")
    _close(report["total_alignment_length_m"], 1662.187824796)


def test_a_icd_rejects_duplicate_records_and_impossible_grade():
    station = dict(hole_id="H", depth=0, azimuth=0, dip=-90)
    assay = {"hole_id": "H", "from": 0, "to": 1, "assays": {"Cu": 105}}
    tables = {
        "collar": [dict(hole_id="H", x=500_000, y=4_000_000, z=0, length=2)],
        "survey": [station, station], "assay": [assay, assay], "geology": [],
    }
    _assert_rejected(formats.validate_tables, tables, [], REFERENCE, {"Cu": {"role": "grade", "unit": "percent"}})


def test_a_text_zero_grade_survives_sentinel_filter():
    with patch.object(Path, "open", return_value=StringIO("X,Y,Z,TFe\n0,1,2,-99\n1,2,3,0\n")):
        result = blk_parser.block_text_stats(ROOT / "x.csv")
    assert result["statistics"]["tfe"] == dict(count=1, missing=1, min=0, max=0, mean=0)


def test_a_trunc_block_dictionary_requires_142_bytes():
    path = DEMO / "02_块体模型.blk"
    assert blk_parser.block_header(path)["decoded_bytes"] == 142
    with patch.object(Path, "open", return_value=BytesIO(path.read_bytes()[:141])):
        _assert_rejected(blk_parser.block_header, path)


# Reserve grids

VERTICES = np.vstack([np.zeros(3), np.eye(3)])
FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
ORE = [1, 1, 1, 1, 1, 1, 10, 2, "ore"]


def _mesh(vertices=VERTICES, faces=FACES):
    return {"vertices": vertices.tolist(), "faces": faces.tolist()}


def _grid(rows, *, divisions=1, density=2.7, copies=1):
    shells = [_mesh(10 * VERTICES)] * copies
    return topic_audit.audit_reserve_grid(rows, shells, divisions=divisions, ore_label="ore", default_density=density)


@pytest.mark.parametrize("second", [
    pytest.param([2, 1, 1, 1, 1, 1, 10, 2, "non-ore"], id="A-label"),
    pytest.param([0, 10, 1, 1, 1, 1, 10, 2, "ore"], id="A-tangent"),
])
def test_only_interior_ore_contributes(second):
    _close(_grid([ORE, second])["ore_tonnes"], 2)


def test_a_n_reject_fractional_divisions():
    _assert_rejected(_grid, [ORE], divisions=1.5)


def test_a_den_reject_negative_default_density():
    waste = [2, 1, 1, 1, 1, 1, 5, 0, "waste"]
    _assert_rejected(_grid, [ORE, waste], density=-10)


def test_a_union_duplicate_shells_cannot_double_volume():
    try:
        report = _grid([ORE], copies=2)
    except ValueError:
        return
    _close(report["volume_m3"], 1)


# Mesh topology, CAD exchange and model readbacks

SECTION = np.array([[.8, .2, 0], [0, .2, 0], [0, .2, .8]])
TRIANGLE = {"vertices": [[0, 0, 0], [2, 0, 0], [0, 2, 0]], "faces": [[0, 1, 2]]}


def test_b_open_missing_tetrahedron_face():
    assert not mesh_firewall.audit_mesh(VERTICES, FACES[:3])["ok"]


def test_b_void_winding_alternates_with_nesting_depth():
    points = np.vstack([10 * VERTICES, 5 * VERTICES + .1, VERTICES + .5])
    faces = np.vstack([FACES, FACES + 4, FACES + 8])
    repaired = mesh_firewall.repair_winding(points, faces)
    report = mesh_firewall.audit_mesh(points, repaired)
    _close(report["component_signed_volumes"], np.array([1000, -125, 1]) / 6)


def test_b_sliver_intersecting_thin_tetrahedra():
    thin = np.array([[0, 0, 0], [10_000, .001, 0], [8000, -.001, 0], [3000, 0, .001]])
    points = np.vstack([thin, thin * [-1, 1, 1] + [10_500, 0, .0001]])
    faces = np.vstack([FACES[:, ::-1], FACES + 4])
    assert not mesh_firewall.audit_mesh(points, faces)["ok"]


def test_b_solid_single_triangle_cannot_claim_closed_volume():
    surface = _mesh(faces=FACES[-1:]) | dict(closed=True, volume_m3=1 / 6)
    _assert_rejected(topic_audit.audit_topic_geometry, {"schema": "dmine-topic-geometry/v1", "surfaces": [surface]})


def test_b_dtm_reject_duplicate_triangle_on_export():
    _assert_rejected(vectors.write_dtm, "g1", VERTICES.tolist(), [FACES[0].tolist()] * 2, "ascii")


def test_b_dtmdup_reject_duplicate_terrain_face():
    repeated = TRIANGLE | {"faces": TRIANGLE["faces"] * 2}
    _assert_rejected(modeling.terrain, TRIANGLE["vertices"], repeated)


def test_b_dtmok_ascii_topology_round_trip():
    points, faces = VERTICES.tolist(), FACES.tolist()
    data = vectors.write_dtm("g", points, faces, "ascii")
    assert vectors.read_dtm(data, "g", points, "ascii") == faces


def test_b_poly_mesh_dxf_has_no_polyline_entity():
    feature = dict(kind="mesh", coordinates=VERTICES.tolist(), faces=FACES.tolist())
    assert b"POLYLINE" not in vectors.write_dxf([feature], "utf-8")


def test_b_section_reject_incomplete_slice():
    _assert_rejected(modeling.section, _mesh(), [SECTION])


def test_b_sectionok_closed_slice_matches_shell():
    closed = np.vstack([SECTION, SECTION[0]])
    _close(modeling.section(_mesh(), [closed])["hausdorff_m"], 0)


def test_b_cover_duplicate_half_does_not_cover_pit():
    ground = {"vertices": [[0, 0, 5], [1, 0, 5], [0, 2, 5]], "faces": [[0, 1, 2]] * 2}
    _assert_rejected(topic_audit.audit_pit_excavation, TRIANGLE, ground)


def test_b_pitok_uniform_five_metre_cut():
    ground = TRIANGLE | {"vertices": [[0, 0, 5], [2, 0, 5], [0, 2, 5]]}
    report = topic_audit.audit_pit_excavation(TRIANGLE, ground)
    _close(report["terrain_referenced_net_cut_m3"], 10)


def test_b_hit_shared_alignment_vertex_counts_once():
    line = {"vertices": [[.25, .25, -1], [.25, .25, 0], [.25, .25, 1]], "closed": False}
    report = topic_audit.audit_alignment_intersections([line], [TRIANGLE])
    assert report["transverse_boundary_intersections"] == 1


def _bench_rings(points):
    return [points[[0, 1, 2, 3, 0]], points[[4, 5, 6, 7, 4]]]


def test_b_bench_reject_disconnected_component():
    points = box()
    slope = _mesh(np.vstack([points, VERTICES + 9]), np.vstack([BOX_FACES[4:], FACES + 8]))
    _assert_rejected(modeling.bench, slope, _bench_rings(points))


def test_b_benchok_capped_volume():
    points = box()
    report = modeling.bench(_mesh(points, BOX_FACES[4:]), _bench_rings(points))
    _close(report["earthwork_envelope_m3"], 24)


def test_b_bowtie_reject_self_crossing_contour():
    _assert_rejected(mesh_firewall.normalize_contour, [[0, 0], [1, 1], [0, 1], [1, 0]])


def test_b_ring_remove_repeated_closure_point():
    assert len(mesh_firewall.normalize_contour([[0, 0], [1, 0], [0, 1], [0, 0]])) == 3


def test_b_tunnel_reject_negative_native_volume():
    _assert_rejected(modeling.tunnel, _mesh() | {"closed": True}, {"native_volume_m3": -1})


def test_b_tunnelok_independent_volume():
    result = modeling.tunnel(_mesh() | {"closed": True}, {"native_volume_m3": 1 / 6})
    _close(result["independent_volume_m3"], 1 / 6)


# Kriging, inverse distance weighting and swaths

SCALES = (1e-12, 1, 1e12)
GRADES = [10, 20, 40]
MIDPOINT = [[.5, 0, 0]]


def _krige(scale, target):
    model = geo.Variogram("spherical", .25 * scale, .75 * scale, 10)
    return geo.ordinary_kriging(POINTS, GRADES, target, model)


@pytest.mark.parametrize("scale", SCALES, ids=lambda k: f"B-point{k}")
def test_kriging_exact_at_sample(scale):
    result = _krige(scale, POINTS[:1])
    _close(result["estimate"], 10)
    _close(result["KE"], 1)


@pytest.mark.parametrize("scale", SCALES, ids=lambda k: f"B-scale{k}")
def test_kriging_midpoint_invariant_to_sill_scale(scale):
    result = _krige(scale, MIDPOINT)
    _close([result["estimate"], result["KE"], result["R"]],
           [18.43487953625244, .5868098697211717, .8981982241233561])


def test_b_discrete_two_sample_support():
    _close(_krige(1, POINTS[:2])["estimate"], 15)


def test_b_ill_nearly_coincident_samples():
    points = [[0, 0, 0], [1e-15, 0, 0], [.001, 0, 0]]
    model = geo.Variogram("spherical", 0, 1, 100)
    try:
        result = geo.ordinary_kriging(points, [0, 100, 50], [[.0005, 0, 0]], model)
    except ValueError:
        return
    _close(result["estimate"], 75.000000001275)


def test_b_neg_total_negative_weight():
    result = geo.ordinary_kriging(POINTS, GRADES, MIDPOINT, geo.Variogram("spherical", 0, 1, 10))
    _close(result["negative_weight_total"], .00126747189518853)


def test_b_nugget_variance_of_two_point_support():
    result = geo.ordinary_kriging(POINTS[:2], [0, 10], POINTS[:2], geo.Variogram("spherical", 1, 0, 1))
    _close(result["support_variance"], .5)


def test_b_idw_two_equally_distant_neighbors():
    _close(geo.idw(POINTS, GRADES, MIDPOINT, neighbors=2), [15])


def test_b_duplicate_idw_rejects_coincident_samples():
    _assert_rejected(geo.idw, [POINTS[0]] * 2, [1, 2], POINTS[:1])


def test_b_swath_conserves_counts_and_observed_grades():
    axes = geo.swath_compare(POINTS, [2, 4, 10], POINTS, [5, 6, 7], bins=3)
    assert axes
    for bins in axes.values():
        assert sum(row["observed_n"] for row in bins) == 3
        _close(sum(row["observed_n"] * (row["observed"] or 0) for row in bins), 16)


# Native reserves, plan compilation and the protocol state machine

FIELDS = dict(density_field="SG", category_field="type", ore_label="ore", grade_field="TFe")


def _receipt(grade, metal):
    report = dict(schema="dmine-reserves/v1", volume_m3=5, ore_tonnes=10, other_tonnes=0,
                  grade_percent=grade, metal_tonnes=metal)
    with (
        patch.object(Path, "read_bytes", return_value=json.dumps(report).encode()),
        patch.object(Path, "is_file", return_value=True),
        patch.object(native_workspace, "is_link", return_value=False),
    ):
        return native_workspace._reserve_receipt(ROOT / "mem.json")


def test_b_receipt_balanced_metal():
    _close(_receipt(2, .2)["metal_tonnes"], .2)


@pytest.mark.parametrize(("grade", "metal"), [
    pytest.param(125, 12.5, id="B-grade"),
    pytest.param(2, 100, id="B-metal"),
])
def test_reject_impossible_reserve_receipt(grade, metal):
    _assert_rejected(_receipt, grade, metal)


def test_b_wire_reserve_payload_layout():
    data = native_workspace._reserve_payload(FIELDS | {"solid_ref": _mesh()})
    assert len(data) == 440
    assert struct.unpack_from("<III", data) == (0x31535244, 4, 4)
    assert struct.unpack_from("<4i", data, 376) == (3, 0, 2, 1)


def test_b_plan_reserves_require_crs():
    with sdk.Workspace(executors=[SimpleNamespace(route=sdk.Route.L1)]) as workspace:
        workspace._assets["m"] = sdk._Asset(ROOT / "mem.json", sdk.DataBinding("mesh", "0" * 64))
        inputs = FIELDS | {"solid_ref": "m", "ui_tree_revision": 1}
        plan = sdk.MineClient(workspace).plan("op").add("r", "bridge.block_reserves@1", inputs=inputs)
        receipt = workspace.compile(plan.as_dict()).receipt()
        assert receipt["status"] == "blocked"
        assert receipt["elicitation"][0]["field"] == "spatial_reference"


def test_b_fsm_reachable_states():
    report = protocol_fsm.verify()
    keys = ("states", "transitions", "terminal_states", "invariant_violations")
    assert [report[key] for key in keys] == [130, 212, 7, 0]


def test_b_optimized_detects_invalid_commit_without_asserts():
    scope = vars(protocol_fsm).copy()
    source = Path(protocol_fsm.__file__).read_text(encoding="utf-8")
    exec(compile(source, "<fsm>", "exec", optimize=1), scope)
    state = scope["State"]
    original = scope["successors"]

    def successors(current):
        if current == state():
            return [("Bad", state(phase=("COMMITTED", "ABORTED")))]
        return original(current)

    scope["successors"] = successors
    try:
        report = scope["verify"]()
    except (AssertionError, ValueError, RuntimeError):
        return
    assert report["invariant_violations"] > 0

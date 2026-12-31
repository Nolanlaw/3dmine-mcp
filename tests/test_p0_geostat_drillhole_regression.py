"""Wave 1 mining audit oracles for geostatistics, drillholes and reporting."""

import math
from pathlib import Path
import warnings

import numpy as np
import pytest
from scipy.linalg import LinAlgWarning

from dmine_agent.headless import geostat_cross as g
from dmine_agent.headless import mdb_drillhole as d
from dmine_agent.headless.mdb_drillhole import Interval, Station
from dmine_agent.qa.metamorphic_suite import RELATIONS


POINTS = [[0, 0, 0], [1, 0, 0], [3, 0, 0]]
GRADES = [10, 20, 40]
MID = [[0.5, 0, 0]]
MODEL = g.Variogram("spherical", 0, 1, 10)


@pytest.mark.parametrize("relation", RELATIONS, ids=[f"MR{i}" for i in range(1, 7)])
def test_metamorphic_regression(relation):
    assert relation()


def test_a01_matheron():
    lags = g.experimental_variogram(POINTS, [2, 4, 10], bins=3)
    assert sum(r["pairs"] for r in lags) == 3
    assert sum(r["pairs"] * r["gamma"] for r in lags) == 52


def _fit(lag, gamma, pairs, model="spherical"):
    return g.fit_variogram([dict(lag=x, gamma=y, pairs=n) for x, y, n in zip(lag, gamma, pairs)], model)


LAGS = np.arange(7., 11.)
GAMMA = .3 + 2.7 * (1.5 * LAGS / 12 - .5 * (LAGS / 12) ** 3)
PAIRS = [1, 4, 9, 16]


def test_a02_spherical_profile_escapes_saturated_initial_range():
    fit = _fit(LAGS, GAMMA, PAIRS)
    params = fit["variogram"]
    assert abs(params["range"] - 12) < 1e-4
    assert [params["nugget"], params["partial_sill"]] == pytest.approx([.3, 2.7], abs=1e-6)
    assert fit["range_identifiable"] is True and fit["pure_nugget"] is False
    assert fit["fit_diagnostics"]["jacobian_rank"] == 3
    assert fit["weighted_rmse"] < 1e-9


def test_a03_wrmse_uses_total_pair_weight():
    observed = GAMMA + [.1, 0, .2, 0]
    fit = _fit(LAGS, observed, PAIRS)
    err = g.Variogram(**fit["variogram"]).semivariance(LAGS) - observed
    assert fit["weighted_rmse"] == float(np.sqrt(np.average(err ** 2, weights=PAIRS)))


@pytest.mark.parametrize("model", ["spherical", "exponential"])
def test_a04_pure_nugget_does_not_identify_a_range(model):
    fit = _fit(LAGS, [3] * 4, PAIRS, model)
    assert fit["pure_nugget"] is True
    assert fit["range_identifiable"] is False
    assert fit["variogram"]["partial_sill"] == 0
    assert fit["weighted_rmse"] == 0
    assert fit["fit_diagnostics"]["jacobian_rank"] < 3


def test_a04_negligible_structure_and_single_unsaturated_lag():
    nearly_flat = 1.5 + 1e-7 * (1.5 * LAGS / 12 - .5 * (LAGS / 12) ** 3)
    fit = _fit(LAGS, nearly_flat, PAIRS)
    assert fit["pure_nugget"] and not fit["range_identifiable"]
    plateau = _fit(LAGS, [2.95, 3, 3, 3], PAIRS)
    assert not plateau["range_identifiable"]


def test_b21_b22_kriging_scale_and_exact_interpolation():
    predictions = []
    for k in (1e-12, 1, 1e12):
        model = g.Variogram("spherical", .25 * k, .75 * k, 10)
        exact = g.ordinary_kriging(POINTS, GRADES, POINTS[:1], model)
        assert [exact[key] for key in ("estimate", "variance", "KE", "R")] == [10, 0, 1, 1]
        assert exact["weights"] == [1, 0, 0] and exact["residual_norm"] == 0
        result = g.ordinary_kriging(POINTS, GRADES, MID, model)
        assert result["slope_of_regression"] == result["R"]
        assert 1 <= result["condition_number"] <= 1e12 and 0 <= result["residual_norm"] < 1e-12
        values = [result[key] for key in ("estimate", "KE", "R")]
        assert values == pytest.approx([18.43487953625244, .5868098697211717, .8981982241233561])
        predictions.append(values + result["weights"])
    assert predictions[0] == predictions[1] == predictions[2]


def test_b23_rejects_near_coincident_and_ill_conditioned_samples():
    with pytest.raises(ValueError, match="ill-conditioned kriging system"):
        g.ordinary_kriging([[0, 0, 0], [1e-15, 0, 0], [.001, 0, 0]], [0, 100, 50],
                           [[.0005, 0, 0]], g.Variogram("spherical", 0, 1, 100))
    with pytest.raises(ValueError, match="ill-conditioned kriging system"):
        g.ordinary_kriging(POINTS, GRADES, MID, g.Variogram("spherical", 0, 1, 1e14))


@pytest.mark.parametrize("failure", ["warning", "nonfinite", "bias", "residual", "weight_l1"])
def test_b23_solver_diagnostics_cannot_be_ignored(monkeypatch, failure):
    solve = g.solve

    def faulty_solver(*args, **kwargs):
        result = solve(*args, **kwargs)
        if failure == "warning":
            warnings.warn("unstable solve", LinAlgWarning)
        elif failure == "nonfinite":
            result[0] = np.inf
        elif failure == "bias":
            result[0] += 1
        elif failure == "residual":
            result[-1] += 1
        else:
            result[:2] += [1e5, -1e5]
        return result

    monkeypatch.setattr(g, "solve", faulty_solver)
    reason = {"warning": "unstable solve", "nonfinite": "nonfinite", "bias": "unstable weights",
              "residual": "residual", "weight_l1": "unstable weights"}[failure]
    with pytest.raises(ValueError, match=f"ill-conditioned kriging system .*{reason}"):
        g.ordinary_kriging(POINTS, GRADES, MID, MODEL)


def test_b24_signed_weights_and_discrete_nugget():
    pred = g.ordinary_kriging(POINTS, GRADES, MID, MODEL)
    assert pred["negative_weights"] == 1
    assert min(pred["weights"]) == pytest.approx(-.00126747189518853, abs=1e-13)
    assert pred["negative_weight_total"] == pytest.approx(.00126747189518853, abs=1e-13)
    assert sum(pred["weights"]) == pytest.approx(1)
    pure = g.ordinary_kriging(POINTS[:2], [0, 10], POINTS[:2], g.Variogram("spherical", 1, 0, 1))
    assert pure["support_variance"] == .5
    block = g.ordinary_kriging(POINTS, GRADES, POINTS[:2], g.Variogram("spherical", .25, .75, 10))
    assert block["estimate"] == pytest.approx(15)


@pytest.mark.parametrize("fn,args", [(g.experimental_variogram, ()), (g.idw, (MID,)),
                                     (g.ordinary_kriging, (MID, MODEL))])
def test_sample_sentinel_is_explicit_and_duplicates_rejected(fn, args):
    with pytest.raises(ValueError, match="missing sentinel grade"):
        fn(POINTS[:2], [-99, 1], *args)
    with pytest.raises(ValueError, match="missing sentinel grade"):
        fn(POINTS[:2], [999, 1], *args, sentinel=999)
    assert fn(POINTS[:2], [-99, 1], *args, allow_negative=True)
    with pytest.raises(ValueError, match="duplicate sample locations"):
        fn([POINTS[0]] * 2, [1, 2], *args)


@pytest.mark.parametrize("shift", [0, 5e-13])
def test_idw_and_kriging_retain_ties_independently_of_order(shift):
    p = [[0, 0, 0], [1 + shift, 0, 0]]
    results = []
    for step in (1, -1):
        points, grades = p[::step], [0, 100][::step]
        ok = g.ordinary_kriging(points, grades, MID, MODEL, neighbors=1)
        assert len(ok["weights"]) == 2
        results.append([g.idw(points, grades, MID, neighbors=1)[0], ok["estimate"]])
    assert results[0] == results[1]
    assert results[0] == pytest.approx([50, 50], abs=1e-9)
    assert g.idw(POINTS, GRADES, MID, neighbors=2) == [15]


def test_swaths_conserve_counts_and_accept_independent_weights():
    raw = g.swath_compare(POINTS, [2, 4, 10], POINTS, [5, 6, 7], bins=3)
    for rows in raw.values():
        assert sum(row["observed_n"] for row in rows) == 3
        assert sum(row["observed_n"] * (row["observed"] or 0) for row in rows) == pytest.approx(16)
    weighted = g.swath_compare(POINTS[:2], [0, 100], POINTS[:2], [4, 12], bins=1,
                                observed_weights=[9, 1], estimated_weights=[1, 3])
    for rows in weighted.values():
        assert rows[0]["observed"] == rows[0]["estimated"] == 10
        assert rows[0]["bias"] == 0
    with pytest.raises(ValueError):
        g.swath_compare(POINTS, GRADES, POINTS, GRADES, observed_weights=[1, -2, 3])


BLOCK = dict(id="A", x=1, y=1, z=1, dx=1, dy=1, dz=1, SG=2, volume_m3=1, grade=10)
EVIDENCE = dict(density_basis="measured dry", classification_basis="fixture",
                economic_extraction_basis="shell", competent_person="fixture")


def _audit(blocks, *, standard="JORC 2012", category="Measured", evidence=EVIDENCE, **kwargs):
    return g.resource_audit(blocks, standard=standard, category=category, evidence=evidence, **kwargs)


def test_a16_a18_double_count_and_dimensions():
    for second in (BLOCK | {"x": 2}, BLOCK | {"id": "B"}, BLOCK | {"id": "B", "x": 1.9},
                   BLOCK | dict(id="B", parent="A", dx=.5, dy=.5, dz=.5, volume_m3=.125),
                   BLOCK | dict(id="C", dx=.5, dy=.5, dz=.5, volume_m3=.125, z=1.2)):
        with pytest.raises(ValueError, match="duplicate|overlap|parent"):
            _audit([BLOCK, second])
    for change in (dict(volume_m3=2), dict(dx=0), dict(dy=-1), dict(dz=math.inf), dict(x=math.nan)):
        with pytest.raises(ValueError):
            _audit([BLOCK | change])


def test_a17_face_edge_and_corner_contacts_and_volume_tolerance():
    for offset in (dict(x=2), dict(x=2, y=2), dict(x=2, y=2, z=2), dict(x=2 - 5e-10)):
        result = _audit([BLOCK, BLOCK | {"id": "B"} | offset])
        assert result["tonnes"] == 4
    with pytest.raises(ValueError, match="overlap"):
        _audit([BLOCK, BLOCK | dict(id="B", x=2 - 2e-9)])


def test_a17_large_grid_and_cross_partition_overlap():
    rows = [BLOCK | dict(id=i, x=i % 40, y=i // 40 % 25, z=i // 1000) for i in range(20_000)]
    assert _audit(rows)["tonnes"] == 40_000
    rows[-1].update(x=19.75, y=10, z=10)
    with pytest.raises(ValueError, match="overlap"):
        _audit(rows)


@pytest.mark.parametrize("unit,upper", [("percent", 100), ("fraction", 1), ("g/t", 1_000_000)])
def test_a19_a20_grade_units_mass_conservation_and_cutoff(unit, upper):
    grade = upper / 10
    included = _audit([BLOCK | dict(grade=grade)], grade_unit=unit, cutoff=grade)
    assert included["contained_metal_tonnes"] == pytest.approx(.2)
    assert included["arithmetic_status"] == "passed"
    assert included["reporting_readiness"] == "arithmetic_and_evidence_check_only"
    full = _audit([BLOCK | dict(grade=upper)], grade_unit=unit)
    assert full["contained_metal_tonnes"] == full["tonnes"] == 2
    invalid = _audit([BLOCK | dict(grade=2 * upper)], grade_unit=unit)
    assert invalid["status"] == invalid["arithmetic_status"] == invalid["reporting_readiness"] == "blocked"
    assert invalid["tonnes"] is invalid["contained_metal_tonnes"] is None


def test_a20_nonfinite_or_overflowed_mass_cannot_be_reported():
    with pytest.raises(ValueError, match="mass balance"):
        _audit([dict(volume_m3=2, SG=1e308, grade=50)])
    with pytest.raises(ValueError, match="tonnage overflow"):
        _audit([dict(volume_m3=1, SG=1e308, grade=50)] * 2)


@pytest.mark.parametrize("ore,other", [("矿", "非矿"), ("ore", "non-ore")])
def test_a21_grid_exact_ore_classification_matches_resource_audit(ore, other):
    from dmine_agent.headless.topic_audit import audit_reserve_grid

    shell = dict(vertices=[[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]],
                 faces=[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    rows = [[1, 1, 1, 1, 1, 1, 10, 2, ore], [2, 1, 1, 1, 1, 1, 10, 2, other]]
    grid = audit_reserve_grid(rows, [shell], divisions=1, ore_label=ore, default_density=2.7)
    assert grid["ore_tonnes"] == _audit([BLOCK])["tonnes"] == 2
    assert grid["other_tonnes"] == 2


@pytest.mark.parametrize("field", ["SG_unit", "density_unit"])
def test_a22_density_units_and_coverage(field):
    for unit in ("sg", "dimensionless", "t/m3", "g/cm3"):
        assert _audit([BLOCK | {field: unit}])["tonnes"] == 2
    for unit in ("kg/m3", "unknown"):
        with pytest.raises(ValueError, match="density unit"):
            _audit([BLOCK | {field: unit, "SG": 2700}])
    for density in (0, -99, None, float("inf")):
        result = _audit([BLOCK, BLOCK | dict(id="B", SG=density, z=2)])
        assert result["sg_volume_coverage"] == result["sg_count_coverage"] == .5
        assert result["missing_evidence"] == ["SG"]
        assert result["status"] == "blocked" and result["tonnes"] is None


@pytest.mark.parametrize("standard,measured,indicated,inferred,proved,probable", [
    ("GB/T 17766-2020", "探明资源量", "控制资源量", "推断资源量", "证实储量", "可信储量"),
    ("JORC 2012", "Measured", "Indicated", "Inferred", "Proved", "Probable")])
@pytest.mark.parametrize("field", ["category", "resource_category"])
def test_a34_block_category_must_match_report_and_reserve_source(
        standard, measured, indicated, inferred, proved, probable, field):
    for target in (measured, indicated):
        invalid = _audit([BLOCK | {field: inferred}], standard=standard, category=target)
        assert invalid["status"] == "blocked" and invalid["tonnes"] is None
    for target, source, declared, ok in (
            (proved, measured, measured, True), (proved, indicated, indicated, False),
            (proved, measured, inferred, False), (probable, measured, indicated, False),
            (probable, indicated, inferred, False), (probable, inferred, inferred, False),
            (probable, indicated, indicated, True), (probable, measured, measured, True)):
        evidence = EVIDENCE | dict(technical_study="PFS", modifying_factors="reviewed",
                                   source_resource_category=source)
        report = _audit([BLOCK | {field: declared}], standard=standard, category=target, evidence=evidence)
        assert report["status"] == ("computed" if ok else "blocked")
        assert report["tonnes"] == (2 if ok else None)


@pytest.mark.parametrize("quantity,scale", [(99_999, "小型"), (100_000, "中型"), (499_999, "中型"), (500_000, "大型")])
def test_a35_copper_scale_and_audit_attachment(quantity, scale):
    for code in ("Cu", "铜"):
        result = g.classify_deposit_scale(code, quantity)
        assert result["scale"] == scale
        assert result["standard"] == "DZ/T 0400-2022"
        audit = _audit([dict(volume_m3=5 * quantity, SG=2, grade=10)], commodity=code)
        assert audit["deposit_scale"] == result


def test_a35_commodity_and_tonnage_basis():
    for code, threshold in (("Au", 5), ("砂金", 2), ("铅", 100_000), ("Zn", 100_000), ("Ag", 200)):
        assert g.classify_deposit_scale(code, threshold)["scale"] == "中型"
    for code, tonnes in (("Fe", 10_000_000), ("富铁矿", 5_000_000)):
        result = _audit([dict(volume_m3=tonnes / 2, SG=2, grade=35)], commodity=code)
        assert result["deposit_scale"]["scale"] == "中型"
        assert result["deposit_scale"]["basis"] == "ore_tonnes"
    for code, value in (("unknown", 10), ("Cu", -1), ("Cu", math.inf)):
        with pytest.raises(ValueError):
            g.classify_deposit_scale(code, value)


def test_a05_a06_arc_straight_and_azimuth_wrap():
    arc = d.minimum_curvature([0] * 3, [Station(0, 90, -90), Station(100, 90, 0)], end_depth=110)
    r = 200 / math.pi
    assert arc[1]["enr"] == pytest.approx([r, 0, -r])
    assert arc[1]["dls_deg_per_30m"] == pytest.approx(27)
    assert arc[2]["enr"] == pytest.approx([r + 10, 0, -r])
    assert arc[2]["dogleg_deg"] == 0
    north = d.minimum_curvature([0] * 3, [Station(0, 359, 0), Station(1, 1, 0)])
    assert north[1]["dogleg_deg"] == pytest.approx(2)


@pytest.mark.parametrize("last", [Station(1, 180, 0), Station(0, 90, 0)])
def test_a07_a08_reject_antipodes_and_duplicate_md(last):
    with pytest.raises(ValueError, match="antipodal|duplicate measured depth"):
        d.minimum_curvature([0] * 3, [Station(0, 0, 0), last])


def _assert_conservation(rows, total):
    for row in rows:
        lengths = [row[k] for k in ("sampled_length", "missing_grade_length", "gap_length")]
        assert min(lengths) >= 0
        assert sum(lengths) == pytest.approx(row["end"] - row["start"], abs=1e-14)
    assert sum(row["end"] - row["start"] for row in rows) == pytest.approx(total, abs=1e-14)


def test_a09_composite_distinguishes_missing_true_zero_and_gaps():
    rows = [Interval(0, 1, -99), Interval(1, 2, 0), Interval(2, 3, None), Interval(4, 5, 10)]
    result = d.composite(rows, 5)
    _assert_conservation(result, 5)
    row = result[0]
    assert [row[k] for k in ("grade", "sampled_length", "missing_grade_length", "gap_length")] == [5, 2, 2, 1]
    assert row["status_lengths"]["TRUE_ZERO"] == 1
    assert row["status_lengths"]["MISSING"] == 2
    unknown = [Interval(0, 1, -999), Interval(1, 2, 10)]
    with pytest.raises(ValueError, match="undeclared negative grade"):
        d.composite(unknown, 2)
    assert d.composite(unknown, 2, sentinel=-999)[0]["grade"] == 10
    assert d.composite(unknown, 2, allow_negative=True)[0]["grade"] == -494.5


@pytest.mark.parametrize("policy,value", [("half_dl", .025), ("zero", 0), ("dl", .05), ("missing", None)])
def test_a10_detection_limit_policy_and_status(policy, value):
    rows = [Interval(0, 1, "<0.05"), Interval(1, 2, .05, status="BELOW_DETECTION_LIMIT")]
    result = d.composite(rows, 1.5, below_dl_policy=policy)
    _assert_conservation(result, 2)
    assert [r["below_dl_length"] for r in result] == [1.5, .5]
    for r in result:
        assert r["grade"] == (pytest.approx(value) if value is not None else None)
        assert r["below_dl_policy"] == policy
        assert r["detection_limits"] == [.05]
        assert r["status_lengths"]["BELOW_DETECTION_LIMIT"] == r["below_dl_length"]
        assert r["missing_grade_length"] == (r["below_dl_length"] if policy == "missing" else 0)
    default = d.composite(rows[:1], 1)[0]
    assert default["grade"] == .025 and default["below_dl_policy"] == "half_dl"


def test_a10_reject_unspecified_limit_and_unusable_status():
    for grade in ("<DL", "<nan", "<-1", "<0", "invalid"):
        with pytest.raises(ValueError):
            d.composite([Interval(0, 1, grade)], 1)
    with pytest.raises(ValueError):
        d.composite([Interval(0, 1, "<0.05")], 1, below_dl_policy="error")
    with pytest.raises(ValueError):
        d.composite([Interval(0, 1, 8, status="TRUE_ZERO")], 1)


def test_a_dl_and_b_ill_tool_service_rejections():
    from dmine_agent.surfaces import ToolService

    service = ToolService(None)
    dl = service.call("dmine_drillhole_composite", dict(
        length=1, intervals=[dict(start=0, end=1, grade="<DL")]))
    assert dl["status"] in ("error", "blocked")
    ill = service.call("dmine_geostat_kriging", dict(
        points=[[0, 0, 0], [1e-15, 0, 0], [.001, 0, 0]], grades=[0, 100, 50],
        support=[[.0005, 0, 0]], variogram=dict(model="spherical", nugget=0, partial_sill=1, range=100)))
    assert ill["status"] == "error"
    assert "ill-conditioned kriging system" in ill["data"]["message"]


def test_a11_domains_are_contiguous_and_restart_bins_at_boundaries():
    rows = [Interval(0, .5, 1, domain="A"), Interval(.5, 1, 5, domain="A"),
            Interval(1, 3.5, 20, domain="B"), Interval(3.5, 4, 10, domain="A")]
    assert d.composite(rows, 4)[0]["grade"] == pytest.approx(14.5)
    result = d.composite(rows, 2, respect_domains=True)
    _assert_conservation(result, 4)
    assert [(r["domain"], r["start"], r["end"], r["grade"]) for r in result] == [
        ("A", 0, 1, 3), ("B", 1, 3, 20), ("B", 3, 3.5, 20), ("A", 3.5, 4, 10)]
    separated = d.composite([rows[0], rows[-1]], 4, start=.25, end=3.75, respect_domains=True)
    _assert_conservation(separated, 3.5)
    assert [r["grade"] for r in separated] == [1, None, 10]


def test_a12_sg_mass_weighted_grade_requires_positive_sg():
    rows = [Interval(0, 1, 10, sg=1), Interval(1, 2, 30, sg=3)]
    assert d.composite(rows, 2)[0]["grade"] == 20
    result = d.composite(rows, 2, weight_mode="mass")
    _assert_conservation(result, 2)
    assert result[0]["grade"] == 25
    for sg in (None, 0, -1, math.nan):
        with pytest.raises(ValueError, match="SG"):
            d.composite([Interval(0, 1, 10, sg=sg)], 1, weight_mode="mass")


def test_a13_clip_before_gap_and_overlap_accounting():
    issues = d.interval_issues([Interval(0, 1), Interval(6, 7)], start=2, end=5)
    assert issues == {"gaps": [(2, 5)], "overlaps": [], "out_of_bounds": [(0, 1), (6, 7)]}
    issues = d.interval_issues([Interval(1, 3.5), Interval(3, 7)], start=2, end=5)
    assert issues == {"gaps": [], "overlaps": [(3, 3.5)], "out_of_bounds": [(1, 3.5), (3, 7)]}
    assert d.interval_issues([], start=2, end=5)["gaps"] == [(2, 5)]
    assert d.interval_issues([Interval(-1, 1)], start=0, end=2) == {
        "gaps": [(1, 2)], "overlaps": [], "out_of_bounds": [(-1, 1)]}


def test_snap_small_overlap_reject_large_overlap_and_keep_short_tail():
    rows = [Interval(0, 1, 1), Interval(.99999995, 2, 3)]
    result = d.composite(rows, 2)
    _assert_conservation(result, 2)
    assert result[0]["sampled_length"] == 2 and result[0]["grade"] == 2
    with pytest.raises(ValueError, match="overlapping"):
        d.composite(rows, 2, tolerance=1e-9)
    with pytest.raises(ValueError, match="overlapping"):
        d.composite([rows[0], Interval(.9, 2, 3)], 2)
    tiny = d.composite([Interval(0, 1e-11, 3)], 1)
    assert len(tiny) == 1 and tiny[0]["sampled_length"] == 1e-11
    assert tiny[0]["grade"] == pytest.approx(3)


def test_nonbinary_depth_partition_sums_exactly():
    row = d.composite([Interval(0, .03, 3)], 1, end=.29)[0]
    assert row["sampled_length"] == pytest.approx(.03, abs=1e-16)
    assert row["missing_grade_length"] == 0
    assert row["sampled_length"] + row["missing_grade_length"] + row["gap_length"] == .29


@pytest.fixture
def tables(monkeypatch):
    data = {name: {"rows": []} for name in ("定位表", "测斜表", "化验表", "岩性表", "组合样表")}
    monkeypatch.setattr(d, "read_mdb", lambda path: data)
    return data


COLLAR = {"工程号": "A", "开孔坐标E": 1, "开孔坐标N": 2, "开孔坐标R": 3, "最大孔深": 2}
SURVEY = {"工程号": "A", "深度": 0, "方位角": 0, "倾角": -90}
ASSAY = {"工程号": "A", "从": 0, "至": 1, "TFe": 10}


def test_a14_empty_mdb(tables):
    audit = d.audit_mdb(Path("mem.mdb"))
    assert audit["empty_collars"] is True and audit["blocked"] is True
    assert audit["traces"] == audit["composites"] == {}


def test_a14_empty_mdb_stops_plan(tables):
    from dmine_agent import sdk

    with sdk.Workspace() as workspace:
        ref = workspace.register("00_数据库.mdb", "mdb")
        client = sdk.MineClient(workspace)
        plan = client.plan("test").add("a", "drillhole.mdb_audit@1", inputs={"mdb_ref": ref})
        receipt = client.run(plan)
    assert receipt["status"] == "blocked"
    assert receipt["outputs"]["a"]["audit"]["empty_collars"] is True


def test_a15_orphan_survey_and_intervals_missing_survey(tables):
    tables["定位表"]["rows"] = [COLLAR]
    tables["测斜表"]["rows"] = [SURVEY | {"工程号": "B"}]
    for name in ("化验表", "岩性表", "组合样表"):
        tables[name]["rows"] = [ASSAY, ASSAY | {"工程号": "X"}]
    result = d.audit_mdb(Path("mem.mdb"))
    assert result["blocked"] is True and result["empty_collars"] is False
    assert result["orphan_surveys"] == ["B"]
    assert result["survey_issues"]["A"] == "missing_survey"
    assert result["composites"] == {}
    for name in ("化验表", "岩性表", "组合样表"):
        assert result["orphan_intervals"][name] == ["X"]
        assert result["interval_findings"][name]["X"]["missing_collar"] is True


def test_a15_orphan_assay_without_grade_column_is_still_located(tables):
    tables["化验表"]["rows"] = [{"工程号": "X", "从": 0, "至": 1}]
    result = d.audit_mdb(Path("mem.mdb"))
    assert result["blocked"] and result["orphan_intervals"] == {"化验表": ["X"]}
    assert result["interval_findings"]["化验表"]["X"]["missing_collar"]


@pytest.mark.parametrize("field", ["深度", "方位角", "倾角"])
@pytest.mark.parametrize("bad", [None, math.inf, "unknown"])
def test_a15_corrupt_station_invalidates_whole_hole_only(tables, field, bad):
    tables["定位表"]["rows"] = [COLLAR, COLLAR | {"工程号": "B"}]
    tables["测斜表"]["rows"] = [SURVEY, SURVEY | {"深度": 1} | {field: bad}, SURVEY | {"工程号": "B"}]
    tables["化验表"]["rows"] = [ASSAY, ASSAY | {"工程号": "B", "TFe": "<0.05"}]
    result = d.audit_mdb(Path("mem.mdb"))
    assert result["blocked"] is True and list(result["survey_issues"]) == ["A"]
    assert list(result["traces"]) == list(result["composites"]) == ["B"]
    assert result["composites"]["B"][0]["grade"] == .025


@pytest.mark.parametrize("extra,issue", [
    ({"从": 0, "至": .5}, "overlaps"), ({"从": 1, "至": 3}, "out_of_bounds"),
    ({"从": 2, "至": 1}, "invalid_intervals"), ({"从": 1, "至": 2, "TFe": -999}, "invalid_intervals"),
    ({"从": 1, "至": 2, "TFe": "<DL"}, "invalid_intervals")])
def test_a15_mdb_interval_fatal_findings_and_valid_control(tables, extra, issue):
    tables["定位表"]["rows"] = [COLLAR]
    tables["测斜表"]["rows"] = [SURVEY]
    tables["化验表"]["rows"] = [ASSAY]
    clean = d.audit_mdb(Path("mem.mdb"))
    assert clean["blocked"] is False and "A" in clean["composites"]
    tables["化验表"]["rows"].append(ASSAY | extra)
    result = d.audit_mdb(Path("mem.mdb"))
    assert result["blocked"] is True and not result["composites"]
    assert result["interval_findings"]["化验表"]["A"][issue]


def test_real_mdb_retains_valid_holes_but_flags_zk6():
    sample = Path(__file__).resolve().parents[1] / ".wave1/demo/00_数据库.mdb"
    result = d.audit_mdb(sample)
    assert len(result["row_counts"]) == 9 and sum(result["row_counts"].values()) == 2447
    assert result["blocked"] is True and not result["empty_collars"]
    assert not result["orphan_surveys"] and not any(result["orphan_intervals"].values())
    assert not result["survey_issues"] and len(result["traces"]) == 43
    assert len(result["composites"]) == 32 and "ZK6" not in result["composites"]
    assert sum(map(len, result["composites"].values())) == 1085
    holes = result["interval_findings"]["化验表"]
    assert [h for h, findings in holes.items() if findings.get("invalid_intervals")] == ["ZK6"]
    assert sum(len(row["gaps"]) for row in holes.values()) == 78

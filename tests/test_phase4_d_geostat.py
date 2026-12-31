"""Route D contracts: import direction, complexity, numerical range and public hooks."""

import ast
from graphlib import TopologicalSorter
from importlib.util import resolve_name
import json
import math
from pathlib import Path

import numpy as np
import pytest

from dmine_agent.headless import geostat_cross as g, geostat_kernels as kernels


POINTS = np.array([[0., 0., 0.], [1., 0., 0.]])
TARGET = np.array([[.25, 0., 0.]])
MODEL = g.Variogram("spherical", .1, .9, 3.)
ANIS = g.Anisotropy3D(39, -42, 26, (1000, 1, 1))
ROOT = Path(__file__).resolve().parents[1]
HEADLESS = ROOT / "src/dmine_agent/headless"
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _complexity(fn):
    """Phase 3 counts comprehension filters, excluding nested scopes."""
    todo = [fn.body] if isinstance(fn, ast.Lambda) else list(fn.body)
    score = 1
    while todo:
        node = todo.pop()
        if isinstance(node, (*FUNCTIONS, ast.ClassDef)):
            continue
        if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.With,
                             ast.ExceptHandler, ast.Assert, ast.match_case)):
            score += 1
        elif isinstance(node, ast.BoolOp):
            score += len(node.values) - 1
        elif isinstance(node, ast.comprehension):
            score += len(node.ifs)
        todo.extend(ast.iter_child_nodes(node))
    return score


def _sources():
    for name in ("geostat_cross", "geostat_kernels", "mdb_drillhole"):
        yield HEADLESS / (name + ".py")
    for package in ("_geostat", "_drillhole"):
        directory = HEADLESS / package
        assert (directory / "__init__.py").is_file()
        yield from directory.rglob("*.py")


def _module(path):
    parts = path.relative_to(ROOT / "src").with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(path, tree):
    package = _module(path)
    if path.name != "__init__.py":
        package = package.rpartition(".")[0]
        yield package
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            parent = resolve_name("." * node.level + (node.module or ""), package)
            yield parent
            yield from (parent + "." + a.name for a in node.names)


def test_no_cycles_or_excessive_complexity():
    sources = {p: ast.parse(p.read_text(encoding="utf-8-sig")) for p in _sources()}
    names = {_module(p) for p in sources}
    graph = {_module(p): set(_imports(p, tree)) & names for p, tree in sources.items()}
    assert set(TopologicalSorter(graph).static_order()) == names
    for path in (Path(__file__), ROOT / "tests/test_phase4_d_drillhole.py"):
        sources[path] = ast.parse(path.read_text(encoding="utf-8-sig"))
    for path, tree in sources.items():
        for fn in (node for node in ast.walk(tree) if isinstance(node, FUNCTIONS)):
            name = getattr(fn, "name", "<lambda>")
            limit = 25 if name in {"resource_audit", "audit_mdb"} else 30
            assert _complexity(fn) <= limit, (path, name, fn.lineno, _complexity(fn))


@pytest.mark.parametrize("values", [([-99, 1], [1, 1]), ([1, 1], [-99, 1]), ([1, -3], [1, 2])])
def test_swath_rejects_undeclared_grades(values):
    with pytest.raises(ValueError, match="negative|sentinel"):
        g.swath_compare(POINTS, values[0], POINTS, values[1])


@pytest.mark.parametrize("policy", [{"exclude_sentinel": True}, {"sentinel_values": (-99,)}])
def test_swath_filter_keeps_coordinates_weights_and_mass_aligned(policy):
    p = [[-1000, 0, 0], [1, 0, 0], [2, 0, 0]]
    q = [[1, 0, 0], [1000, 0, 0], [2, 0, 0]]
    swath = g.swath_compare(p, [-99, 1, 9], q, [2, -99, 4], bins=1, observed_weights=[999, 3, 1],
                            estimated_volumes=[2, 99, 1], estimated_sg=[3, 75, 2], **policy)
    row, = swath["X"]
    assert (row["lo"], row["hi"], row["observed_n"], row["estimated_n"]) == (1, 2, 2, 2)
    assert (row["observed"], row["estimated"], row["bias"]) == (3, 2.5, -.5)
    assert (row["estimated_volume"], row["estimated_mass"]) == (3, 8)
    assert row["estimated_metal"] == pytest.approx(.2)


def test_swath_explicit_signed_and_custom_sentinel_modes():
    row, = g.swath_compare(POINTS, [-99, 1], POINTS, [1, 1], allow_signed=True, bins=1)["X"]
    assert (row["observed"], row["bias"]) == (-49., 50.)
    row, = g.swath_compare(POINTS, [-999, 1], POINTS, [1, 1], sentinel=-999,
                           exclude_sentinel=True, bins=1)["X"]
    assert (row["observed_n"], row["observed"], row["bias"]) == (1, 1, 0)
    with pytest.raises(ValueError):
        g.swath_compare(POINTS, [-99, -1], POINTS, [1, 1], exclude_sentinel=True)
    with pytest.raises(ValueError):
        g.swath_compare(POINTS, [-99, -99], POINTS, [1, 1], exclude_sentinel=True)
    with pytest.raises(ValueError, match="sentinel"):
        g.swath_compare(POINTS, [1, 2], POINTS, [1, 1], sentinel="-99")


@pytest.mark.parametrize("scale", [1., 1e-12, 1e-200, 1e12])
def test_soft_k_only_retains_true_ties_at_every_scale(scale):
    p, t = POINTS * scale, TARGET * scale
    model = g.Variogram("spherical", .1, .9, 3 * scale)
    assert g.idw(p, [1, 9], t, neighbors=1) == [1.]
    rows = [g.ordinary_kriging(p, [1, 9], t, model, neighbors=1)]
    for options in ({}, {"octant_max": 1}, {"hole_ids": ["A", "B"], "max_per_hole": 1}):
        rows.extend(g.ordinary_kriging_batch(p, [1, 9], t, model, neighbors=1, **options))
    rows.extend(g.ordinary_kriging_batch(p, [1, 9], [[t[0] * .8, t[0] * 1.2]], model, neighbors=1))
    assert all(row["indices"] == [0] and row["estimate"] == 1 for row in rows)
    sphere = np.vstack((np.eye(3), -np.eye(3))) * scale
    z = np.arange(1., 7.)
    assert g.idw(sphere, z, [[0] * 3], neighbors=1) == [3.5]
    tied = g.ordinary_kriging(sphere, z, [[0] * 3], model, neighbors=1)
    assert set(tied["indices"]) == set(range(6))
    assert tied["estimate"] == pytest.approx(3.5)


@pytest.mark.parametrize("scale", [1e-14, 1e-200])
def test_zero_distance_excludes_close_but_distinct_samples(scale):
    p = POINTS * scale
    row = g.ordinary_kriging(p, [1, 9], p[:1], MODEL, neighbors=1)
    assert row["indices"] == [0] and row["estimate"] == 1
    assert g.idw(p, [1, 9], p[:1], neighbors=1) == [1]
    assert g.idw(p, [1, 9], p[1:]) == [9]
    assert g.idw(p, [1, 9], TARGET * scale) == pytest.approx([1.8])


@pytest.mark.parametrize("offset", [1e7, 1e12])
def test_rotating_local_deltas_preserves_midpoint_and_block_support(offset):
    delta = np.spacing(offset)
    p = np.array([[0., 0., 0.], [0., 0., 2 * delta]])
    t = p.mean(axis=0, keepdims=True)
    model = g.Variogram("spherical", .1, .9, 3 * delta, anisotropy=ANIS)
    reference = g.experimental_variogram(p, [1, 10], anisotropy=ANIS)
    for shift in (0., offset):
        x, y = p + shift, t + shift
        np.testing.assert_allclose(ANIS.pairwise_distances(x, y), ANIS.distance(x - y)[:, None], atol=0)
        for k in (None, 1):
            assert g.idw(x, [1, 10], y, anisotropy=ANIS, neighbors=k) == [5.5]
        assert g.ordinary_kriging(x, [1, 10], y, MODEL, anisotropy=ANIS)["estimate"] == 5.5
        assert g.ordinary_kriging(x, [1, 10], y, model)["estimate"] == pytest.approx(5.5, abs=1e-13)
        rows = g.ordinary_kriging_batch(x, [1, 10], [y, x], model, neighbors=1)
        assert [r["estimate"] for r in rows] == pytest.approx([5.5, 5.5], abs=1e-13)
        assert g.experimental_variogram(x, [1, 10], anisotropy=ANIS) == reference
        scan = g.qkna_analysis(x, [1, 10], y[0], [delta] * 3, model, search_radii=[10 * delta],
                               min_samples_list=[1], max_samples_list=[1])
        assert scan["results"][0]["estimate"] == pytest.approx(5.5, abs=1e-12)


@pytest.mark.parametrize("z", [1e160, 1e180, 1e308, np.finfo(float).max])
def test_extreme_grades_finite_or_clear_range_error(z):
    midpoint = TARGET * 2
    for k in (None, 1):
        assert g.idw(POINTS, [z, z], midpoint, neighbors=k) == [z]
    ok = g.ordinary_kriging(POINTS, [z, z], midpoint, MODEL)
    assert ok["estimate"] == z
    swath = g.swath_compare(POINTS, [z, z], POINTS, [z, z], bins=1, estimated_weights=[z, z])
    assert swath["X"][0]["observed"] == z and swath["X"][0]["bias"] == 0
    assert g.experimental_variogram(POINTS, [z, z])[0]["gamma"] == 0
    with pytest.raises(ValueError, match="float64|overflow"):
        g.experimental_variogram(POINTS, [0, z])
    cv = g.cross_validate_holes(POINTS, [0, z], ["a", "b"], MODEL)
    assert (cv["bias"], cv["mae"], cv["rmse"]) == (0., z, z)
    json.dumps([ok, swath, cv], allow_nan=False)


def test_sparse_variogram_overflow_and_finite_dense_average():
    p = np.zeros((120, 3))
    p[:, 0] = np.arange(len(p))
    with pytest.raises(ValueError, match="float64|overflow"):
        g.experimental_variogram(p, np.arange(len(p)) * 1e180, max_lag=1.1)
    rows = g.experimental_variogram(p, np.tile([0., 1e154], 60), bins=1)
    assert rows[0]["gamma"] == pytest.approx(5e307 * (3600 / 7140))


@pytest.mark.parametrize("factor", [1e120, 1e180, 1e308])
def test_fit_rmse_restores_grade_scale_even_for_large_pair_weights(factor):
    def fit(scale, weight):
        rows = [dict(lag=i, gamma=scale * gamma, pairs=i * weight)
                for i, gamma in enumerate([.25, .45, .7, .9, .95], 1)]
        return g.fit_variogram(rows, "spherical")

    expected = fit(1, 1)["weighted_rmse"]
    result = fit(factor, 1e120)
    assert result["weighted_rmse"] / factor == pytest.approx(expected, rel=1e-10)
    json.dumps(result, allow_nan=False)


def test_unrepresentable_signed_differences_fail_explicitly():
    with pytest.raises(ValueError):
        g.swath_compare(POINTS, [-1e308] * 2, POINTS, [1e308] * 2, allow_signed=True)
    with pytest.raises(ValueError):
        g.cross_validate_holes(POINTS, [1e308, -1e308], ["A", "B"], MODEL, allow_negative=True)


@pytest.mark.parametrize("ids", [[" ", "  "], ["", "B"], ["A", " A "], ["A", " A", "B"]])
def test_fold_ids_reject_missing_or_conflicting_spelling(ids):
    p = [[i, 0, 0] for i in range(len(ids))]
    with pytest.raises(ValueError, match="hole"):
        g.cross_validate_holes(p, range(len(ids)), ids, MODEL)


def test_normalized_hole_ids_are_returned_without_leakage():
    rows = g.cross_validate_holes(POINTS, [1, 4], [" A ", 2], MODEL)["predictions"]
    assert [(r["hole_id"], r["training_hole_ids"]) for r in rows] == [("A", [2]), (2, ["A"])]


@pytest.mark.parametrize("angle", [1e12, 1e20, 1e300])
def test_rotation_and_direction_are_periodic(angle):
    a = g.Anisotropy3D(angle, -42, angle, (1000, 1, 1))
    b = g.Anisotropy3D(angle % 360, -42, angle % 360, (1000, 1, 1))
    np.testing.assert_allclose(a.R, b.R, atol=1e-14, rtol=0)
    assert a.distance([10, 20, 30]) == pytest.approx(b.distance([10, 20, 30]), abs=1e-12)
    theta = math.radians(angle % 360)
    p = [[0, 0, 0], [math.sin(theta), math.cos(theta), 0]]
    assert g.experimental_variogram(p, [0, 1], azimuth=angle, angle_tolerance=0)[0]["pairs"] == 1


@pytest.mark.parametrize("k", [None, 1])
def test_kernel_normalizes_lists(k):
    got = kernels.idw_kernel(POINTS.tolist(), [1, 9], TARGET.tolist(), 2, k, None)
    assert got == g.idw(POINTS, [1, 9], TARGET, neighbors=k)


@pytest.mark.parametrize("power,k,values", [
    (0, 1, [1, 2]), (-1, None, [1, 2]), (math.inf, 1, [1, 2]), (None, None, [1, 2]),
    (2, 0, [1, 2]), (2, -1, [1, 2]), (2, True, [1, 2]), (2, 1.5, [1, 2]),
    (2, None, [-99, 1]), (2, None, [math.nan, 9]), (2, 1, [math.inf, 1]),
])
def test_kernel_rejects_invalid_parameters(power, k, values):
    with pytest.raises(ValueError):
        kernels.idw_kernel(POINTS, values, TARGET, power, k, None)


def test_facade_solve_cache_and_lu_are_resolved_at_call_time(monkeypatch):
    calls = []
    cache = kernels._cached_factor
    cache.cache_clear()

    def record(owner, name):
        function = getattr(owner, name)

        def observed(*args, **kwargs):
            calls.append(name)
            return function(*args, **kwargs)

        monkeypatch.setattr(owner, name, observed)

    for name in ("lu_factor", "lu_solve", "_cached_factor"):
        record(kernels, name)
    record(g, "solve")
    try:
        g.ordinary_kriging(POINTS, [1, 9], TARGET, MODEL)
        g.ordinary_kriging_batch(POINTS, [1, 9], POINTS, MODEL)
        assert calls == ["_cached_factor", "lu_factor", "solve", "lu_solve", "_cached_factor", "lu_solve"]
        assert cache.cache_info().maxsize == 16
        assert cache.cache_info().misses == cache.cache_info().hits == 1
    finally:
        cache.cache_clear()

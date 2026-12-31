"""Independent numeric oracles and repeatable headless Phase 2 benchmarks."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import math
import os
import timeit
import tracemalloc
import warnings

import numpy as np
import pytest
from scipy.linalg import LinAlgWarning
from scipy.spatial.distance import cdist, pdist

from dmine_agent.headless import geostat_cross as g
from dmine_agent.headless import geostat_kernels as kernels
from dmine_agent.headless.mdb_drillhole import (Interval, Station, composite, interpolate_md,
                                               minimum_curvature)


MODEL = g.Variogram("spherical", .2, .8, 1.5)
METRICS = ("estimate", "variance", "support_variance", "KE", "R", "slope_of_regression",
           "negative_weights", "negative_weight_total")
ORIGIN = (0., 0., 0.)
ARC = [Station(0, 90, -90), Station(100, 90, 0)]


def _cloud(n=2500, m=1000):
    rng = np.random.default_rng(1421)
    return rng.random((n, 3)), rng.random(n), rng.random((m, 3))


def _brute_idw(p, grades, targets, k, power=2):
    # Stable sort on XYZ-sorted input implements the deterministic tie rule.
    xyz = np.lexsort(p.T[::-1])
    distances = cdist(targets, p[xyz])
    values = grades[xyz]
    result = []
    for d in distances:
        order = np.argsort(d, kind="stable")
        if d[order[0]] == 0:
            result.append(values[order[0]])
            continue
        if k is not None and k < len(d):
            limit = d[order[k - 1]]
            order = order[d[order] <= limit + 1e-12 * max(1, limit)]
        result.append(np.average(values[order], weights=(d[order[0]] / d[order]) ** power))
    return np.asarray(result)


@pytest.mark.parametrize("k", [1, 7, 64, 200, None])
@pytest.mark.parametrize("anis", [None, g.Anisotropy3D(30, -20, 35, (40, 100, 10))])
def test_idw_brute_force_and_exact_hits(k, anis):
    p, z, t = _cloud(64, 102)
    t[::9] = p[:len(t[::9])]
    x, y = (p, t) if anis is None else (anis.transform(p), anis.transform(t))
    expected = _brute_idw(x, z, y, k, 1.8)
    actual = g.idw(p, z, t, neighbors=k, power=1.8, anisotropy=anis)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(actual[::9], z[:len(t[::9])])


def test_boundary_ties_are_permutation_invariant():
    p = np.vstack([np.eye(3), -np.eye(3), np.array([.6, .8, 0]) * (1 + 5e-13), [0, 1 + 2e-12, 0]])
    z = np.array([1., 1e6, 6., 4., 7., 200., 1e7, 1e14])
    expected = _brute_idw(p, z, [ORIGIN], 2)[0]
    rng = np.random.default_rng(7)
    for _ in range(15):
        ix = rng.permutation(len(p))
        assert g.idw(p[ix], z[ix], [ORIGIN], neighbors=2) == [expected]
        row = g.ordinary_kriging_batch(p[ix], z[ix], [ORIGIN], MODEL, neighbors=2)[0]
        assert set(ix[row["indices"]]) == set(range(7))


def test_all_neighbors_multichunk_and_interior_ties_are_permutation_invariant():
    p, z, t = _cloud(550, 500)
    t[0], t[-1] = p[0], p[-1]
    actual = g.idw(p, z, t)
    assert actual == g.idw(p[::-1], z[::-1], t, neighbors=len(p))
    assert actual[0] == z[0] and actual[-1] == z[-1]
    p = np.vstack([np.eye(3), -np.eye(3), [2., 0., 0.], [3., 0., 0.]])
    z = np.array([1., 2., 1e16, 1., 3., 1e16, 1., 0.])
    expected = _brute_idw(p, z, [ORIGIN], 7)
    assert g.idw(p[::-1], z[::-1], [ORIGIN], neighbors=7) == expected.tolist()


@pytest.mark.parametrize("method", [g.idw, g.experimental_variogram, g.ordinary_kriging_batch])
def test_invalid_samples_never_reach_estimator(method):
    p, z, t = _cloud(4, 3)
    args = () if method is g.experimental_variogram else ((t, MODEL) if method is g.ordinary_kriging_batch else (t,))
    with pytest.raises(ValueError, match="duplicate"):
        method(p[[0, 1, 0, 3]], z, *args)
    z[1] = -99
    with pytest.raises(ValueError, match="sentinel"):
        method(p, z, *args)
    assert method(p, z, *args, allow_negative=True)


def _all_pairs(p, z, maximum=None, bins=12):
    h = pdist(p)
    gamma = pdist(z[:, None], "sqeuclidean") / 2
    if maximum is None:
        maximum = h.max()
    use = h <= maximum
    lags = np.minimum((h[use] / maximum * bins).astype(int), bins - 1)
    counts = np.bincount(lags, minlength=bins)
    sums = np.bincount(lags, h[use], minlength=bins)
    semis = np.bincount(lags, gamma[use], minlength=bins)
    return [(i, counts[i], sums[i] / counts[i], semis[i] / counts[i]) for i in np.flatnonzero(counts)]


def _check_bins(actual, expected):
    assert [(r["bin"], r["pairs"]) for r in actual] == [tuple(row[:2]) for row in expected]
    result = [(r["lag"], r["gamma"]) for r in actual]
    reference = [row[2:] for row in expected]
    np.testing.assert_allclose(result, reference, rtol=0, atol=1e-13)
    return np.max(np.abs(np.subtract(result, reference)), initial=0.)


@pytest.mark.parametrize("maximum", [None, .1, .3, .65, 10])
def test_matheron_dense_sparse_partial_tiles(maximum):
    p, z, _ = _cloud(269)
    for anis in (None, g.Anisotropy3D(13, 7, -8, (1, 4, 2))):
        x = p if anis is None else anis.transform(p)
        expected = _all_pairs(x, z, maximum, 17)
        _check_bins(g.experimental_variogram(p, z, max_lag=maximum, bins=17, anisotropy=anis), expected)


def test_exact_bin_edges_clustered_cloud_and_direction():
    p = np.zeros((130, 3))
    p[:, 0] = np.arange(130)
    p[-1] = [1e5, 0, 0]
    z = np.arange(len(p)) / 100
    for maximum in (1., 12., 140.):
        _check_bins(g.experimental_variogram(p, z, max_lag=maximum), _all_pairs(p, z, maximum))
    p = [ORIGIN, (1, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, -1)]
    for azimuth in (90, 270):
        rows = g.experimental_variogram(p, range(5), azimuth=azimuth, angle_tolerance=0, bandwidth=0)
        assert sum(r["pairs"] for r in rows) == 3
    vertical = g.experimental_variogram(p, range(5), dip=-90, angle_tolerance=.01)
    assert len(vertical) == 1 and vertical[0]["gamma"] == 8
    with pytest.raises(ValueError):
        g.experimental_variogram(p, range(5), dip=100)


@pytest.mark.parametrize("maximum", [None, 100.])
def test_large_grade_and_coordinate_scales_preserve_accumulation_order(maximum):
    p, z, _ = _cloud(1420)
    p, z = p * 1000, z * 1000
    reference = _all_pairs(p, z, maximum)
    result = g.experimental_variogram(p, z, max_lag=maximum)
    assert _check_bins(result, reference) == 0


def test_sparse_direction_matches_explicit_world_cone():
    p, z, _ = _cloud(1250)
    anis = g.Anisotropy3D(30, -20, 35, (1, 2, 1))
    i, j = np.triu_indices(len(p), k=1)
    delta = p[i] - p[j]
    offset = np.hypot(delta[:, 1], delta[:, 2])
    h = pdist(anis.transform(p))
    use = (h <= .07) & (offset <= .025) & (offset <= np.abs(delta[:, 0]))
    gamma = .5 * (z[i[use]] - z[j[use]])**2
    row, = g.experimental_variogram(p, z, bins=1, max_lag=.07, anisotropy=anis,
                                    azimuth=90, dip=0, angle_tolerance=45, bandwidth=.025)
    assert row["pairs"] == use.sum() > 0
    assert abs(row["gamma"] - gamma.mean()) < 1e-13


@pytest.mark.parametrize("maximum", [None, .04, .8])
def test_variogram_memory_and_accuracy_2500(maximum):
    p, z, _ = _cloud()
    reference = _all_pairs(p, z, maximum)
    tracemalloc.start()
    try:
        actual = g.experimental_variogram(p, z, max_lag=maximum)
        peak = tracemalloc.get_traced_memory()[1] / 2**20
    finally:
        tracemalloc.stop()
    error = _check_bins(actual, reference)
    print(f"variogram lag={maximum} peak={peak:.4f} MiB max error={error:.3g}")
    assert peak < .2


def test_gslib_full_precision_world_to_local_oracle():
    expected = [[.6113191324317170, -.5794682915673227, -.5389855446957562],
                [.46984631039295416, .8137976813493738, -.3420201433256687],
                [.6368150146887718, -.04415691223841844, .7697511313200572]]
    anis = g.Anisotropy3D(azimuth=30, dip=-20, plunge=35, ranges=(40, 100, 10), convention="gslib")
    np.testing.assert_allclose(anis.R, expected, atol=1e-14, rtol=0)
    assert abs(np.linalg.det(anis.R) - 1) < 1e-14
    displacement = [10, 20, 30]
    oracle = 2.9105113213268474
    assert abs(anis.distance(displacement) - oracle) < 1e-13
    matrix = np.array(expected)
    explicit = g.Anisotropy3D(rotation_matrix=matrix, ranges=anis.ranges)
    matrix[0, 0] = 0
    assert abs(explicit.pairwise_distances([ORIGIN], [displacement])[0, 0] - oracle) < 1e-13
    with pytest.raises(ValueError):
        explicit.R[0, 0] = 0
    for rotation in (matrix, np.diag([1, -1, 1]), np.ones((2, 2)), np.full((3, 3), np.nan)):
        with pytest.raises(ValueError, match="orthogonal"):
            g.Anisotropy3D(rotation_matrix=rotation)
    for ranges in ((0, 1, 2), (-1, 2, 3), (1, 2), (1, np.inf, 1)):
        with pytest.raises(ValueError):
            g.Anisotropy3D(ranges=ranges)


def test_fitted_variogram_keeps_phase1_fields():
    rows = [{"lag": h, "gamma": float(MODEL.semivariance(h)), "pairs": 1} for h in (.1, .2, .5, 1., 2.)]
    fit = g.fit_variogram(rows, MODEL.model)
    assert set(fit["variogram"]) == {"model", "nugget", "partial_sill", "range"}
    assert g.Variogram(**fit["variogram"]).anisotropy is None


def _direct_ok(p, z, block, model):
    """Uncached reference using a fresh augmented system and direct solve."""
    h = cdist(p, block)
    order = np.lexsort((*p.T[::-1], h.mean(axis=1)))
    x, y = p[order], z[order]
    cov = model.covariance(cdist(x, x)) / model.sill
    rhs = (model.covariance(h[order]) / model.sill).mean(axis=1)
    support = (model.covariance(cdist(block, block)) / model.sill).mean()
    system = np.ones((len(p) + 1, len(p) + 1))
    system[:-1, :-1], system[-1, -1] = cov, 0
    assert np.linalg.cond(system) <= 1e12
    weights = np.linalg.solve(system, np.r_[rhs, 1.])[:-1]
    estimated = weights @ cov @ weights
    cross = weights @ rhs
    variance = max(0., support - 2 * cross + estimated)
    negative = weights < -1e-10
    return dict(estimate=weights @ y, variance=variance * model.sill, support_variance=support * model.sill,
                KE=1 - variance / support, R=cross / estimated, slope_of_regression=cross / estimated,
                indices=order, weights=weights, negative_weights=negative.sum(),
                negative_weight_total=-weights[negative].sum())


def _check_ok(rows, expected):
    assert len(rows) == len(expected)
    errors = []
    for row, other in zip(rows, expected):
        np.testing.assert_array_equal(row["indices"], other["indices"])
        np.testing.assert_allclose(row["weights"], other["weights"], rtol=0, atol=1e-12)
        assert 0 <= row["residual_norm"] <= 1e-12 and 1 <= row["condition_number"] <= 1e12
        errors.extend(abs(row[k] - other[k]) for k in METRICS)
    assert max(errors) <= 1e-12
    return max(errors)


@pytest.mark.parametrize("kind", ["exponential", "spherical"])
def test_kriging_variable_blocks_and_anisotropy(kind):
    p, z, t = _cloud(18, 10)
    a = g.Anisotropy3D(30, -20, 35, (.4, 1., .1))
    v = g.Variogram(kind, .25, .75, 4, anisotropy=a)
    supports = [p[:1], t[1:4], t[4:6], t[-1:]]
    for k in (None, 6, 18):
        rows = g.ordinary_kriging_batch(p, z, supports, v, neighbors=k)
        assert rows[0]["estimate"] == z[0] and rows[0]["variance"] == 0
        _check_ok(rows, [g.ordinary_kriging(p, z, b, v, neighbors=k) for b in supports])
        if k is None:
            _check_ok(rows, [_direct_ok(a.transform(p), z, a.transform(b), v) for b in supports])
    with pytest.raises(ValueError, match="unique"):
        g.ordinary_kriging_batch(p, z, [[p[0], p[0]]], v)


def test_grouping_factor_count_mutation_and_thread_safety(monkeypatch):
    p, z, t = _cloud(12, 25)
    kernels._cached_factor.cache_clear()
    factor, solve = kernels.lu_factor, kernels.lu_solve
    shapes, calls = [], []

    def observed_factor(system):
        calls.append(system.shape)
        return factor(system)

    def observed_solve(lu, rhs):
        shapes.append(rhs.shape)
        return solve(lu, rhs)

    monkeypatch.setattr(kernels, "lu_factor", observed_factor)
    monkeypatch.setattr(kernels, "lu_solve", observed_solve)
    rows = g.ordinary_kriging_batch(p, z, t, MODEL)
    assert calls == [(13, 13)] and shapes == [(13, 25)]
    _check_ok([g.ordinary_kriging(p, z, [t[0]], MODEL)], rows[:1])
    assert len(calls) == 1
    # Two spatially separated clusters, with varying within-cluster order.
    p[6:] += 10
    groups = np.vstack([p[:6], p[6:]])
    shapes.clear()
    g.ordinary_kriging_batch(p, z, groups, MODEL, neighbors=6)
    assert shapes == [(7, 6), (7, 6)] and len(calls) == 3
    expected = [_direct_ok(p, z, [x], MODEL) for x in t]
    with ThreadPoolExecutor(max_workers=4) as pool:
        predictions = list(pool.map(lambda x: g.ordinary_kriging(p, z, [x], MODEL), t))
    _check_ok(predictions, expected)
    assert kernels._cached_factor.cache_info().maxsize == 16


def test_regular_grid_batch_and_singleton_targets():
    p, z, t = _cloud(20, 50)
    t[:3] = p[:3]
    flat = g.ordinary_kriging_batch(p, z, t, MODEL)
    assert flat == g.ordinary_kriging_batch(p, z, t[:, None, :], MODEL)
    blocks = t[:, None, :] + np.array(list(product([-.1, .1], repeat=3)))
    for k in (None, 6):
        actual = g.ordinary_kriging_batch(p, z, blocks, MODEL, neighbors=k)
        expected = [g.ordinary_kriging(p, z, block, MODEL, neighbors=k) for block in blocks]
        _check_ok(actual, expected)
    tied = np.array(list(product([-1., 1.], repeat=3)))
    rows = g.ordinary_kriging_batch(tied, z[:8], [ORIGIN] * 50, MODEL)
    assert all(row["indices"] == list(range(8)) for row in rows)


def test_batch_pathologies_nugget_and_scale():
    p = [[0, 0, 0], [1, 0, 0], [3, 0, 0]]
    z = [10, 20, 40]
    targets = [p[1], [.5, 0, 0]]
    values = []
    for scale in (1e-12, 1., 1e12):
        model = g.Variogram("spherical", .25 * scale, .75 * scale, 10)
        exact, row = g.ordinary_kriging_batch(p, z, targets, model)
        assert (exact["estimate"], exact["variance"], exact["KE"], exact["R"]) == (20., 0., 1., 1.)
        assert exact["weights"] == [1., 0., 0.] and exact["residual_norm"] == 0
        values.append([row[k] for k in ("estimate", "KE", "R")] + row["weights"])
    assert values[0] == values[1] == values[2]
    block = g.ordinary_kriging_batch(p, z, [p[:2]], g.Variogram("spherical", 1, 0, 1))[0]
    assert block["support_variance"] == .5
    for points, model in (([p[0], [1e-14, 0, 0], p[2]], MODEL),
                          (p, g.Variogram("spherical", 0, 1, 1e14))):
        with pytest.raises(ValueError, match="ill-conditioned"):
            g.ordinary_kriging_batch(points, z, targets, model)


@pytest.mark.parametrize("fault", ["nonfinite", "warning", "singular", "unstable weights", "residual"])
def test_batch_catches_a_bad_column(monkeypatch, fault):
    p, z, t = _cloud(9, 10)
    solve = kernels.lu_solve

    def override(lu, rhs):
        values = solve(lu, rhs)
        if fault == "nonfinite":
            values[0, 3] = np.inf
        elif fault == "warning":
            warnings.warn("warning", LinAlgWarning)
        elif fault == "singular":
            raise np.linalg.LinAlgError("singular")
        elif fault == "unstable weights":
            values[:2, 3] += [1e5, -1e5]
        else:
            values[-1, 3] += 1
        return values

    monkeypatch.setattr(kernels, "lu_solve", override)
    with pytest.raises(ValueError, match=f"ill-conditioned .*{fault}"):
        g.ordinary_kriging_batch(p, z, t, MODEL)


def test_qkna_scan_caps_sk_mean_and_convergence():
    octants = np.array(list(product([-1., 1.], repeat=3)))
    p = np.vstack([octants * s for s in (.3, .4, .5)])
    z = np.arange(len(p), dtype=float)
    holes = np.tile(np.arange(8), 3)
    grids = [(n, n, n) for n in (1, 2, 3, 4)]
    result = g.qkna_analysis(p, z, ORIGIN, [.2] * 3, MODEL, search_radii=[.1, .6, 1.],
                             min_samples_list=[2, 6], max_samples_list=[8, 18], discretizations=grids,
                             octant_max=2, max_per_hole=1, hole_ids=holes, global_mean=2.5)
    assert len(result["results"]) == 48
    assert len(result["convergence"]) == 24
    valid = [r for r in result["results"] if r["status"] == "ok"]
    assert len(valid) == 32
    for r in valid:
        assert r["samples_used"] == r["octants_populated"] == 8
        assert len(set(holes[r["indices"]])) == 8
        assert 0 <= r["negative_weights"] <= 8 and r["negative_weight_total"] >= 0
        n = r["discretization"][0]
        axis = np.linspace(-.1 + .1 / n, .1 - .1 / n, n)
        support = np.array(list(product(axis, repeat=3)))
        x = p[r["indices"]]
        c = MODEL.covariance(cdist(x, support)).mean(axis=1)
        sk = np.linalg.solve(MODEL.covariance(cdist(x, x)), c)
        assert abs(r["sk_weight_to_mean"] - (1 - sk.sum())) <= 1e-12
        assert abs(r["sk_estimate"] - (sk @ z[r["indices"]] + (1 - sk.sum()) * 2.5)) <= 1e-12
        assert abs(r["support_variance"] - MODEL.covariance(cdist(support, support)).mean()) < 1e-13
    for k in ("support_variance", "KE"):
        delta = (valid[1][k] - valid[0][k]) / abs(valid[0][k])
        assert result["convergence"][0][k + "_change"] == pytest.approx(delta)
    best = result["recommendation"]
    assert best["discretization"] == grids[-1]
    assert best["score"] == max(r["score"] for r in valid if r["discretization"] == grids[-1])


def test_octant_and_hole_constraints_individually():
    p = [[.1, .1, .1], [.15, .15, .15], [-.2, -.2, -.2], [-.3, -.3, -.3], [1., 1., 1.]]
    z = np.arange(5.)
    options = dict(neighbors=2, search_radius=1, min_samples=2)
    octants = g.ordinary_kriging_batch(p, z, [ORIGIN], MODEL, octant_max=1, **options)
    assert octants[0]["indices"] == [0, 2]
    holes = g.ordinary_kriging_batch(p, z, [ORIGIN], MODEL, max_per_hole=1, hole_ids=list("AAABC"), **options)
    assert holes[0]["indices"] == [0, 3]
    with pytest.raises(ValueError, match="insufficient"):
        g.ordinary_kriging_batch(p, z, [ORIGIN], MODEL, min_samples=2, search_radius=.2)
    with pytest.raises(ValueError, match="hole_ids"):
        g.ordinary_kriging_batch(p, z, [ORIGIN], MODEL, max_per_hole=1)


def test_leave_whole_holes_out_no_leakage():
    p, z, _ = _cloud(30, 2)
    holes = np.repeat(["A", "B", "C", "D", "E", "F"], 5)
    options = dict(neighbors=7, max_per_hole=2, anisotropy=g.Anisotropy3D(25, -20, ranges=(2, 1, 3)))
    cv = g.cross_validate_holes(p, z, holes, MODEL, **options)
    assert cv["n_holes"] == 6 and len(cv["predictions"]) == 30
    perturbed = z.copy()
    perturbed[holes == "C"] += 10000
    other = g.cross_validate_holes(p, perturbed, holes, MODEL, **options)
    for i, row in enumerate(cv["predictions"]):
        train = holes[row["indices"]]
        assert holes[i] == row["hole_id"] and row["hole_id"] not in train
        assert max(Counter(train).values()) <= 2
        assert abs(row["estimate"] - z[row["indices"]] @ row["weights"]) < 1e-13
        if row["hole_id"] == "C":
            assert other["predictions"][i]["estimate"] == row["estimate"]
    errors = np.array([r["estimate"] for r in cv["predictions"]]) - z
    assert cv["rmse"] == pytest.approx(np.sqrt((errors**2).mean()))
    assert cv["bias"] == pytest.approx(errors.mean())
    with pytest.raises(ValueError, match="distinct"):
        g.cross_validate_holes(p, z, ["A"] * len(p), MODEL)


def test_swath_constant_axis_exact_edges_empty_and_zero_weight_bins():
    p = [[0, 0, 1], [.25, 0, 1], [1., 0, 1]]
    z = [1., 2., 4.]
    rows = g.swath_compare(p, z, p, z, bins=4, observed_weights=[1, 0, 3])
    assert len(rows["Y"]) == len(rows["Z"]) == 1
    assert [r["observed_n"] for r in rows["X"]] == [1, 1, 0, 1]
    assert [r["observed"] for r in rows["X"]] == [1., None, None, 4.]
    assert [r["estimated"] for r in rows["X"]] == [1., 2., None, 4.]
    assert rows["Y"][0]["observed"] == 3.25
    assert set(rows["Z"][0]) == {"lo", "hi", "observed_n", "estimated_n", "observed", "estimated", "bias"}


@pytest.mark.parametrize("unit,scale", [("percent", 100.), ("fraction", 1.), ("g/t", 1e6)])
def test_swath_volume_mass_metal(unit, scale):
    p, z, t = _cloud(400, 100)
    v = np.linspace(1, 5, len(p))
    sg = np.linspace(2, 3, len(p))
    volume = g.swath_compare(p, z, t, z[:len(t)], observed_volumes=v, bins=1)
    assert volume["X"][0]["observed"] == pytest.approx(np.average(z, weights=v))
    result = g.swath_compare(p, z * scale, t, z[:len(t)] * scale, bins=23, grade_unit=unit,
                             observed_volumes=v, estimated_volumes=v[:len(t)], observed_sg=sg, estimated_sg=2.6)
    for rows in result.values():
        for side, mass in (("observed", v * sg), ("estimated", v[:len(t)] * 2.6)):
            metal = mass @ z[:len(mass)]
            assert sum(r[side + "_mass"] for r in rows) == pytest.approx(mass.sum())
            assert sum(r[side + "_metal"] for r in rows) == pytest.approx(metal)
            assert sum((r[side] or 0.) * r[side + "_mass"] / scale for r in rows) == pytest.approx(metal)
    with pytest.raises(ValueError, match="SG"):
        g.swath_compare(p, z, p, z, observed_volumes=v, observed_sg=-1)


def test_interpolate_quarter_circle_analytic_and_precomputed_trace():
    radius = 200 / math.pi
    trace = minimum_curvature(ORIGIN, ARC)
    assert set(trace[-1]) == {"md", "enr", "dogleg_deg", "dls_deg_per_30m"}
    depths = [100., 0., 50., 5.25, 25., 89., 99.99]
    points = interpolate_md(ORIGIN, ARC, depths)
    assert points == interpolate_md(trace, depths) == interpolate_md(trace, depths=depths)
    assert points[0]["enr"] == trace[1]["enr"] and points[1]["enr"] == trace[0]["enr"]
    for md, point in zip(depths, points):
        theta = md / radius
        expected = [radius * (1 - math.cos(theta)), 0, -radius * math.sin(theta)]
        np.testing.assert_allclose(point["enr"], expected, rtol=0, atol=5e-14)
        np.testing.assert_allclose(point["tangent"], [math.sin(theta), 0, -math.cos(theta)], rtol=0, atol=1e-14)
        assert abs(point["azimuth_deg"] - 90) < 1e-13
        assert abs(point["dip_deg"] + 90 - md * .9) < 1e-13
    assert interpolate_md(trace, 50) == points[2:3]
    assert interpolate_md(trace, 110, end_depth=120)[0]["enr"] == pytest.approx([radius + 10, 0, -radius])
    with pytest.raises(ValueError, match="outside"):
        interpolate_md(trace, 100.01)


def test_wrap_north_and_station_extension():
    stations = [Station(5, 359, 0), Station(15, 1, 0)]
    first, middle, last = interpolate_md([3, 7, 8], stations, [2, 10, 25], end_depth=25)
    assert first["dip_deg"] == 0 and first["azimuth_deg"] == 359
    assert 0 <= middle["azimuth_deg"] < 1e-12
    assert last["azimuth_deg"] == 1


def test_curved_bench_exact_crossings_sg_and_metal():
    intervals = [Interval(0, 22, 20, sg=2), Interval(22, 40, None), Interval(42, 100, 40, sg=3)]
    rows = composite(intervals, mode="bench", bench_height=10, collar=ORIGIN, stations=ARC,
                     weight_mode="mass", top_cut=30, include_contributors=True)
    assert len(rows) == 7
    radius = 200 / math.pi
    for i, row in enumerate(rows[:-1], 1):
        assert abs(row["end"] - radius * math.asin(10 * i / radius)) < 1e-12
        assert abs(row["end_enr"][2] + 10 * i) < 1e-12
        assert row["end"] == rows[i]["start"] and row["end_enr"] == rows[i]["start_enr"]
        midpoint = (row["start"] + row["end"]) / 2
        assert row["mid_enr"] == interpolate_md(ORIGIN, ARC, midpoint)[0]["enr"]
    assert sum(r["sampled_length"] for r in rows) == pytest.approx(80)
    assert sum(r["missing_grade_length"] for r in rows) == pytest.approx(18)
    assert sum(r["gap_length"] for r in rows) == pytest.approx(2)
    assert sum(r["capped_length"] for r in rows) == pytest.approx(58)
    for field, cap in (("raw_grade", 40), ("grade", 30)):
        assert sum((r[field] or 0.) * r["weight_sum"] for r in rows) == pytest.approx(22 * 2 * 20 + 58 * 3 * cap)


def test_bench_double_crossing_tangency_and_station_precision():
    stations = [Station(0, 90, 45), Station(100, 90, -45)]
    rows = composite([Interval(0, 100, 1)], mode="bench", bench_height=10, collar=ORIGIN, stations=stations)
    assert [r["bench_index"] for r in rows] == [0, 1, 0]
    assert rows[0]["end"] + rows[1]["end"] == pytest.approx(100.)
    apex = interpolate_md(ORIGIN, stations, 50)[0]["enr"][2]
    tangent = composite([Interval(0, 100, 1)], mode="bench", bench_height=apex, collar=ORIGIN, stations=stations)
    assert len(tangent) == 1
    vertical = composite([Interval(0, 30, 1)], mode="bench", bench_height=10, bench_origin=3,
                         collar=[0, 0, 23], stations=[Station(0, 0, -90), Station(10, 0, -90)])
    assert [r["end"] for r in vertical] == [10, 20, 30]
    assert [r["bench_bottom"] for r in vertical] == [13, 3, -7]


def test_composite_top_cut_contributors_minimum_and_policies():
    source = [Interval(4, 5, 50, sg=3), Interval(1, 4, 2, sg=1), Interval(0, 1, -99)]
    assert "raw_grade" not in composite(source, 2)[0]
    kept = composite(source, 2, min_composite_length=1.5)
    assert [r["meets_min_length"] for r in kept] == [False, True, False]
    merged = composite(source, 2, weight_mode="mass", residual_policy="merge", top_cut=30,
                       include_contributors=True, collar=ORIGIN, stations=ARC)
    assert len(merged) == 2 and merged[1]["end"] == 5
    assert merged[1]["grade"] == (4 + 90) / 5
    assert merged[1]["raw_grade"] == (4 + 150) / 5
    assert merged[1]["capped_length"] == 1
    assert [c["source_index"] for c in merged[1]["contributors"]] == [1, 0]
    assert [c["weight"] for c in merged[1]["contributors"]] == [2, 3]
    assert merged[1]["mid_enr"] == interpolate_md(ORIGIN, ARC, 3.5)[0]["enr"]
    discarded = composite(source, 2, residual_policy="discard", min_composite_length=1.5)
    assert len(discarded) == 1 and discarded[0]["start"] == 2 and discarded[0]["end"] == 4
    distributed = composite(source, 2, residual_policy="distribute")
    assert len(distributed) == 3
    assert all(abs(r["end"] - r["start"] - 5 / 3) < 1e-14 for r in distributed)
    assert sum(r["grade"] * r["sampled_length"] for r in distributed) == pytest.approx(56)


def test_merge_never_crosses_lithology_or_domain():
    source = [Interval(0, 3, 1, domain="A", lithology="a"), Interval(3, 4, 20, domain="B", lithology="a"),
              Interval(4, 7, 7, domain="B", lithology="b")]
    rows = composite(source, 2, respect_domains=True, residual_policy="merge")
    assert [(r["start"], r["end"], r["grade"]) for r in rows] == [(0, 3, 1), (3, 4, 20), (4, 7, 7)]
    with pytest.raises(ValueError):
        composite(source, 2, mode="bench", bench_height=5)
    with pytest.raises(ValueError):
        composite(source, 2, top_cut=-1)
    with pytest.raises(ValueError):
        composite(source, 2, residual_policy="drop")


def _mask_swaths(p, z, q, y, bins, w, v):
    """Independent shared-edge mask implementation with the same weighted means."""
    results = []
    for a, b in zip(p.T, q.T):
        edges = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), bins + 1)
        i, j = (np.minimum(np.searchsorted(edges, x, side="right") - 1, bins - 1) for x in (a, b))
        for k in range(bins):
            ma, mb = i == k, j == k
            results.append((np.average(z[ma], weights=w[ma]), np.average(y[mb], weights=v[mb])))
    return results


def _measure(name, reference, kernel, minimum, number=3):
    # Both paths are warmed by the accuracy comparison. Measure complete
    # calls including validation, tree construction, grouping and output.
    slow = min(timeit.repeat(reference, repeat=3, number=1))
    fast = min(timeit.repeat(kernel, repeat=5, number=number)) / number
    speed = slow / fast
    print(f"{name} reference={slow * 1000:.3f} ms kernel={fast * 1000:.3f} ms speed={speed:.2f}x")
    # GitHub's shared machines are too uneven to hold the full factor.
    assert speed >= (minimum / 3 if os.environ.get("CI") else minimum), (name, slow, fast, speed)


def test_benchmark_idw():
    p, z, t = _cloud()

    def reference():
        return _brute_idw(p, z, t, 16)

    def kernel():
        return g.idw(p, z, t, neighbors=16)

    error = np.max(np.abs(reference() - kernel()))
    print(f"IDW max error={error:.3g}")
    assert error <= 1e-12
    _measure("IDW 2500x1000 k=16 vs stable sort", reference, kernel, 25)


def test_benchmark_sparse_variogram():
    p, z, _ = _cloud(4000)

    def reference():
        return _all_pairs(p, z, .02)

    def kernel():
        return g.experimental_variogram(p, z, max_lag=.02)

    error = _check_bins(kernel(), reference())
    print(f"sparse max error={error:.3g}")
    _measure("sparse variogram 4000 r=.02 vs pdist", reference, kernel, 15)


def test_benchmark_batch_ok():
    p, z, t = _cloud(64, 512)

    def reference():
        return [_direct_ok(p, z, [x], MODEL) for x in t]

    def kernel():
        kernels._cached_factor.cache_clear()
        return g.ordinary_kriging_batch(p, z, t, MODEL)

    rows = kernel()
    direct = _check_ok(rows, reference())
    cached = _check_ok(rows, [g.ordinary_kriging(p, z, [x], MODEL) for x in t])
    print(f"OK max error direct={direct:.3g} cached single={cached:.3g}")
    _measure("OK 64x512 cold batch vs direct single", reference, kernel, 25)


def test_benchmark_weighted_swath():
    rng = np.random.default_rng(1527)
    p, q = rng.random((2, 100000, 3))
    z, y, w, v = rng.random((4, len(p)))

    def reference():
        return _mask_swaths(p, z, q, y, 500, w, v)

    def kernel():
        return g.swath_compare(p, z, q, y, bins=500, observed_weights=w, estimated_weights=v)

    actual = [(r["observed"], r["estimated"]) for rows in kernel().values() for r in rows]
    error = np.abs(np.subtract(reference(), actual)).max()
    print(f"swath max error={error:.3g}")
    assert error <= 1e-12
    _measure("weighted swath 100000 per support 500 bins vs masks", reference, kernel, 10)

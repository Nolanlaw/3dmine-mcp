"""Phase 4 geometry oracles. Rebuild the Phase 3 matrix from seed 2603."""

from collections import OrderedDict
from itertools import product
import json
import math
from sys import getsizeof
from unittest.mock import patch

import numpy as np
import pytest

from dmine_agent.headless import mesh_firewall as mesh, modeling, topic_audit as topic
from dmine_agent.headless._spatial import exact
from dmine_agent.headless.spatial_bvh import BVH3D, exact_winding_numbers


V = np.vstack((np.zeros(3), np.eye(3)))
F = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
THIN = np.array([1., 1e-9, 1e-9])


def _surface(vertices, faces=F):
    return dict(vertices=np.asarray(vertices, float), faces=np.asarray(faces, int))


def _refine(surface):
    vertices, faces, mids = surface["vertices"].tolist(), [], {}

    def midpoint(i, j):
        key = min(i, j), max(i, j)
        if key not in mids:
            mids[key] = len(vertices)
            vertices.append(((np.array(vertices[i]) + vertices[j]) / 2).tolist())
        return mids[key]

    for a, b, c in surface["faces"]:
        x, y, z = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        faces.extend([[a, x, z], [x, b, y], [z, y, c], [x, y, z]])
    return _surface(vertices, faces)


def _box(low, high, notch=None):
    a, b, c = low
    x, y, z = high
    ring = [(a, b), (x, b), (x, y), (a, y)]
    if notch is not None:
        ring[2:3] = [(x, notch), (notch, notch), (notch, y)]
    n = len(ring)
    vertices = [(i, j, h) for h in (c, z) for i, j in ring]
    faces = []
    for i in range(1, n - 1):
        faces.extend([[0, i+1, i], [n, n+i, n+i+1]])
    for i in range(n):
        j = (i + 1) % n
        faces.extend([[i, j, n+j], [i, n+j, n+i]])

    def side(p):
        distance = np.minimum(p - low, high - p).min(axis=1)
        if notch is not None:
            distance = np.minimum(distance, notch - p[:, :2].min(axis=1))
        return np.sign(distance)

    surface = _surface(vertices, faces)
    return (_refine(surface) if notch is not None else surface), side


def _tet(scale):
    def side(p):
        u = p / scale
        d = np.minimum(u.min(axis=1), 1 - u.sum(axis=1))
        return np.sign(np.where(abs(d) < 2e-15, 0, d))

    return _surface(V * scale), side


def _matrix():
    rng = np.random.default_rng(2603)
    cube = _box([0]*3, [1]*3)
    outer = _box([0]*3, [10]*3, 4)
    hole = _box([1]*3, [9]*3, 3)
    isle = _box([1.5, 1.5, 2], [2.5, 2.5, 8])
    for n in (1, 2, 3):
        grid = list(product([-.5, 0, .5, 1, 1.5], repeat=3))
        grid.extend([[.1, .2, 0], [0, .3, 0], [0, 1, 0], [.5, .5, .5]])
        yield "boundary", n, [cube], grid, [1.5]*3
        fixed = [[2, 2, 5], [2, 2, 2], [1, 1, 1], [1, 2, 3], [1.5, 1.5, 2], [2.5, 2.5, 8],
                 [4, 4, 4], [5, 5, 5], [3, 3, 3], [0, 0, 0], [1.25, 1.5, 1.5], [7.5, 2, 3],
                 [3.5, 7.5, 5], [5, 5, 10]]
        centers = fixed + rng.uniform(-1, 11, (40, 3)).tolist()
        sizes = [[1.5]*3]*len(fixed) + rng.uniform(.001, 4, (40, 3)).tolist()
        for name in ("concave_combined", "concave_separate"):
            yield name, n, [outer, hole, isle], centers, sizes
        yield "explicit_void", n, [outer, isle, hole], centers, sizes

    for n in (2, 3):
        centers = [[.5]*3, [.6, .7, .8], [1.5]*3, [.4]*3]
        yield "enclosed_ore", n, [cube], centers, [3]*3
        yield "enclosed_void", n, [_box([-2]*3, [3]*3), cube], centers, [3]*3
        for i, width in enumerate((1e-9, 1e-5, .05)):
            spike = _box([-1, -width/2, -width/2], [2, width/2, width/2])
            yield f"spike{i}", n, [spike], [[.5, 0, 0], [0]*3, [.5, .25, .25], [.5, 1, 1]], [1]*3
        special = [[.2]*3, [.5]*3, [1]*3, [1, 0, 0], [0]*3, [.5, .5, 0], [.25, .25, .5], [.25]*3]
        centers = np.vstack((special, rng.uniform(-.1, 1.1, (168, 3))))
        sizes = np.vstack((np.full((8, 3), .75), rng.uniform(.001, .75, (168, 3))))
        yield "oblique", n, [_tet(np.ones(3))], centers, sizes
        yield "sliver_tet", n, [_tet(THIN)], centers * THIN, sizes * THIN
        yield "overlap", n, [cube, _box([.5]*3, [1.5]*3)], centers[:32], sizes[:32]
    yield "sliver_repro", 2, [_tet(THIN)], [[.86, 2e-10, 4e-10]], [.1, 1e-10, 1e-10]
    for x, h in product((0., 1e12), (1., .0004)):
        layer = _box([x, 0, 0], [x + 1, 1, h])
        yield f"translated_{x}_{h}", 3, [layer], [[x + .5, .5, h/2], [x + .6, .4, h/2]], [.1, .1, h/2]


def _layout(name, parts):
    solids = [surface for surface, _ in parts]
    if name.endswith("_void"):
        return solids[:-1], solids[-1:]
    if name.startswith("concave"):
        solids[1] = _surface(solids[1]["vertices"], solids[1]["faces"][:, ::-1])
    if name == "concave_combined":
        offsets = np.cumsum([0] + [len(item["vertices"]) for item in solids[:-1]])
        vertices = np.vstack([item["vertices"] for item in solids])
        faces = np.vstack([item["faces"] + offset for item, offset in zip(solids, offsets, strict=True)])
        solids = [_surface(vertices, faces)]
    return solids, []


def _combine(name, sides, n):
    interior = sides[0] > 0
    if name.startswith("concave"):
        interior = (interior & (sides[1] < 0)) | (sides[2] > 0)
    elif name == "explicit_void":
        interior = (interior | (sides[1] > 0)) & (sides[2] < 0)
    elif name == "enclosed_void":
        interior &= sides[1] < 0
    elif name == "overlap":
        interior |= sides[1] > 0
    return interior.reshape(-1, n**3).sum(axis=1)


def _samples(centers, sizes, n):
    offsets = np.array(list(product((np.arange(n) + .5) / n - .5, repeat=3)))
    return (centers[:, None] + sizes[:, None] * offsets).reshape(-1, 3)


def _grid_rows(centers, sizes):
    return [[*c, *size, 25., -99., "Ore"] for c, size in zip(centers, sizes, strict=True)]


def _check_public(centers, sizes, n, surfaces, voids, expected):
    rows = _grid_rows(centers, sizes)
    options = dict(divisions=n, void_surfaces=voids, ore_label="Ore", default_density=2.)
    report = topic.audit_reserve_grid(rows, surfaces, **options)
    volumes = sizes.prod(axis=1)
    total = math.fsum(volumes * expected / n**3)
    assert report["selected_cells"] == np.count_nonzero(expected)
    for key, target in (("volume_m3", total), ("ore_tonnes", total*2), ("metal_tonnes", total*.5)):
        assert math.isclose(report[key], target, rel_tol=1e-12)
    singles = [topic.audit_reserve_grid([row], surfaces, **options)["volume_m3"] for row in rows]
    np.testing.assert_allclose(np.array(singles) / volumes * n**3, expected, rtol=0, atol=1e-10)


def test_phase3_all_blocks_with_and_without_pruning():
    cells = probes = slivers = 0
    for name, n, parts, centers, sizes in _matrix():
        centers = np.asarray(centers, float)
        sizes = np.broadcast_to(np.asarray(sizes, float), centers.shape).copy()
        samples = _samples(centers, sizes, n)
        solids, voids = _layout(name, parts)
        shells = topic._reserve_shells(solids, voids)
        assert len(shells) == len(parts)
        expected = _combine(name, [side(samples) for _, side in parts], n)
        direct = [topic._point_locations(samples, s.triangles, bvh=s.bvh) for s in shells]
        sides = [np.where(x == topic._BOUNDARY, 0, np.where(x == topic._INSIDE, 1, -1)) for x in direct]
        np.testing.assert_array_equal(_combine(name, sides, n), expected, err_msg=name)
        fractions = topic._reserve_fractions(centers, sizes, shells, n)
        np.testing.assert_allclose(fractions * n**3, expected, rtol=0, atol=1e-12, err_msg=name)
        _check_public(centers, sizes, n, solids, voids, expected)
        cells += len(centers)
        probes += len(samples)
        slivers += len(centers) if name.startswith("sliver") else 0
    assert (cells, probes, slivers) == (1690, 24840, 353)


def test_r0_exterior_center_never_broadcast_as_ore():
    surface, _ = _tet(THIN)
    assert mesh.audit_mesh(**surface)["ok"]
    c = np.array([[.86, 2e-10, 4e-10]])
    size = np.array([[.1, 1e-10, 1e-10]])
    tree = BVH3D(surface["vertices"][F])
    eps = topic._shell_epsilon(tree)
    assert tree.boxes_intersect_any(c - size/2, c + size/2, eps)[0]
    assert not tree.boxes_may_cross(c - size/2, c + size/2, eps)[0]
    assert tree.winding_numbers(c)[0] == 0
    result = topic.audit_reserve_grid(_grid_rows(c, size), [surface], divisions=2,
                                      ore_label="Ore", default_density=2.)
    assert result["selected_cells"] == 0 and result["volume_m3"] == 0.


@pytest.mark.parametrize("h", [1e-9, 1e-12])
def test_exact_winding_scalar_batch_and_bvh_leaves(h):
    scale = [1, h, h]
    points = np.array([[.86, .2, .4], [.2, .2, .2], [.6, .1, .1], [.75, .25, .25]]) * scale
    expected = np.array([0., 1., 1., 0.])
    surface = _surface(V * scale)
    tri = surface["vertices"][F]
    np.testing.assert_array_equal(exact_winding_numbers(points, tri), expected)
    np.testing.assert_array_equal(BVH3D(tri[:, ::-1]).winding_numbers(np.tile(points, (160, 1))),
                                  np.tile(-expected, 160))
    for _ in range(3):
        surface = _refine(surface)
    tree = BVH3D(surface["vertices"][surface["faces"]])
    np.testing.assert_allclose(tree.winding_numbers(points, beta=10.), expected, atol=1e-12)
    # Exact shared-edge and vertex ownership on a triangulated face.
    cube, _ = _box([0]*3, [1]*3)
    winding, boundary = exact.ray_locations(np.array([[.5]*3, [.5, .5, 1], [0, 0, 0], [1, 1, -1.]]),
                                            cube["vertices"][cube["faces"]])
    assert winding.tolist() == [1, 0, 0, 0]
    assert boundary.tolist() == [False, True, True, False]


@pytest.mark.parametrize("h", [2.**-30, 2.**-40])
def test_oblique_sliver_boundary_does_not_swallow_the_interior(h):
    # Dyadic shears preserve these barycentric coordinates exactly. The long
    # diagonal gives all three world axes a span of order one.
    transform = np.array([[1, 1, 1], [-h, h, 0], [-h, 0, h]])
    vertices = V @ transform
    assert mesh.audit_mesh(vertices, F, tolerance=1e-15)["ok"]
    points = np.array([[.25]*3, [.5]*3, [.5, .25, .25], [.75, .125, .0625]]) @ transform
    assert topic._point_locations(points, vertices[F]).tolist() == [
        topic._INSIDE, topic._OUTSIDE, topic._BOUNDARY, topic._INSIDE]


def test_well_conditioned_grid_avoids_exact_fallback():
    centers = np.random.default_rng(20261229).uniform(0, 10, (5000, 3))
    size = np.full_like(centers, .18)
    probes = _samples(centers, size, 3)
    void, cut = _box([1]*3, [3]*3)
    with patch.object(exact, "ray_locations", side_effect=AssertionError("unexpected fallback")):
        for shell, side in (_box([0]*3, [10]*3), _tet(np.full(3, 10.))):
            for holes in ([], [void]):
                shells = topic._reserve_shells([shell], holes)
                got = topic._reserve_fractions(centers, size, shells, 3)
                interior = side(probes) > 0
                if holes:
                    interior &= cut(probes) < 0
                np.testing.assert_array_equal(got, interior.reshape(-1, 27).mean(axis=1))


def test_translated_layer_keeps_54_interior_samples():
    x = 1e12
    layer, _ = _box([x, 0, 0], [x + 1, 1, .0004])
    centers = np.array([[x + .5, .5, .0002], [x + .6, .4, .0002]])
    samples = _samples(centers, np.tile([.1, .1, .0002], (2, 1)), 3)
    triangles = layer["vertices"][layer["faces"]]
    assert topic._point_locations(samples, triangles).tolist() == [topic._INSIDE] * 54
    faces = np.array([[x + .5, .5, 0], [x + .5, .5, .0004], [x, .5, .0001]])
    assert topic._point_locations(faces, triangles).tolist() == [topic._BOUNDARY]*3


@pytest.mark.parametrize("count", [128, 256, 512, 1024, 12000])
def test_nonmanifold_adjacency_and_duplicate_pair_count(count):
    faces = np.tile([0, 1, 2], (count, 1))
    graph = mesh._topology_csr(faces, 3)
    assert len(graph.neighbors) <= 6 * (count - 1)
    assert graph.counts.tolist() == [count]*3
    with patch.object(mesh, "_AUDIT_CACHE", OrderedDict()) as cache:
        mesh.audit_mesh(V, F)
        keys = list(cache)
        report = mesh.audit_mesh(V[:3], faces)
        assert not report["ok"] and report["components"] == 1
        assert len(report["nonmanifold_edges"]) == 3
        assert report["self_intersection_count"] == count * (count - 1) // 2
        assert report["self_intersections_truncated"]
        assert len(report["self_intersections"]) == 4096
        assert list(cache) == keys


def test_byte_eviction_and_large_entry_does_not_evict_hot_mesh(monkeypatch):
    cache = OrderedDict()
    monkeypatch.setattr(mesh, "_AUDIT_CACHE", cache)
    mesh.audit_mesh(V, F)
    weight = next(iter(cache.values())).weight
    budget = 2 * weight + 1024
    monkeypatch.setattr(mesh, "_CACHE_MAX_BYTES", budget)
    for offset in range(10):
        mesh.audit_mesh(V + offset, F)
        assert sum(entry.weight for entry in cache.values()) + getsizeof(cache) <= budget
    assert len(cache) == 2
    keys = list(cache)
    monkeypatch.setattr(mesh, "_CACHE_MAX_ENTRY_BYTES", weight - 1)
    mesh.audit_mesh(V + 100, F)
    assert list(cache) == keys


def test_geometry_facades_resolve_active_hooks():
    with (patch.object(mesh, "_AUDIT_CACHE", OrderedDict()),
          patch.object(mesh, "_topology_csr", wraps=mesh._topology_csr) as topology,
          patch.object(mesh, "_triangle_contact", wraps=mesh._triangle_contact) as contact,
          patch.object(mesh, "_winding_numbers", wraps=mesh._winding_numbers) as winding,
          patch.object(BVH3D, "_pair_batches", autospec=True, side_effect=BVH3D._pair_batches) as pairs):
        report = mesh.audit_mesh(np.vstack((10*V, V + .5)), np.vstack((F, F[:, ::-1] + 4)))
        assert report["ok"]
        assert topology.called and contact.called and winding.called and pairs.called
    solids = [_surface(10*V), _surface(5*V + .1, F[:, ::-1]), _surface(V + .5)]
    with (patch.object(mesh, "_shells_intersect", wraps=mesh._shells_intersect) as contact,
          patch.object(topic, "_reserve_shells", wraps=topic._reserve_shells) as shells,
          patch.object(topic, "_reserve_fractions", wraps=topic._reserve_fractions) as fractions,
          patch.object(topic, "_point_locations", wraps=topic._point_locations) as locations):
        report = topic.audit_reserve_grid([[.75]*3 + [.125]*3 + [10, 2, "ore"]], solids,
                                          divisions=3, ore_label="ore", default_density=2.)
        assert report["selected_cells"] == 1
        assert shells.called and fractions.called and contact.called and locations.called
        locations.reset_mock()
        assert topic._inside_vertical([[.1]*3], V, F)[0]
        locations.assert_called_once()


@pytest.mark.parametrize("scale", [1e80, 1e104])
def test_extreme_mass_properties_are_finite_or_rejected(scale):
    with np.errstate(all="raise"):
        report = mesh.audit_mesh(V * scale, F)
    json.dumps(report, allow_nan=False)
    assert report["surface_area"] == pytest.approx((3 + math.sqrt(3)) * .5 * scale * scale)
    if scale == 1e80:
        assert report["ok"] and report["signed_volume"] == pytest.approx(1e240 / 6)
        assert report["centroid"] == pytest.approx([2.5e79]*3)
    else:
        assert not report["ok"] and not report["valid_solid"]


def test_reserve_mass_near_float_limit():
    cube, _ = _box([0]*3, [1]*3)
    row = [.5, .5, .5, 1., 1., 1., 50., 1.79e308, "ore"]
    options = dict(divisions=1, ore_label="ore", default_density=2.)
    report = topic.audit_reserve_grid([row], [cube], **options)
    assert report["metal_tonnes"] == 8.95e307 and report["grade_percent"] == 50.
    with pytest.raises(ValueError, match="finite"):
        topic.audit_reserve_grid([row, row], [cube], **options)


def test_reject_boolean_and_complex_mesh_elements_before_numpy_cast():
    vertices, faces = V.tolist(), F.tolist()
    vertices[0][0] = False
    faces[0][0] = False
    invalid = [(vertices, F), (V, faces), (V, [[True, 1, 2]]), (V, F.astype(complex)),
               (V.astype(complex) + 5j, F), (V.astype(complex) + complex(0, math.inf), F)]
    for points, indices in invalid:
        with pytest.raises(ValueError):
            mesh.audit_mesh(points, indices)


def test_section_signs_survive_product_underflow():
    t = 1e-200
    surface = _surface([[0, -t, 0], [2, t, 0], [0, t, 2]], [[0, 1, 2]])
    report = modeling.section(surface, [[[1, 0, 0], [0, 0, 1]]], 0)
    assert report["length_m"] == math.sqrt(2) and report["hausdorff_m"] == 0

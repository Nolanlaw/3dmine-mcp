"""Differential and throughput checks for the Phase 2 headless geometry kernels."""

import os
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from itertools import combinations, product
import math
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest

from dmine_agent.headless import blk_parser, mesh_firewall as mesh, modeling, topic_audit as topic
from dmine_agent.headless.spatial_bvh import BVH3D
from dmine_agent.qa.metamorphic_suite import FACES as BOX, box


V = np.vstack((np.zeros(3), np.eye(3)))
F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def _surface(vertices, faces=F):
    return {"vertices": vertices, "faces": faces}


def _timed(operation, repetitions=3):
    timings = []
    for _ in range(repetitions):
        start = perf_counter()
        result = operation()
        timings.append(perf_counter() - start)
    return median(timings), result


def _speedup(label, before, after):
    print(f"{label}  {before * 1000:.2f} ms → {after * 1000:.2f} ms  ({before / after:.2f}×)")
    # GitHub's shared machines are too uneven to hold the full factor.
    assert before / after >= (3 if os.environ.get("CI") else 10), (label, before, after)


@pytest.mark.parametrize("n,eps", [(0, 0.), (4, .01), (9, 0.), (69, .02), (389, 0.), (1025, .003)])
def test_flat_tree_against_all_pairs(n, eps):
    rng = np.random.default_rng(n)
    tri = rng.random((n, 1, 3)) + rng.uniform(-.1, .1, (n, 3, 3))
    tri[:, :, 0] *= .001
    other = rng.random((97, 3, 3)) * [.001, 1, 1]
    a, b = BVH3D(tri), BVH3D(other)
    assert sorted(a.order.tolist()) == list(range(n))
    if n:
        assert a.count.max() <= 8 and (n < 4 or a.count[a.count > 0].min() >= 4)
        assert np.max(np.linalg.norm(tri - a.centroid[0], axis=2)) <= a.radius[0] + 1e-14
    for tree in (a, b):
        expected = ((a.tri_min[:, None] <= tree.tri_max + eps) &
                    (a.tri_max[:, None] >= tree.tri_min - eps)).all(axis=-1)
        if tree is a:
            expected = np.triu(expected, k=1)
            first, second = a.self_overlap_pairs(eps)
            assert np.all(first < second)
        else:
            first, second = a.cross_overlap_pairs(b, eps)
            np.testing.assert_array_equal(a.boxes_intersect_any(b.tri_min, b.tri_max, eps),
                                          expected.any(axis=0))
        actual = np.zeros_like(expected)
        actual[first, second] = True
        assert len(first) == expected.sum()
        np.testing.assert_array_equal(actual, expected)


def _torus(m=16, n=10):
    vertices, faces = [], []
    for i, j in np.ndindex(m, n):
        u, v = 2 * math.pi * i / m, 2 * math.pi * j / n
        r = 3 + math.cos(v)
        vertices.append([r * math.cos(u), r * math.sin(u), math.sin(v)])
        a, b = i * n, ((i + 1) % m) * n
        k = (j + 1) % n
        faces.extend([[a + j, b + j, b + k], [a + j, b + k, a + k]])
    return np.array(vertices), np.array(faces)


def test_torus_genus_boundary_and_fast_winding():
    p, f = _torus()
    result = mesh.audit_mesh(p, f)
    assert result["valid_solid"] and result["euler_characteristic"] == 0 and result["genus"] == 1
    tree = BVH3D(p[f])
    np.testing.assert_allclose(tree.area[0], result["surface_area"])
    np.testing.assert_allclose(tree.area_normal_sum[0], 0., atol=1e-13)
    probes = np.vstack(([[3, 0, 0], [0, 0, 0], [200, 0, 0]],
                         np.random.default_rng(19).uniform([-5, -5, -1.25], [5, 5, 1.25], (800, 3))))
    exact = mesh._winding_numbers(probes, p[f])
    assert (np.abs(exact[:3]) >= .5).tolist() == [True, False, False]
    for beta in (1.05, 2., 4.):
        approx = tree.winding_numbers(probes, beta=beta)
        np.testing.assert_array_equal(np.abs(approx) >= .5, np.abs(exact) >= .5)
    assert tree.point_boundary_mask(p, 1e-10).all()
    assert tree.point_boundary_mask(p[f].mean(axis=1), 1e-10).all()
    assert not tree.point_boundary_mask(probes[:3], 1e-10).any()


def test_winding_dipole_sign_and_ambiguous_open_patch():
    # An open patch exercises a nonzero dipole, unlike a complete closed shell.
    face = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    tri = np.tile(face[None], (75, 1, 1))
    tree = BVH3D(tri)
    probes = np.array([[.25, .25, 100], [.25, .25, -100], [.25, .25, 2.5]])
    exact = mesh._winding_numbers(probes, tri)
    actual = tree.winding_numbers(probes)
    assert actual[0] < 0 < actual[1]
    np.testing.assert_allclose(actual[:2], exact[:2], rtol=1e-4)
    assert actual[2] == exact[2]
    np.testing.assert_array_equal(tree.winding_numbers(probes, exact_threshold=75), exact)


def _scalar_contacts(p, f):
    canonical = np.sort(f, axis=1)
    a, b, c = p[canonical].transpose(1, 0, 2)
    drop = np.abs(np.cross(b - a, c - a)).argmax(axis=1).tolist()
    xyz, faces = p.tolist(), canonical.tolist()
    return [(i, j) for i, j in combinations(range(len(f)), 2)
            if mesh._triangle_contact(xyz, faces[i], faces[j], drop[i])]


@pytest.mark.parametrize("ratio", [1e-6, 2e-7, 1e-7, 5e-8, 1e-8])
def test_slivers_vs_adaptive_scalar_predicates(ratio):
    t = 10000 * ratio
    v = np.array([[0., 0., 0.], [10000, t, 0], [8000, -t, 0], [3000, 0, t]])
    p = np.vstack((v, v * [-1, 1, 1] + [10500, 0, t / 10]))
    faces = np.vstack((F[:, ::-1], F + 4))
    rng = np.random.default_rng(229)
    for rotation in (np.eye(3), *(np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(3))):
        perm = rng.permutation(len(p))
        points = p[perm] @ rotation
        indices = np.argsort(perm)[rng.permutation(faces)]
        indices = np.roll(indices, rng.integers(3), axis=1)
        expected = _scalar_contacts(points, indices)
        result = mesh.audit_mesh(points, indices)
        assert expected and result["self_intersections"] == expected
        assert result["watertight"] and not result["embedded_manifold"]
    for gap in (1e-8, 1e-12):
        parallel = np.vstack((v[:3], v[:3] + [0, 0, gap]))
        result = mesh.audit_mesh(parallel, np.arange(6).reshape(2, 3), tolerance=2e-5)
        assert result["self_intersections"] == result["zero_area_faces"] == []


def test_three_nested_shells_and_cached_repair():
    p = np.vstack((10 * V, 5 * V + .1, V + .5))
    f = np.vstack((F, F + 4, F + 8))
    f[1] = f[1, ::-1]
    assert mesh.audit_mesh(p, f)["winding_edges"]
    with patch.object(mesh, "_topology_csr", wraps=mesh._topology_csr) as build:
        fixed = mesh.repair_winding(p, f)
        assert build.call_count <= 1  # at most the final validation of the repaired mesh
    report = mesh.audit_mesh(p, fixed)
    assert report["ok"] and report["euler_characteristic"] == 6 and report["genus"] == 0
    assert report["signed_volume"] == pytest.approx(146.)
    np.testing.assert_allclose(report["component_signed_volumes"], np.array([1000, -125, 1]) / 6)
    np.testing.assert_allclose(report["centroid"], [(2500 - 125 * 1.35 + .75) / 876] * 3)


def test_csr_fans_duplicate_edges_and_bfs_compatibility():
    for f in (np.vstack((F, np.where(F, F + 3, 0))), np.vstack((F, [0, 1, 4], [1, 0, 5])),
              np.array([[0, 0, 1], [2, 0, 1], [3, 2, 1], [1, 1, 1]])):
        edges, adjacent, split = mesh._topology(f)
        graph = mesh._topology_csr(f, int(f.max()) + 1)
        assert len(edges) == len(graph.edges) and graph.split == split
        assert graph.indptr[-1] == len(graph.neighbors) == sum(map(len, adjacent.values()))
        groups, flips, sense = mesh._components(len(f), adjacent)
        actual, parities, orientable = mesh._csr_components(graph)
        assert groups == actual and sense == orientable
        assert [flips[i] for i in range(len(f))] == parities.tolist()
    assert mesh._topology(np.vstack((F, np.where(F, F + 3, 0))))[2] == [0]


def test_lru_is_content_addressed_and_results_are_isolated():
    points = V.copy()
    report = mesh.audit_mesh(points, F)
    report["component_genera"].append(77)
    report["centroid"][0] = -1
    report["self_intersections"].append((1, 2))
    with ThreadPoolExecutor(max_workers=4) as workers:
        copies = list(workers.map(lambda _: mesh.audit_mesh(points.copy(), F.copy()), range(16)))
    for other in copies:
        assert other["centroid"][0] == .25 and other["component_genera"] == [0]
        assert not other["self_intersections"]
    assert len({id(item["centroid"]) for item in copies}) == len(copies)
    points[1, 0] = 2
    assert mesh.audit_mesh(points, F)["signed_volume"] == pytest.approx(1 / 3)
    assert mesh.audit_mesh(points, F, tolerance=10)["zero_area_faces"] == list(range(4))
    assert not mesh.audit_mesh(points, F[:, ::-1])["ok"]


def test_100_disjoint_oblique_tetrahedra_cold_and_cached():
    # Identical XY footprints. All 79,800 boxes overlap but the inclined layers
    # are disjoint. Scalar contacts alone are a lower bound on the old audit.
    tet = np.array([[.3, .3, .6003], [1., 0., 1.], [0., 1., 1.], [0., 0., 0.]])
    p = np.vstack([tet + [0., 0., i * .003] for i in range(100)])
    f = np.vstack([F[:, ::-1] + 4 * i for i in range(100)])
    baseline, contacts = _timed(lambda: _scalar_contacts(p, f))
    assert not contacts
    with patch.object(mesh, "_AUDIT_CACHE", OrderedDict()):
        def cold():
            mesh._AUDIT_CACHE.clear()
            return mesh.audit_mesh(p, f)

        elapsed, report = _timed(cold)
        cached, repeat = _timed(lambda: mesh.audit_mesh(p, f))
    assert report == repeat and report["ok"] and report["components"] == 100
    assert report["signed_volume"] == pytest.approx(.005)
    _speedup("100 disjoint tetrahedra, scalar contacts / cold audit", baseline, elapsed)
    _speedup("100 disjoint tetrahedra, cold / cache", elapsed, cached)


def _all_samples(centres, size):
    offsets = (np.arange(3) + .5) / 3 - .5
    return centres[:, None] + size[:, None] * np.array(list(product(offsets, repeat=3)))


def _exact_fraction(centres, size, triangles):
    # Independent full expansion. Random probes below are separated from box faces.
    samples = _all_samples(centres, size)
    winding = mesh._winding_numbers(samples.reshape(-1, 3), triangles)
    return (np.abs(winding) >= .5).reshape(-1, 27).mean(axis=1)


def test_reserve_5000_blocks_vs_full_expansion():
    rng = np.random.default_rng(128)
    centres = rng.uniform(0, 10, (5000, 3))
    size = np.full_like(centres, .18)
    vertices = box([0.] * 3, [10.] * 3)
    shells = topic._reserve_shells([_surface(vertices, BOX)], [])
    hits = shells[0].bvh.boxes_intersect_any(centres - size / 2, centres + size / 2)
    assert .05 < hits.mean() < .15
    before, expected = _timed(lambda: _exact_fraction(centres, size, vertices[BOX]))
    elapsed, actual = _timed(lambda: topic._reserve_fractions(centres, size, shells, 3))
    samples = _all_samples(centres, size)
    analytic = ((samples > 0) & (samples < 10)).all(axis=2).mean(axis=1)
    np.testing.assert_array_equal(actual, analytic)
    assert np.max(np.abs(expected - actual)) < 1e-12
    _speedup("5000 boxes × 27", before, elapsed)


def test_tetrahedron_plane_refinement_and_tangencies():
    for side, tangent in ((2, (2, 0, 1)), (10, (0, 10, 1))):
        v = side * V
        probes = np.array([tangent, [0, 0, 0], [.5, .5, side - 1], [.25, .25, .25]])
        assert topic._point_locations(probes, v[F]).tolist() == [0, 2, 2, 1]
        assert topic._inside_vertical(probes, v, F).tolist() == [False, False, False, True]
    rng = np.random.default_rng(301)
    centres = rng.uniform(0, 10, (5000, 3))
    size = rng.uniform(.05, .35, centres.shape)
    samples = _all_samples(centres, size)
    analytic = ((samples > 0).all(axis=2) & (samples.sum(axis=2) < 10)).mean(axis=1)
    shells = topic._reserve_shells([_surface(10 * V)], [])
    np.testing.assert_array_equal(topic._reserve_fractions(centres, size, shells, 3), analytic)


def test_reserve_exact_categories_duplicates_island_and_explicit_void():
    outer = _surface(10 * V)
    duplicate = _surface(10 * V, np.roll(F[::-1], 1, axis=1))
    shells = [outer, duplicate, _surface(5 * V + .1, F[:, ::-1]), _surface(V + .5)]
    assert len(topic._reserve_shells(shells, [])) == 3
    rows = [[x, y, z, .125, .125, .125, 10, 2, label] for x, y, z, label in
            [(6, 1, 1, "非矿"), (2, 1, 1, "矿"), (.75, .75, .75, "矿")]]
    options = dict(ore_label="矿", default_density=2.7)
    result = topic.audit_reserve_grid(rows, shells, divisions=3, **options)
    assert result["selected_cells"] == 2
    assert result["ore_tonnes"] == result["other_tonnes"] == 2 * .125 ** 3
    result = topic.audit_reserve_grid(rows, shells, divisions=3, void_surfaces=[shells[-1]], **options)
    assert result["selected_cells"] == 1 and result["ore_tonnes"] == 0
    for invalid in (True, 2., np.int64(2), 4):
        with pytest.raises(ValueError, match="divisions"):
            topic.audit_reserve_grid(rows, shells, divisions=invalid, **options)


def test_large_section_matches_single_closed_slice():
    count = 12000
    vertices = (V[None, :, :] + np.arange(count)[:, None, None] * [0., 2., 0.]).reshape(-1, 3)
    faces = (F[None, :, :] + 4 * np.arange(count)[:, None, None]).reshape(-1, 3)
    ring = np.array([[.8, .2, 0], [0, .2, 0], [0, .2, .8], [.8, .2, 0]])
    expected = modeling.section(_surface(V), [ring], .2)
    actual = modeling.section(_surface(vertices, faces), [ring], .2)
    assert actual == expected and actual["hausdorff_m"] == 0.
    with pytest.raises(ValueError):
        modeling.section(_surface(vertices, faces), [ring[:-1]], .2)


def _stats(data, **kwargs):
    stream = io.StringIO(data) if isinstance(data, str) else io.BytesIO(data)
    with patch.object(Path, "open", return_value=stream):
        return blk_parser.block_text_stats("blocks.csv", **kwargs)


def _scalar_stats(raw):
    # Same per-record statistics as the pre-vectorization implementation.
    counts, sums, missing = Counter(), Counter(), Counter()
    minimum, maximum = {}, {}
    with io.BytesIO(raw) as stream:
        assert stream.readline().isascii()
        for line in stream:
            if not line.isascii():
                line.decode("utf-8", errors="strict")
        stream.seek(0)
        rows = csv.reader(io.TextIOWrapper(stream, encoding="gb18030", newline=""), strict=True)
        names = [name.strip().casefold() for name in next(rows)]
        n = 0
        for line, row in enumerate(rows, 2):
            if not any(value.strip() for value in row):
                continue
            if len(row) != len(names):
                raise ValueError(f"block text column mismatch at line {line}")
            n += 1
            for name, value in zip(names, row):
                measurement = float(value) if value.strip() else -99.
                if not math.isfinite(measurement):
                    raise ValueError(f"nonfinite block text value at line {line}")
                if value.strip() == "" or (name not in {"x", "y", "z"} and measurement == -99.):
                    if name in {"x", "y", "z"}:
                        raise ValueError(f"missing coordinate at line {line}")
                    missing[name] += 1
                    continue
                counts[name] += 1
                sums[name] += measurement
                minimum[name] = min(measurement, minimum.get(name, math.inf))
                maximum[name] = max(measurement, maximum.get(name, -math.inf))
    return {"encoding": "gb18030", "rows": n, "columns": names, "statistics": {
        name: {"count": counts[name], "missing": missing[name], "min": minimum.get(name),
               "max": maximum.get(name), "mean": sums[name] / counts[name] if counts[name] else None}
        for name in names
    }}


def test_streaming_100k_csv_exact_statistics_and_throughput():
    raw = ("X,Y,Z,SG,Fe\n" + "".join(f"{i},2,3,2.73,{-99 if i % 7 == 0 else 10.25}\n"
                                   for i in range(100000))).encode("ascii")
    before, expected = _timed(lambda: _scalar_stats(raw))
    elapsed, result = _timed(lambda: _stats(raw), 5)
    assert result == expected and result["statistics"]["fe"]["missing"] == 14286
    _speedup("100000 × 5 CSV", before, elapsed)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "gb18030", "cp936"])
@pytest.mark.parametrize("sep", [",", "\t", ";", " "])
def test_streaming_multibyte_categorical_and_custom_sentinel(encoding, sep):
    text = ("X,Y,Z,品位,type\n" + "-99,2,3,-7,矿\n1,2,3,0,非矿\n" * 200).replace(",", sep)
    data = text.encode(encoding)
    result = _stats(data)
    assert result["encoding"] == ("gb18030" if encoding == "cp936" else encoding)
    result = _stats(data, encoding=encoding, sentinel=-7)
    assert result["encoding"] == encoding and result["rows"] == 400
    assert result["statistics"]["x"]["min"] == -99
    assert result["statistics"]["品位"] == dict(count=200, missing=200, min=0., max=0., mean=0.)
    assert "type" not in result["statistics"]


def test_split_utf8_sequence_and_strict_binary_guard():
    # First byte of 矿 is the last byte of a 64 KiB decoding chunk.
    raw = b"X,Y,Z,type\n" + b"1,2,3," + b"A" * (65535 - 6) + "矿\n".encode()
    result = _stats(raw)
    assert result["encoding"] == "utf-8" and result["rows"] == 1
    for raw in (b"X,Y,\x00Z\n", b"X,Y,Z,type\n1,2,3,\0\n"):
        with pytest.raises(ValueError, match="binary"):
            _stats(raw)


def test_quoted_record_straddles_chunk_and_preserves_logical_line_number():
    # End the first chunk inside a multiline CSV field.
    header = "X,Y,Z,Grade,rock\n"
    row = "1,2,3,1,ore\n"
    n = (256 * 1024 - 5) // len(row)
    data = header + row * n + '1,2,3,"2.5","A, B long name\nmore"\n\n1,2,3,,ore\n'
    result = _stats(data)
    assert result["rows"] == n + 2 and result["statistics"]["grade"]["missing"] == 1
    assert result["statistics"]["grade"]["mean"] == (n + 2.5) / (n + 1)
    with pytest.raises(ValueError, match=f"missing coordinate at line {n + 5}$"):
        _stats(data + ",2,3,4,ore\n")


@pytest.mark.parametrize("bad,message", [
    ("1,2,3", "column mismatch"), ("1,2,3,4,5", "column mismatch"),
    ("1,,3,0", "missing coordinate"), ("1,2,3,inf", "nonfinite block text value"),
    ("1,nan,3,2", "nonfinite block text value"),
])
def test_streaming_fallback_reports_exact_line(bad, message):
    raw = "X,Y,Z,TFe\n" + "1,2,3,4\n" * 40000 + "\n" + bad + "\n"
    with pytest.raises(ValueError, match=f"{message} at line 40003$"):
        _stats(raw)
    with pytest.raises(ValueError, match="could not convert") as error:
        _stats("X,Y,Z,TFe\n1,2,3,1e-\n")
    assert error.value.__notes__ == ["block text value at line 2"]


def test_cache_eviction_and_tolerance_keys():
    with patch.object(mesh, "_AUDIT_CACHE", OrderedDict()), patch.object(mesh, "_CACHE_LIMIT", 2), \
            patch.object(mesh, "_compute_audit", wraps=mesh._compute_audit) as compute:
        mesh.audit_mesh(V, F)
        mesh.audit_mesh(V, F, tolerance=.5)
        mesh.audit_mesh(V.copy(), F.copy())
        assert compute.call_count == 2
        mesh.audit_mesh(V + 1, F)
        mesh.audit_mesh(V, F)
        assert compute.call_count == 3 and len(mesh._AUDIT_CACHE) == 2
        mesh.audit_mesh(V, F, tolerance=.5)
        assert compute.call_count == 4


def test_rotated_soups_and_cross_shell_contact():
    rng = np.random.default_rng(841)
    for _ in range(5):
        p = rng.normal(size=(57, 3))
        f = rng.permutation(len(p)).reshape(-1, 3)
        assert mesh.audit_mesh(p, f)["self_intersections"] == _scalar_contacts(p, f)
    a = (V * 10)[F]
    assert not mesh._shells_intersect(a, (V + .1)[F])
    assert mesh._shells_intersect(a, (V + [9.5, .1, .1])[F])
    assert mesh._shells_intersect(a, (V + [10, 0, 0])[F])


def test_large_quoted_gb18030_and_unquoted_utf8_match():
    row = "1,2,3,-99,矿\n4,5,6,0.125,非矿\n"
    text = "X,Y,Z,品位,domain\n" + row * 50000
    expected = _stats(text.encode("utf-8-sig"))
    assert expected["rows"] == 100000
    assert expected["statistics"]["品位"] == dict(count=50000, missing=50000,
                                                min=.125, max=.125, mean=.125)
    quoted = text.replace(",矿\n", ',"矿,氧化带"\n', 1)
    legacy = _stats(quoted.encode("gb18030"))
    assert legacy == expected | {"encoding": "gb18030"}


@pytest.mark.parametrize("sep", [",", "\t", ";"])
def test_short_decimal_kernel_validation_and_rounding(sep):
    rng = np.random.default_rng(441)
    rows = [f"{i},{-i},.12,{g:.{i % 10}f},-99" for i, g in enumerate(rng.normal(size=1200))]
    text = "\r\n".join(rows).replace(",", sep)
    actual = blk_parser._fixed_decimals(text, 5, sep)
    np.testing.assert_array_equal(actual, [[float(v) for v in row.split(",")] for row in rows])
    for bad in ("1,2,3,4.5.6,7", "1,2,3,4,5,6\n1,2,3,4", "1,2,3,4,-", "1,2,3,4,1e5"):
        assert blk_parser._fixed_decimals(bad.replace(",", sep), 5, sep) is None

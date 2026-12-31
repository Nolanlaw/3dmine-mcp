"""Analytic reserve and geometry oracles for the headless mining audits."""

import math

import numpy as np
import pytest

from dmine_agent.headless import modeling
from dmine_agent.headless.mesh_firewall import audit_mesh, normalize_contour, repair_winding
from dmine_agent.headless.topic_audit import (
    audit_alignment_intersections, audit_pit_excavation, audit_reserve_grid, audit_topic_geometry,
)
from dmine_agent.qa.metamorphic_suite import FACES, box


V = np.vstack((np.zeros(3), np.eye(3)))
F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def mesh(vertices, faces=F):
    return {"vertices": np.asarray(vertices).tolist(), "faces": np.asarray(faces).tolist()}


def cell(x=1, y=1, z=1, label="ore", density=2):
    return [x, y, z, 1, 1, 1, 10, density, label]


def grid(rows, shells, divisions=1, ore_label="ore", default_density=2.7, **kwargs):
    return audit_reserve_grid(rows, shells, divisions=divisions, ore_label=ore_label,
                              default_density=default_density, **kwargs)


@pytest.mark.parametrize("ore,other", [("矿", "非矿"), (" Ore ", "non-ore")])
def test_a21_exact_categories_and_mass_balance(ore, other):
    result = grid([cell(label=ore.strip().upper()), cell(2, label=other)], [mesh(10 * V)], ore_label=ore)
    assert result == {"volume_m3": 2, "ore_tonnes": 2, "other_tonnes": 2, "metal_tonnes": .2,
                      "grade_percent": 10, "sample_divisions": 1, "selected_cells": 2}
    mapped = grid([cell(label=" A "), cell(2)], [mesh(10 * V)], category_map={"a": True, "ore": False})
    assert mapped["ore_tonnes"] == mapped["other_tonnes"] == 2


@pytest.mark.parametrize("n", [0, 4, True, 1.5, 2.0])
def test_a_n_only_integer_subdivisions(n):
    with pytest.raises(ValueError):
        grid([cell()], [mesh(10 * V)], n)


@pytest.mark.parametrize("density", [-10, 0, True, None, math.inf, math.nan])
def test_a_den_invalid_nominal_density(density):
    with pytest.raises(ValueError):
        grid([cell(), cell(2, label="waste", density=0)], [mesh(10 * V)], default_density=density)
    with pytest.raises(ValueError):
        grid([cell()], [mesh(10 * V)], default_density=density)


@pytest.mark.parametrize("density", [-10, 0, math.nan, math.inf])
def test_a_den_invalid_block_density(density):
    with pytest.raises(ValueError):
        grid([cell(), cell(2, label="waste", density=density)], [mesh(10 * V)])


def test_a_den_explicit_nominal_density_for_missing_sentinel():
    assert grid([cell(density=-99)], [mesh(10 * V)], default_density=2.7)["ore_tonnes"] == 2.7


@pytest.mark.parametrize("side,tangent", [(2, (2, 0, 1)), (10, (0, 10, 1))])
def test_a_tangent_and_boundary_are_not_interior(side, tangent):
    points = [(.5, .5, .5), tangent, (0, 0, 0), (.5, 0, 0), (.5, .5, 0),
              (.5, .5, side - 1), (.5, .5, side)]
    result = grid([cell(*p) for p in points], [mesh(side * V)])
    assert result["selected_cells"] == result["volume_m3"] == 1
    assert result["ore_tonnes"] == 2


@pytest.mark.parametrize("n", [1, 2, 3])
def test_a23_unique_union_and_void(n):
    outer = mesh(10 * V)
    for shells in ([outer], [outer, outer], [outer, mesh(10 * V + .2)]):
        assert grid([cell()], shells, n)["volume_m3"] == 1
    assert grid([cell()], [outer, mesh(10 * V, F[:, ::-1])], n)["volume_m3"] == 0
    assert grid([cell()], [outer, outer], n, void_surfaces=[mesh(5 * V + .1)])["volume_m3"] == 0


def test_a23_independent_unoriented_ore_is_distinct_from_signed_cavity():
    mixed = F.copy()
    mixed[0] = mixed[0, ::-1]
    assert grid([cell()], [mesh(10 * V, mixed)])["volume_m3"] == 1
    cavity = grid([cell()], [mesh(10 * V), mesh(5 * V + .1, F[:, ::-1])])
    assert cavity["volume_m3"] == 0 and cavity["grade_percent"] is None


def test_a23_union_is_per_sample_and_explicit_void_overrides_overlapping_ore():
    left = mesh(box((0, 0, 0), (1, 2, 2)), FACES)
    both = mesh(box((0, 0, 0), (2, 2, 2)), FACES)
    assert grid([cell()], [left, left], 2)["volume_m3"] == .5
    assert grid([cell()], [left, both], 2, void_surfaces=[left])["volume_m3"] == .5
    assert grid([cell()], [left, both, mesh(10 * V)], 2, void_surfaces=[left])["volume_m3"] == .5


def test_a23_batched_samples_match_analytic_tetrahedron():
    centers = np.random.default_rng(77).uniform(.1, 9.9, (5600, 3))
    rows = [[*point, .1, .1, .1, 10, 2, "ore"] for point in centers]
    outer = mesh(10 * V)
    # All samples are in the positive octant. Only x+y+z < 10 remains.
    shifts = np.indices((3, 3, 3)).sum(axis=0).ravel() - 3
    hits = centers.sum(axis=1)[:, None] + shifts / 30 < 10
    result = grid(rows, [outer, outer], 3)
    assert result["volume_m3"] == pytest.approx(hits.sum() / 27000, abs=1e-14)
    assert result["selected_cells"] == np.count_nonzero(hits.any(axis=1))


def test_a24_nested_outer_void_island_and_permuted_duplicate():
    outer, cavity, island = 10 * V, 5 * V + .1, V + .5
    rows = [cell(6), cell(2), cell(.75, .75, .75)]
    perm = np.array([3, 0, 2, 1])
    duplicate = mesh(outer[perm], np.argsort(perm)[np.roll(F[::-1], 1, axis=1)])
    separate = [mesh(outer), mesh(cavity, F[:, ::-1]), mesh(island)]
    together = mesh(np.vstack((outer, cavity, island)), np.vstack((F, F[:, ::-1] + 4, F + 8)))
    for shells in (separate, [duplicate, *separate[::-1]], [together]):
        result = grid(rows, shells)
        assert result["volume_m3"] == result["selected_cells"] == 2
        assert result["ore_tonnes"] == 4
        assert grid([rows[1]], shells)["volume_m3"] == 0


def test_a24_ore_crossing_concave_void_wall_is_not_a_nested_island():
    # All four vertices of the small ore tetrahedron are inside this L-shaped
    # cavity, but the edge between the two arms crosses its reentrant corner.
    xy = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)]
    vertices = [[x, y, z] for z in (0, 4) for x, y in xy]
    lid = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 5], [3, 4, 5]])
    side = []
    for i in range(6):
        j = (i + 1) % 6
        side.extend([[i, j, j + 6], [i, j + 6, i + 6]])
    cavity = mesh(vertices, np.vstack([lid[:, ::-1], lid + 6, side])[:, ::-1])
    ore = mesh([[.25, .25, .5], [3, .5, 1], [.5, 3, 1], [.25, .25, 3]])
    outer = mesh(box((-1, -1, -1), (5, 5, 5)), FACES)
    solids = [outer, cavity, ore]
    assert grid([cell(.5, .5, 1)], solids)["volume_m3"] == 0
    assert grid([cell(1.4, 1.4, 1.3)], solids)["volume_m3"] == 1


@pytest.mark.parametrize("bad", [mesh(V, F[:-1]), mesh(V * [1, 1, 0]), mesh(V, [[0, 0, 1]])])
def test_reserve_validates_even_distant_shells(bad):
    with pytest.raises(ValueError):
        grid([cell(4)], [mesh(10 * V), bad])


def test_b01_b02_b03_mass_properties_and_translation():
    for vertices, faces, volume, center in [(V, F, 1 / 6, [.25] * 3), (box(), FACES, 24, [1, 1.5, 2])]:
        for offset in (np.zeros(3), np.array([40500000, 4000000, 350])):
            report = audit_mesh(np.vstack((vertices + offset, [0, 0, 0])), faces)
            assert report["ok"] and report["valid_solid"] and report["topologically_closed"]
            assert report["embedded_manifold"] and report["signed_volume"] == volume
            np.testing.assert_allclose(report["centroid"], center + offset, rtol=0, atol=1e-9)
            assert report["euler_characteristic"] == 2 and report["genus"] == 0
            assert report["component_euler_characteristics"] == [2] and report["component_genera"] == [0]
    assert audit_mesh(box(), FACES)["surface_area"] == 52
    opened = audit_mesh(V, F[:-1])
    assert not opened["topologically_closed"] and opened["centroid"] is None and opened["genus"] is None


def test_b04_b05_winding_and_signed_cavity_moment():
    reversed_report = audit_mesh(V, F[:, ::-1])
    assert reversed_report["embedded_manifold"] and not reversed_report["valid_solid"]
    assert audit_mesh(V, repair_winding(V, F[:, ::-1]))["ok"]
    vertices = np.vstack((10 * V, 5 * V + .1, V + .5))
    faces = np.vstack((F, F + 4, F + 8))
    report = audit_mesh(vertices, repair_winding(vertices, faces))
    assert report["component_signed_volumes"] == pytest.approx(np.array([1000, -125, 1]) / 6)
    assert report["signed_volume"] == pytest.approx(146)
    assert report["centroid"] == pytest.approx([(1000 * 2.5 - 125 * 1.35 + .75) / 876] * 3)
    assert report["component_genera"] == [0, 0, 0] and report["genus"] == 0
    assert report["euler_characteristic"] == 6


def test_b06_b07_b08_b09_topology_defects():
    extra = audit_mesh(np.vstack((V, [0, -1, 0])), np.vstack((F, [0, 1, 4])))
    assert not extra["ok"] and extra["nonmanifold_edges"] == [(0, 1)]
    touching = audit_mesh(np.vstack((V, -V[1:])), np.vstack((F, np.where(F, F + 3, 0))))
    assert not touching["ok"] and touching["nonmanifold_vertices"] == [0]
    assert audit_mesh(V, [[0, 0, 1]])["zero_area_faces"] == [0]
    duplicate = audit_mesh(V, [F[0], F[0, ::-1]])
    assert not duplicate["ok"] and duplicate["self_intersections"] == [(0, 1)]
    assert duplicate["centroid"] is None


@pytest.mark.parametrize("thickness", [1e-3, 1e-4])
def test_b10_b13_slivers_face_order_and_cyclic_permutations(thickness):
    p = np.array([[0, 0, 0], [10000, thickness, 0], [8000, -thickness, 0], [3000, 0, thickness]])
    vertices = np.vstack((p, p * [-1, 1, 1] + [10500, 0, thickness / 10]))
    faces = np.vstack((F[:, ::-1], F + 4))
    report = audit_mesh(vertices, faces)
    assert report["watertight"] and not report["ok"] and report["self_intersections"]
    assert not report["embedded_manifold"] and not report["valid_solid"]
    rng = np.random.default_rng(228)
    for _ in range(8):
        order = rng.permutation(len(faces))
        mixed = [np.roll(faces[i], rng.integers(3)) for i in order]
        result = audit_mesh(vertices, mixed)
        assert not result["ok"]
        assert sorted(tuple(sorted((order[a], order[b]))) for a, b in result["self_intersections"]) == (
            report["self_intersections"])


def test_b11_parallel_separated_slivers_even_within_readback_tolerance():
    p = np.array([[0, 0, 0], [10000, .0001, 0], [8000, -.0001, 0]])
    for gap in (1e-8, 1e-12):
        vertices = np.vstack((p, p + [0, 0, gap]))
        report = audit_mesh(vertices, [[0, 1, 2], [3, 4, 5]], tolerance=2e-5)
        assert not report["zero_area_faces"] and not report["self_intersections"]


@pytest.mark.parametrize("sign", [-1, 1])
def test_cancellation_at_oblique_edge_2d_and_plane_3d(sign):
    # n*y - (n-1)*x = +/-1, while subtracting the rounded products gives zero.
    n = 10**9
    x, y = n + sign, n - 1 + sign
    assert n * y - (n - 1) * x == sign
    assert float(n) * y - float(n - 1) * x == 0
    for base, z in (([[2 * n, 2 * n - 2, 0], [0, 0, 0], [2 * n, 0, 0]], 0),
                    ([[0, 0, 0], [4 * n, 4 * n - 4, 0], [0, 0, 4 * n]], n)):
        vertices = base + [[x, y, z], [n + 1, 2 * n, z], [0, n, z]]
        report = audit_mesh(vertices, [[0, 1, 2], [3, 4, 5]])
        assert not report["zero_area_faces"]
        assert report["self_intersections"] == ([(0, 1)] if sign < 0 else [])


def test_firewall_shared_vertex_opposite_edge_and_coplanar_contacts():
    base = [[0, 0, 0], [3, 0, 0], [0, 3, 0]]
    for extra in ([[1, 1, -1], [1, 1, 1]], [[1, 0, 0], [0, 1, 0]]):
        assert audit_mesh(base + extra, [[0, 1, 2], [0, 3, 4]])["self_intersections"] == [(0, 1)]
    assert audit_mesh(base + [[1, 1, 0]], [[0, 1, 2], [0, 1, 3]])["self_intersections"] == [(0, 1)]
    assert not audit_mesh(base + [[1, -1, 0]], [[0, 1, 2], [0, 1, 3]])["self_intersections"]
    small = [[.1, .1, 0], [.2, .1, 0], [.1, .2, 0]]
    assert audit_mesh(base + small, [[0, 1, 2], [3, 4, 5]])["self_intersections"] == [(0, 1)]


def test_b12_b13_torus_genus_and_permutation():
    m, n = 12, 8
    vertices, faces = [], []
    for i, j in np.ndindex(m, n):
        u, v = 2 * math.pi * i / m, 2 * math.pi * j / n
        r = 3 + math.cos(v)
        vertices.append([r * math.cos(u), r * math.sin(u), math.sin(v)])
        a, b = i * n, ((i + 1) % m) * n
        k = (j + 1) % n
        faces.extend([[a + j, b + j, b + k], [a + j, b + k, a + k]])
    for indices in (faces, np.roll(np.random.default_rng(12).permutation(faces), 1, axis=1)):
        report = audit_mesh(vertices, indices)
        assert report["ok"] and report["euler_characteristic"] == 0 and report["genus"] == 1
        assert report["component_genera"] == [1] and report["component_euler_characteristics"] == [0]


def test_b_ring_and_bowtie():
    assert len(normalize_contour([[0, 0], [1, 0], [0, 1], [0, 0]])) == 3
    with pytest.raises(ValueError):
        normalize_contour([[0, 0], [1, 1], [0, 1], [1, 0]])


def test_b14_closed_section_missing_diagonal_and_wrong_plane():
    ring = np.array([[.8, .2, 0], [0, .2, 0], [0, .2, .8], [.8, .2, 0]])
    assert modeling.section(mesh(V), [ring])["hausdorff_m"] == 0
    split = modeling.section(mesh(V), [ring[:3], ring[2:]], northing=.2)
    assert split["length_m"] == pytest.approx(.8 * (2 + math.sqrt(2)))
    with pytest.raises(ValueError):
        modeling.section(mesh(V), [ring[:-1]])
    with pytest.raises(ValueError):
        modeling.section(mesh(V), [ring], northing=.3)
    almost = ring.copy()
    almost[-1, 0] -= .0001
    with pytest.raises(ValueError):
        modeling.section(mesh(V), [almost])


def test_b15_contours_require_dtm_coverage_and_interpolated_elevations():
    dtm = mesh([[0, 0, 0], [4, 0, 4], [0, 4, 0]], [[0, 1, 2]])
    line = np.array([[2, 0, 2], [2, 2, 2]])
    legacy = modeling.contours([line], [0, 4], 2)
    assert legacy == modeling.contours([line], [0, 4], 2, terrain_surface=dtm)
    for shift in ([100, 100, 0], [-1, 0, 0]):
        with pytest.raises(ValueError):
            modeling.contours([line + shift], [0, 4], 2, terrain_surface=dtm)
    # Both endpoints lie on level 2. The segment midpoint is 1 m below the ridge.
    ridge = mesh([[0, 0, 2], [2, 0, 3], [2, 2, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]])
    with pytest.raises(ValueError):
        modeling.contours([np.array([[0, 0, 2], [2, 2, 2]])], [0, 4], 2, ridge)


def test_b_dtm_duplicate_or_reversed_faces():
    points = [[0, 0, 0], [2, 0, 1], [0, 2, 0]]
    assert modeling.terrain(points, mesh(points, [[0, 1, 2]]))["triangles"] == 1
    for extra in ([0, 1, 2], [2, 1, 0]):
        with pytest.raises(ValueError, match="duplicate or reversed"):
            modeling.terrain(points, mesh(points, [[0, 1, 2], extra]))


def test_b16_pit_valid_partition_missing_area_and_double_coverage():
    pit = mesh(2 * V[:3], [[0, 1, 2]])
    ground = mesh(2 * V[:3] + [0, 0, 5], [[0, 1, 2]])
    half = [[0, 0, 5], [1, 0, 5], [0, 2, 5]]
    split = mesh(half + [[2, 0, 5]], [[0, 1, 2], [1, 3, 2]])
    for terrain in (ground, split):
        result = audit_pit_excavation(pit, terrain)
        assert result == {"footprint_m2": 2, "terrain_referenced_net_cut_m3": 10}
    for bad in (mesh(half, [[0, 1, 2]] * 2), mesh(half, [[0, 1, 2]]),
                mesh(half + [[2, 0, 5]], [[0, 1, 2], [0, 3, 2]])):
        with pytest.raises(ValueError):
            audit_pit_excavation(pit, bad)
    with pytest.raises(ValueError):
        audit_pit_excavation(pit | {"faces": pit["faces"] * 2}, ground)


@pytest.mark.parametrize("expand,expected", [(1, 24), (2, 56)])
def test_b17_bench_rejects_unrelated_closed_components(expand, expected):
    vertices = box()
    vertices[4:, :2] *= expand
    rings = [vertices[[0, 1, 2, 3, 0]], vertices[[4, 5, 6, 7, 4]]]
    assert modeling.bench(mesh(vertices, FACES[4:]), rings)["earthwork_envelope_m3"] == expected
    polluted = mesh(np.vstack((vertices, V + 9)), np.vstack((FACES[4:], F + 8)))
    with pytest.raises(ValueError, match="disconnected extraneous component"):
        modeling.bench(polluted, rings)


@pytest.mark.parametrize("scale", [1, 1e-6])
@pytest.mark.parametrize("heights,expected", [
    ([-1, 1], 1), ([-1, 0, 1], 1), ([-1, 0, -1], 0), ([-1, 0], 0),
    ([-1, 1, -1], 2), ([-1, 0, 0, 1], 1),
])
def test_b18_alignment_crossings_are_invariant_to_vertex_insertion(scale, heights, expected):
    line = {"vertices": np.array([[.25, .25, z] for z in heights]) * scale, "closed": False}
    for surface in (mesh(V[:3] * scale, [[0, 1, 2]]), mesh(box(high=(1, 1, 1))[:4] * scale, FACES[:2])):
        result = audit_alignment_intersections([line], [surface])
        assert result["transverse_boundary_intersections"] == expected
        assert result["alignment_length_m"] == pytest.approx(scale * sum(abs(np.diff(heights))))


@pytest.mark.parametrize("split", [True, False])
def test_b18_grazing_closed_edge_is_not_a_crossing(split):
    for start, end, expected in (([-1, 1, .3], [1, -1, .3], 0), ([-1, -1, .3], [.1, .1, .3], 1)):
        vertices = [start, [0, 0, .3], end] if split else [start, end]
        result = audit_alignment_intersections([{"vertices": vertices, "closed": False}], [mesh(V)])
        assert result["transverse_boundary_intersections"] == expected


def test_b_solid_native_closed_claim_requires_manifold():
    def summary(faces, closed):
        surface = mesh(V, faces) | {"closed": closed, "volume_m3": 1 / 6}
        return audit_topic_geometry({"schema": "dmine-topic-geometry/v1", "surfaces": [surface]})[0]

    assert summary(F, True)["volume_relative_residual"] == 0
    assert summary(F[-1:], False)["boundary_edges"] == 3
    for invalid in (F[-1:], np.vstack((F, F[0]))):
        with pytest.raises(ValueError):
            summary(invalid, True)


@pytest.mark.parametrize("volume", [-1, 0, math.nan, math.inf, None, True])
def test_b_tunnel_invalid_native_volume(volume):
    with pytest.raises(ValueError):
        modeling.tunnel(mesh(V) | {"closed": True}, {"native_volume_m3": volume})


def test_b_tunnel_normalizes_winding_and_matches_native_volume():
    for indices in (F, F[:, ::-1]):
        result = modeling.tunnel(mesh(V, indices) | {"closed": True}, {"native_volume_m3": 1 / 6})
        assert result["independent_volume_m3"] == 1 / 6 and result["volume_relative_residual"] == 0

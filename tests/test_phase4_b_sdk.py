"""Phase 4 B. Dependency direction, plan admission and cache atomicity."""

import ast
from graphlib import TopologicalSorter
from importlib.util import resolve_name
import json
from pathlib import Path
from threading import Barrier
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from dmine_agent import sdk
from dmine_agent.executors.ports import Dispatch, Route


ROOT = Path(sdk.__file__).parent
SOLID = "solid.firewall_check@1"
MDB = "drillhole.mdb_audit@1"
VERTICES = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
FACES = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
INVALID = "non-finite numeric value is not permitted"


def _modules():
    files = [ROOT / name for name in ("sdk.py", "camel_ir.py", "executors/native_workspace.py",
                                      "executors/modeling.py", "executors/blasting_cad.py",
                                      "executors/workflow_runtime.py")]
    for subdir in ("_camel", "_sdk", "executors/_native", "executors/_workflows"):
        files.extend((ROOT / subdir).rglob("*.py"))
    return {".".join(path.relative_to(ROOT.parent).with_suffix("").parts).removesuffix(".__init__"): path
            for path in files}


def _dependencies(module, path, delayed):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    package = module if path.stem == "__init__" else module.rpartition(".")[0]
    for node in ast.walk(tree) if delayed else tree.body:
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            yield base
            for alias in node.names:
                yield base + "." + alias.name


@pytest.mark.parametrize("delayed", [False, True], ids=["top", "all"])
def test_scc2_import_graph(delayed):
    modules = _modules()
    edges = {name: set(_dependencies(name, path, delayed)) & modules.keys() for name, path in modules.items()}
    assert "dmine_agent._sdk.client" in edges["dmine_agent.sdk"]
    assert "dmine_agent.sdk" not in set().union(*edges.values())
    assert set(TopologicalSorter(edges).static_order()) == modules.keys()


def _plan(workspace, names="ab"):
    refs = {}
    for name in names:
        path = workspace.root / (name + ".json")
        if not path.exists():
            path.write_text(json.dumps({"name": name}), encoding="utf-8")
        refs[name] = workspace.register(path.name, "mesh")
    plan = sdk.MineClient(workspace).plan("Cache")
    for name, ref in refs.items():
        plan.add(name, SOLID, inputs={"solid_ref": ref})
    return plan.as_dict()


def _ok(request):
    return {"audit": {"ok": True}, "clean_solid": request.inputs["solid_ref"]}


def test_real_mesh_extra_field_cannot_poison_plan_cache(tmp_path):
    from dmine_agent.surfaces import ToolService

    mesh = json.dumps({"vertices": VERTICES, "faces": FACES})
    with sdk.Workspace(tmp_path) as workspace:
        for node in "abcd":
            (tmp_path / f"{node}.json").write_text(mesh, encoding="utf-8")
        bad = tmp_path / "b.json"
        bad.write_text(mesh[:-1] + ',"sample":1e999}', encoding="utf-8")
        result = ToolService(workspace).call("dmine_plan_run", {"plan": _plan(workspace, "abcd")})
        assert result["status"] == "error"
        assert workspace.cache_stats()["entries"] == workspace.cache_stats()["bytes"] == 0
        bad.write_text(mesh, encoding="utf-8")
        retry = workspace.run(_plan(workspace, "abcd"))
        assert retry["status"] == "completed" and retry["cache_hits"] == []


@pytest.mark.parametrize("literal", ["NaN", "1e999", "-Infinity"])
def test_nonfinite_registered_mesh_blocks_even_if_executor_ignores_asset(tmp_path, literal):
    with sdk.Workspace(tmp_path) as workspace:
        workspace._executors[Route.L0] = SimpleNamespace(execute=lambda q: {"audit": {}, "clean_solid": {}})
        path = tmp_path / "b.json"
        path.write_text('{"sample":' + literal + '}', encoding="utf-8")
        with pytest.raises(ValueError, match=INVALID):
            workspace.run(_plan(workspace))
        assert workspace.cache_stats()["entries"] == workspace.cache_stats()["bytes"] == 0
        path.write_text('{"sample":0}', encoding="utf-8")
        plan = _plan(workspace)
        assert workspace.run(plan)["cache_hits"] == []
        assert workspace.run(plan)["cache_hits"] == ["a", "b"]


@pytest.mark.parametrize("value", [float("nan"), float("1e999"), -float("inf"), np.float32("nan"),
                                    np.array([np.inf]), np.array([np.float32("-inf")], dtype=object)])
def test_nonfinite_result_never_staged_or_committed(tmp_path, value):
    with pytest.raises(ValueError, match=INVALID):
        sdk._cache_snapshot({"audit": {"sample": value}})
    with sdk.Workspace(tmp_path) as workspace:
        def execute(request):
            result = _ok(request)
            if request.node_id == "b":
                result["audit"] = {"extra": ({"sample": value},)}
            return result

        executor = SimpleNamespace(execute=execute)
        workspace._executors[Route.L0] = executor
        plan = _plan(workspace)
        with pytest.raises(ValueError, match=INVALID):
            workspace.run(plan)
        assert workspace.cache_stats()["entries"] == workspace.cache_stats()["bytes"] == 0
        executor.execute = _ok
        assert workspace.run(plan)["cache_hits"] == []


def test_nonfinite_deep_and_cyclic_values_are_checked_iteratively():
    value = float("nan")
    for _ in range(2500):
        value = [value]
    cycle = [value]
    cycle.append(cycle)
    with pytest.raises(ValueError, match=INVALID):
        sdk._cache_snapshot(cycle)


def test_consumer_mutation_is_rechecked_before_commit(tmp_path):
    def execute(request):
        if request.node_id == "b":
            request.inputs["solid_ref"]["nested"][0] = np.float64("nan")
            return {"audit": {}, "clean_solid": {}}
        return {"audit": {}, "clean_solid": {"nested": [1.0]}}

    with sdk.Workspace(tmp_path) as workspace:
        workspace._executors[Route.L0] = SimpleNamespace(execute=execute)
        plan = _plan(workspace)
        plan["nodes"][1].update(depends_on=["a"], inputs={"solid_ref": "@a.clean_solid"})
        with pytest.raises(ValueError, match=INVALID):
            workspace.run(plan)
        assert workspace.cache_stats()["entries"] == 0


@pytest.mark.parametrize("fault", ["raise", "blocked", "omitted", "scalar"])
def test_failed_wave_drains_traces_in_order_without_partial_commit(tmp_path, fault):
    gate = Barrier(4, timeout=10)
    finished = []

    def execute(request):
        gate.wait()
        finished.append(request.node_id)
        if request.node_id == "d":
            raise RuntimeError("later failure")
        if request.node_id != "b":
            return MappingProxyType(_ok(request))
        if fault == "raise":
            raise ValueError("first failure")
        if fault == "blocked":
            return _ok(request) | {"status": "blocked"}
        if fault == "omitted":
            return {"audit": {}}
        return 123

    with sdk.Workspace(tmp_path) as workspace:
        executor = SimpleNamespace(execute=execute)
        workspace._executors[Route.L0] = executor
        plan = _plan(workspace, "abcd")
        if fault == "blocked":
            result = workspace.run(plan)
            assert result["status"] == "blocked" and result["blocked_node"] == "b"
            assert result["outputs"]["b"]["blocked"] is True
            saga = result["saga"]
        else:
            expected = {"raise": "first failure", "omitted": "omitted", "scalar": "Mapping"}
            with pytest.raises(TypeError if fault == "scalar" else ValueError, match=expected[fault]) as exc:
                workspace.run(plan)
            saga = exc.value.saga
        assert saga["cache_entries_discarded"] == 1
        spans = workspace.traces.export()["resourceSpans"][0]["scopeSpans"][0]["spans"]
        dispatches = [s for s in spans if s["name"] == "tier.dispatch"]
        nodes = [s["attributes"][0]["value"]["stringValue"] for s in dispatches]
        assert nodes == sorted(finished) == list("abcd")
        assert all(s["parentSpanId"] == spans[0]["spanId"] and s["traceId"] == spans[0]["traceId"]
                   and int(s["endTimeUnixNano"]) >= int(s["startTimeUnixNano"]) for s in dispatches)
        assert spans[-1]["name"] == "twin.commit"
        assert workspace.cache_stats()["entries"] == 0 and workspace.cache_stats()["misses"] == 2
        executor.execute = _ok
        assert workspace.run(plan)["cache_hits"] == []


def test_object_array_cost_counts_referents_but_keeps_hot_entry(tmp_path):
    array = np.array(["x" * (1 << 20)], dtype=object)
    assert sdk._object_size(array, set()) >= 1 << 20
    cycle = np.empty(1, dtype=object)
    cycle[0] = cycle
    assert sdk._object_size(cycle, set()) == cycle.__sizeof__()
    with sdk.Workspace(tmp_path, cache_max_bytes=4096) as workspace:
        def execute(request):
            return _ok(request) if request.node_id == "a" else _ok(request) | {"audit": {"array": array}}

        workspace._executors[Route.L0] = SimpleNamespace(execute=execute)
        plan = _plan(workspace)
        assert not workspace.run(plan)["cache_hits"]
        assert workspace.run(plan)["cache_hits"] == ["a"]
        stats = workspace.cache_stats()
        assert stats["entries"] == 1 and stats["evictions"] == 0 and stats["bytes"] < 4096


def test_file_cannot_be_an_asset_directory(tmp_path):
    path = tmp_path / "file"
    path.touch()
    with pytest.raises(NotADirectoryError):
        sdk.Workspace.demo(path)
    with pytest.raises(NotADirectoryError):
        sdk.Workspace.native(path, shadow=tmp_path / "unused")
    with sdk.Workspace.demo(tmp_path / "future") as workspace:
        assert not workspace.assets()
        workspace.root = path
        with pytest.raises(NotADirectoryError):
            workspace._register_directory()


def _audit(op, inputs, checks):
    return sdk._HeadlessExecutor().execute(Dispatch("Audit", 0, "step", Route.L0, op, inputs, checks))


def test_forbid_overlap_is_narrow_and_preserves_raw_evidence(monkeypatch):
    issues = {"overlaps": [(2, 3)], "gaps": [(0, 1)]}
    report = {"row_counts": {"定位表": 1}, "blocked": True, "interval_findings": {"化验表": {"A": issues}}}
    monkeypatch.setattr(sdk, "audit_mdb", lambda *a, **kw: report)
    args = {"mdb_ref": "survey.mdb"}
    off = {"forbid_overlap": False}
    assert _audit(MDB, args, {})["blocked"] is True
    assert _audit(MDB, args, {"forbid_overlap": True})["blocked"] is True
    assert _audit(MDB, args, off) == {"audit": report, "blocked": False}
    assert report["blocked"] is True
    for key in ("invalid_intervals", "missing_grade_field", "out_of_bounds", "missing_collar"):
        issues[key] = True
        assert _audit(MDB, args, off)["blocked"] is True
        del issues[key]
    for key in ("survey_issues", "orphan_surveys", "missing_collar", "orphan_intervals"):
        report[key] = ["X"]
        assert _audit(MDB, args, off)["blocked"] is True
        del report[key]
    report["row_counts"] = {}
    assert _audit(MDB, args, off)["blocked"] is True
    report["row_counts"] = {"定位表": 1}
    del report["interval_findings"]
    assert _audit(MDB, args, off)["blocked"] is True


def _check(vertices, faces, **checks):
    return _audit(SOLID, {"solid_ref": {"vertices": vertices, "faces": faces}}, checks)


def test_open_mesh_switch_does_not_excuse_degenerate_faces():
    opened = FACES[:1]
    assert _check(VERTICES, opened)["blocked"]
    assert _check(VERTICES, opened, forbid_self_intersection=False)["blocked"]
    assert "clean_solid" in _check(VERTICES, opened, require_2_manifold=False)
    assert _check(VERTICES, [[0, 1, 1]], require_2_manifold=False, forbid_self_intersection=False)["blocked"]
    bad = [[np.inf, 0, 0], *VERTICES[1:]]
    with pytest.raises(ValueError):
        _check(bad, opened, require_2_manifold=False, forbid_self_intersection=False)
    inverted = [face[::-1] for face in FACES]
    assert _check(VERTICES, inverted)["blocked"]
    assert _check(VERTICES, inverted, auto_fix_winding=True)["audit"]["ok"]


def test_self_intersection_switch_independent_of_manifold():
    vertices = VERTICES + (np.asarray(VERTICES) + .2).tolist()
    faces = FACES + (np.asarray(FACES) + 4).tolist()
    strict = _check(vertices, faces)
    assert strict["blocked"] and strict["audit"]["self_intersections"] and strict["audit"]["watertight"]
    assert _check(vertices, faces, require_2_manifold=False)["blocked"]
    assert "clean_solid" in _check(vertices, faces, forbid_self_intersection=False)
    assert _check(vertices, faces[:-1], forbid_self_intersection=False)["blocked"]
    assert "clean_solid" in _check(vertices, faces[:-1], require_2_manifold=False, forbid_self_intersection=False)

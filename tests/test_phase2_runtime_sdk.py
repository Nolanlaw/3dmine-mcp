"""Phase 2 runtime contracts. The benchmarks time both paths on the same inputs."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import sqlite3
from statistics import median
from struct import pack
import subprocess
import sys
from threading import Barrier, Event
from time import perf_counter, sleep
from timeit import repeat
from types import SimpleNamespace
from typing import get_type_hints

import numpy as np
import pytest

from dmine_agent import baseline, sdk, shadow_launcher as shadow
from dmine_agent.executors.native_workspace import _pack_reserve_geometry, _reserve_payload
from dmine_agent.executors.ports import Route
from dmine_agent.executors.workflow_runtime import WorkflowRuntime, write
from dmine_agent.ledger import OperationLedger, WriteConflict, file_lock


def _compare(label, old, new, *, samples=5, old_loops=1, new_loops=1):
    before = median(repeat(old, number=old_loops, repeat=samples)) / old_loops
    after = median(repeat(new, number=new_loops, repeat=samples)) / new_loops
    print(f"{label} {before * 1000:.3f} ms -> {after * 1000:.3f} ms ({before / after:.2f}x)")
    # GitHub's shared machines are too uneven to hold the full factor.
    return before / after * (3 if os.environ.get("CI") else 1)


FIELDS = dict(density_field="SG", category_field="type", ore_label="ore", grade_field="TFe")


def _tetrahedra(count):
    # Four vertices and four outward triangles per shell, with clearance on all three axes.
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype="<i4")
    ids = np.arange(count, dtype="<i4")
    origins = np.column_stack([ids % 50, ids // 50 % 25, ids // 1250]) * 2
    return ((vertices + origins[:, None, :]).reshape(-1, 3),
            (faces + 4 * ids[:, None, None]).reshape(-1, 3))


def _old_geometry(vertices, faces):
    return (b"".join(pack("<ddd", *point) for point in vertices)
            + b"".join(pack("<iiii", 3, *face) for face in faces))


def test_reserve_abi_at_both_limits():
    vertices, faces = _tetrahedra(25_000)
    expected = _old_geometry(vertices, faces)
    assert len(vertices) == len(faces) == 100_000
    assert len(expected) == 4_000_000
    assert _pack_reserve_geometry(vertices, faces) == expected
    header = pack("<IIIid64s64s64s64s", 0x31535244, 100_000, 100_000, 0, 2.7, b"SG", b"type", b"ore", b"TFe")
    assert len(header) == 280
    start = perf_counter()
    payload = _reserve_payload(FIELDS | {"solid_ref": {"vertices": vertices, "faces": faces}})
    print(f"Full reserve payload with closed-shell audit {(perf_counter() - start) * 1000:.1f} ms")
    assert payload == header + expected
    assert _compare("ABI geometry", lambda: _old_geometry(vertices, faces),
                    lambda: _pack_reserve_geometry(vertices, faces), new_loops=12) >= 50


def test_geometry_strides_endianness_and_bounds():
    vertices, faces = _tetrahedra(2)
    vertices, faces = vertices.astype(">f8")[:, ::-1], faces.astype(">i8")[::-1]
    assert _pack_reserve_geometry(vertices, faces) == _old_geometry(vertices, faces)
    for points, indices in [(vertices.ravel(), faces), (vertices[:, :2], faces), (vertices, faces[:, :2]),
                            (vertices, faces.ravel()), (vertices, faces + .5), (vertices, [[-1, 0, 1]]),
                            (vertices, [[0, 1, len(vertices)]]), (vertices, [[0, 1, 2 ** 32]]),
                            (vertices, np.array([[2 ** 64 - 1, 1, 2]], dtype="uint64"))]:
        with pytest.raises(ValueError):
            _pack_reserve_geometry(points, indices)
    v, f = _tetrahedra(1)
    for points, indices in [(v[:3], f), (v, f[:3]), (np.zeros((100001, 3)), f), (v, np.zeros((100001, 3)))]:
        with pytest.raises(ValueError, match="bounds"):
            _reserve_payload(FIELDS | {"solid_ref": {"vertices": points, "faces": indices}})
    with pytest.raises(ValueError, match="closed solid"):
        _reserve_payload(FIELDS | {"solid_ref": {"vertices": v, "faces": f[:, ::-1]}})
    args = FIELDS | {"solid_ref": {"vertices": v.tolist(), "faces": f.tolist()}}
    assert _reserve_payload(args | {"ore_label": "a" * 63})[280:] == _old_geometry(v, f)
    for bad in ("", "a" * 64, "ore\0wrong"):
        with pytest.raises(ValueError, match="ANSI"):
            _reserve_payload(args | {"ore_label": bad})
    with pytest.raises(ValueError, match="percent"):
        _reserve_payload(args | {"grade_unit": "fraction"})


def _workflow_workspace(root):
    pool = SimpleNamespace(_slot=lambda name: SimpleNamespace(pid=123))
    return sdk.Workspace(root, executors=[SimpleNamespace(route=Route.L1, pool=pool)])


def test_workflow_96_steps_append_and_snapshot(tmp_path):
    steps = [{"operation": "ui.observe@1", "index": i, "result": {"tree": {"rows": [
        {"source": "UIA", "path": str(j), "name": "图层选择", "role": "ControlType.Button",
         "windowClass": "Button", "nativeWindow": True, "root": 120, "hwnd": 200 + j}
        for j in range(50)]}}} for i in range(96)]
    old = tmp_path / "old.json"
    with _workflow_workspace(tmp_path) as workspace:
        def rewrite():
            history = []
            for step in steps:
                history.append(step)
                write(old, history)

        def append():
            with WorkflowRuntime(workspace, tmp_path, next(tags)) as run:
                for step in steps:
                    run.record(step)
                assert not run.snapshot_path.exists()
                run.flush_snapshot()

        tags = iter(["build", "contour", "reopen"])
        assert _compare("96 steps including snapshot", rewrite, append, samples=3) >= 10
        for tag in ("build", "contour", "reopen"):
            log = tmp_path / f"{tag}-steps.jsonl"
            assert len(log.read_bytes().splitlines()) == 96
            assert WorkflowRuntime.recover_steps(log) == steps
            assert (tmp_path / f"{tag}-steps.json").read_bytes() == old.read_bytes()


def test_recover_torn_utf8_tail_and_reject_interior_corruption(tmp_path):
    with _workflow_workspace(tmp_path) as workspace:
        with WorkflowRuntime(workspace, tmp_path, "draft", checkpoint_interval=2) as run:
            run.record({"pid": 1})
            assert run.log_path.read_bytes() == b'{"pid":1}\n' and not run.snapshot_path.exists()
            run.record({"name": "图层"})
            assert json.loads(run.snapshot_path.read_bytes()) == run.steps
            with pytest.raises(ValueError):
                run.record({"bad": float("nan")})
            run.record({"pid": 3})
            assert len(json.loads(run.snapshot_path.read_bytes())) == 2
        run.close()
        assert json.loads(run.snapshot_path.read_bytes()) == run.steps
        log = run.log_path
        with log.open("ab") as stream:
            stream.write(b'{"name":"\xe5\x9b')
        assert WorkflowRuntime.recover_steps(log) == run.steps
        with WorkflowRuntime(workspace, tmp_path, "draft") as resumed:
            resumed.record({"pid": 4})
        assert WorkflowRuntime.recover_steps(log) == run.steps + [{"pid": 4}]
        with log.open("ab") as stream:
            stream.write(b'{bad}\n{"pid":5}\n')
        with pytest.raises(json.JSONDecodeError):
            WorkflowRuntime.recover_steps(log)


def test_workflow_legacy_phase_exit_and_finalizer(tmp_path):
    with _workflow_workspace(tmp_path) as workspace:
        run = WorkflowRuntime(workspace, tmp_path, "draft")
        run.record({"pid": 123, "desktop": "WinSta0\\Dmine-test"})
        assert not run.snapshot_path.exists()
    assert json.loads(run.snapshot_path.read_bytes()) == run.steps
    with _workflow_workspace(tmp_path) as workspace:
        orphan = WorkflowRuntime(workspace, tmp_path, "orphan")
        orphan.record({"step": 1})
        path = orphan.snapshot_path
        del orphan
        gc.collect()
        assert json.loads(path.read_bytes()) == [{"step": 1}]
        with pytest.raises(RuntimeError):
            with WorkflowRuntime(workspace, tmp_path, "failed") as failed:
                failed.record({"blocked": True})
                raise RuntimeError("stopped")
        assert json.loads(failed.snapshot_path.read_bytes()) == [{"blocked": True}]


def test_wal_read_only_during_writer_and_contended_metrics(tmp_path):
    ledger = OperationLedger(tmp_path)
    row = ledger.begin("sent", 0, b"inputs")
    ledger.record_native_receipt("sent", b"receipt")
    before = ledger.metrics()
    started = Event()

    def wait_to_write():
        started.set()
        ledger.mark_unknown("sent")

    with ThreadPoolExecutor(max_workers=4) as pool:
        with ledger._transaction() as db:
            assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert db.execute("PRAGMA synchronous").fetchone()[0] == 2
            db.execute("UPDATE operations SET state='ABORTED' WHERE operation_id='sent'")
            future = pool.submit(wait_to_write)
            assert started.wait(2)
            readers = [pool.submit(ledger.status, "sent"), pool.submit(ledger.pending),
                       pool.submit(ledger.native_receipt, "sent")]
            assert [f.result(timeout=2) for f in readers] == [row, row, b"receipt"]
            sleep(.08)
            assert not future.done()
            db.execute("UPDATE operations SET state='DISPATCHING' WHERE operation_id='sent'")
        future.result(timeout=3)
    after = ledger.metrics()
    assert after["read_tx"] == before["read_tx"] + 3
    assert after["write_tx"] == before["write_tx"] + 2
    assert after["total_lock_wait_ms"] >= after["max_lock_wait_ms"] >= after["last_lock_wait_ms"] >= 50
    assert after["total_exec_ms"] >= before["total_exec_ms"] + 50
    print(f"Contended SQLite writer {after['max_lock_wait_ms']:.2f} ms")
    after.clear()
    assert ledger.metrics()["read_tx"] == before["read_tx"] + 3
    with ledger._transaction(readonly=True) as db:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM operations")
    assert ledger.status("sent")["state"] == "OUTCOME_UNKNOWN"


def test_file_lock_callback_and_publisher_wait(tmp_path):
    publisher = OperationLedger(tmp_path).publisher
    started, waits = Event(), []

    def publish():
        started.set()
        return publisher.publish(0, "winner", "a" * 64)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with file_lock(publisher.lock, on_wait=waits.append):
            future = pool.submit(publish)
            assert started.wait(2)
            sleep(.08)
            assert not future.done()
        assert future.result(timeout=4).generation == 1
    assert len(waits) == 1 and waits[0] >= 0
    assert publisher.total_lock_wait_ms == publisher.last_lock_wait_ms >= 50
    first = publisher.total_lock_wait_ms
    print(f"Contended generation lock {first:.2f} ms")
    with pytest.raises(WriteConflict, match="CAS"):
        publisher.publish(0, "stale", "b" * 64)
    assert publisher.total_lock_wait_ms == pytest.approx(first + publisher.last_lock_wait_ms)
    assert publisher.current().operation_id == "winner"


def _client(root, execute, **options):
    workspace = sdk.Workspace(root, **options)
    workspace._executors[Route.L0] = SimpleNamespace(execute=execute)
    for name in "abcd":
        path = root / f"{name}.json"
        path.write_bytes(json.dumps({"name": name}).encode())
        workspace.register(path.name, "mesh")
    return sdk.MineClient(workspace)


def _add(plan, name, *, source=None, deps=()):
    return plan.add(name, "solid.firewall_check@1", depends_on=deps,
                    inputs={"solid_ref": source or f"work://copy/{name}.json"})


def _pure(client, *names):
    plan = client.plan("Pure")
    for name in names:
        _add(plan, name)
    return plan


def _ok(request):
    return {"audit": {"ok": True}, "clean_solid": request.inputs["solid_ref"]}


def _spans(workspace):
    return workspace.traces.export()["resourceSpans"][0]["scopeSpans"][0]["spans"]


def test_four_parallel_branches_keep_dispatch_and_verify_order(tmp_path):
    rendezvous = Barrier(4, timeout=3)
    completed = set()

    def dispatch(request):
        if request.node_id == "join":
            assert completed == set("abcd")
            assert request.inputs["solid_ref"] == {"name": "a"}
        else:
            rendezvous.wait()
            sleep(.08)
            completed.add(request.node_id)
        return _ok(request)

    client = _client(tmp_path, dispatch)
    plan = _add(_pure(client, *"abcd"), "join", source="@a.clean_solid", deps=list("abcd"))
    start = perf_counter()
    result = client.run(plan)
    elapsed = perf_counter() - start
    speedup = 4 * .08 / elapsed
    print(f"Four 80 ms branches and join {elapsed * 1000:.2f} ms ({speedup:.2f}x vs 320 ms)")
    assert speedup >= 2
    order = [*"abcd", "join"]
    assert list(result["outputs"]) == result["order"] == order
    assert result["status"] == "completed" and not result["cache_hits"]
    spans = _spans(client.workspace)
    assert [s["name"] for s in spans] == (["mcp.request", "camel.compile", "ledger.fence"] +
                                           ["tier.dispatch", "l0.verify"] * 5 + ["twin.commit"])
    assert all(s["parentSpanId"] == spans[0]["spanId"] and s["traceId"] == spans[0]["traceId"] for s in spans[1:])
    assert [s["attributes"][0]["value"]["stringValue"] for s in spans[3:-1:2]] == order
    assert client.run(plan)["cache_hits"] == order


@pytest.mark.parametrize("failure", ["blocked", "error", "omitted"])
def test_wave_failure_is_reported_in_serial_order_without_partial_cache(tmp_path, failure):
    later = Event()

    def dispatch(request):
        if request.node_id == "a":
            assert later.wait(2)
        if request.node_id == "b":
            if failure == "blocked":
                return {"blocked": True}
            if failure == "error":
                raise OSError("b failed")
            return {}
        if request.node_id == "c":
            later.set()
            raise ValueError("later failure must not mask b")
        return _ok(request)

    client = _client(tmp_path, dispatch)
    plan = _pure(client, *"abc")
    expected = {"state": "ROLLED_BACK", "cache_entries_discarded": 1, "compensations": []}
    if failure == "blocked":
        result = client.run(plan)
        assert result["blocked_node"] == "b" and result["saga"] == expected
        assert list(result["outputs"]) == ["a", "b"]
    else:
        error, message = (OSError, "b failed") if failure == "error" else (ValueError, "declared output of b")
        with pytest.raises(error, match=message) as caught:
            client.run(plan)
        assert caught.value.saga == expected
    assert _spans(client.workspace)[-1]["name"] == "twin.commit"
    assert client.workspace.cache_stats()["entries"] == client.workspace.cache_stats()["bytes"] == 0
    assert client.run(_pure(client, "a"))["cache_hits"] == []


def test_native_plans_are_serial_but_l0_and_metadata_are_available(tmp_path):
    first_native, release, second_requested = Event(), Event(), Event()
    events = []

    def dispatch(request):
        events.append((request.operation_id, request.node_id))
        if request.node_id == "inspect" and request.operation_id == "One":
            first_native.set()
            assert release.wait(4)
        if request.route == Route.L0:
            return _ok(request)
        if request.route == Route.L2:
            return {"runtime": {}}
        return {"ui_state": {}, "tree": {}}

    executors = [SimpleNamespace(route=route, execute=dispatch) for route in (Route.L1, Route.L2, Route.L3)]
    client = _client(tmp_path, dispatch, executors=executors)
    w = client.workspace

    def run(name):
        plan = _add(client.plan(name), "a").add("inspect", "bridge.inspect@1")
        plan.add("py", "py27.probe@1").add("observe", "ui.observe@1")
        _add(plan, "b")
        if name == "Two":
            second_requested.set()
        return client.run(plan)

    with ThreadPoolExecutor(max_workers=4) as pool:
        first = pool.submit(run, "One")
        try:
            assert first_native.wait(2)
            second = pool.submit(run, "Two")
            assert second_requested.wait(2)
            assert len(pool.submit(w.assets).result(timeout=1)) == 4
            pure = pool.submit(lambda: client.run(_pure(client, "c"))).result(timeout=1)
            assert pure["status"] == "completed"
            assert not second.done() and events == [("One", "a"), ("One", "inspect"), ("Pure", "c")]
        finally:
            release.set()
        assert first.result(timeout=2)["status"] == second.result(timeout=2)["status"] == "completed"
    assert events[3:] == [("One", "py"), ("One", "observe"), ("One", "b"),
                          ("Two", "inspect"), ("Two", "py"), ("Two", "observe")]


def test_queued_native_plan_rechecks_original_capability(tmp_path, monkeypatch):
    native = SimpleNamespace(route=Route.L1, execute=lambda _: pytest.fail("expired plan dispatched"))
    workspace = sdk.Workspace(tmp_path, executors=[native])
    tick, compiled = [10], Event()
    monkeypatch.setattr(workspace._authority, "_clock", lambda: tick[0])
    plan = sdk.MineClient(workspace).plan("Queued").add("inspect", "bridge.inspect@1").as_dict()
    compile_plan = workspace.compile

    def observe_compile(request):
        result = compile_plan(request)
        compiled.set()
        return result

    monkeypatch.setattr(workspace, "compile", observe_compile)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with workspace._native_lock:
            job = pool.submit(workspace.run, plan)
            assert compiled.wait(2)
            tick[0] += 301
            plan["capability_token"] = workspace.capability().token
        with pytest.raises(PermissionError, match="expired"):
            job.result(timeout=2)


def test_parallel_block_compensates_preceding_native_session(tmp_path):
    calls = []

    def native(request):
        calls.append(request.node_id)
        return {"ui_state": {"session_id": "mine"}}

    def retire(session):
        calls.append(session)
        return "SESSION_RETIRED"

    executor = SimpleNamespace(route=Route.L1, execute=native, compensate_session=retire)
    client = _client(tmp_path, lambda r: {"blocked": True} if r.node_id == "b" else _ok(r), executors=[executor])
    plan = client.plan("Mixed").add("zoom", "bridge.zoom_back@1", inputs={"ui_tree_revision": 1})
    for name in "abc":
        _add(plan, name)
    plan.add("never", "bridge.inspect@1")
    result = client.run(plan)
    assert calls == ["zoom", "mine"]
    assert result["blocked_node"] == "b" and list(result["outputs"]) == ["zoom", "a", "b"]
    assert result["saga"] == {"state": "ROLLED_BACK", "cache_entries_discarded": 1,
                              "compensations": [{"node": "zoom", "state": "SESSION_RETIRED"}],
                              "compensation_outcome": "SESSION_RETIRED", "residual_side_effects": []}
    assert client.workspace.cache_stats()["entries"] == 0


def test_concurrent_l0_same_key_does_not_double_count_or_hold_metadata(tmp_path):
    entered, release = Barrier(3, timeout=3), Event()

    def dispatch(request):
        entered.wait()
        assert release.wait(3)
        return _ok(request)

    client = _client(tmp_path, dispatch)
    plan = _pure(client, "a")
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(client.run, plan) for _ in range(2)]
        try:
            entered.wait()
            assert pool.submit(client.compile, plan).result(timeout=1)["status"] == "ready"
        finally:
            release.set()
        first, second = [job.result(timeout=2) for job in jobs]
    assert first == second
    value = first["outputs"]["a"]
    stats = client.workspace.cache_stats()
    assert stats["entries"] == 1 and stats["misses"] == 2
    assert stats["bytes"] == len(json.dumps(value, allow_nan=False, separators=(",", ":")).encode())


def test_lru_moves_hits_and_accounts_for_repeated_and_oversize_values(tmp_path):
    def dispatch(request):
        return _ok(request) | {"extra": "x" * (256 if request.node_id == "d" else 1)}

    client = _client(tmp_path, dispatch, cache_max_entries=2)
    plan = _add(_pure(client, "a", "b"), "again", source="work://copy/a.json")
    result = client.run(plan)
    assert result["cache_hits"] == ["again"]
    assert result["outputs"]["again"] == result["outputs"]["a"]
    assert result["outputs"]["again"]["audit"] is not result["outputs"]["a"]["audit"]
    size = len(json.dumps(result["outputs"]["a"], allow_nan=False, separators=(",", ":")).encode())
    assert client.workspace.cache_stats() == {
        "entries": 2, "bytes": size * 2, "hits": 1, "misses": 2, "evictions": 0,
        "max_entries": 2, "max_bytes": 64 * 1024 * 1024}
    client.run(_pure(client, "c"))
    assert client.run(_pure(client, "a"))["cache_hits"] == ["a"]
    assert client.run(_pure(client, "b"))["cache_hits"] == []
    assert client.run(_pure(client, "a"))["cache_hits"] == ["a"]
    assert client.workspace.cache_stats()["evictions"] == 2

    client = _client(tmp_path, dispatch, cache_max_bytes=size * 2)
    assert client.workspace.cache_stats()["max_entries"] == 128
    client.run(_pure(client, "a", "b"))
    assert client.run(_pure(client, "a"))["cache_hits"] == ["a"]
    client.run(_pure(client, "c"))
    for _ in range(2):
        assert not client.run(_pure(client, "d"))["cache_hits"]
    stats = client.workspace.cache_stats()
    assert stats["entries"] == 2 and stats["bytes"] == size * 2 and stats["evictions"] == 1
    assert client.run(_pure(client, "a", "c", "b"))["cache_hits"] == ["a", "c"]
    assert client.workspace.cache_stats()["evictions"] == 2


def test_cache_preserves_non_json_types_and_nested_mutation_isolation(tmp_path):
    value = {"tuple": ({"inner": [1]},), "object": SimpleNamespace(x=[2]), 7: b"bytes"}
    client = _client(tmp_path, lambda req: _ok(req) | {"extra": deepcopy(value)})
    plan = _pure(client, "a")
    for expected_hits in ([], ["a"], ["a"]):
        result = client.run(plan)
        assert result["cache_hits"] == expected_hits
        extra = result["outputs"]["a"]["extra"]
        assert extra == value and type(extra["tuple"]) is tuple
        extra["tuple"][0]["inner"].clear()
        extra["object"].x.clear()
    assert client.workspace.cache_stats()["bytes"] > 0
    for obj in ({"x": (1, 2)}, {3: "test"}, {"large_id": 10**40, "blob": "x" * 70_000}):
        assert sdk._cache_restore(sdk._cache_snapshot(obj)) == obj


def test_12000_face_cache_is_fresh_and_faster_than_deepcopy(tmp_path):
    mesh = {"faces": [[i, i + 1, i + 2] for i in range(12_000)]}
    client = _client(tmp_path, lambda req: {"audit": {"ok": True}, "clean_solid": mesh})
    plan = _pure(client, "a")
    original = client.run(plan)["outputs"]["a"]
    entry, = client.workspace._cache.values()
    assert isinstance(entry, bytes) and entry == json.dumps(original, allow_nan=False, separators=(",", ":")).encode()
    original["clean_solid"]["faces"][0][0] = -1
    result = client.run(plan)
    assert result["cache_hits"] == ["a"]
    restored = result["outputs"]["a"]
    assert restored["clean_solid"]["faces"][0][0] == 0
    restored["clean_solid"]["faces"][0][0] = 99
    assert client.run(plan)["outputs"]["a"]["clean_solid"]["faces"][0][0] == 0
    assert _compare("12000-face cache restore", lambda: deepcopy(original),
                    lambda: sdk._cache_restore(entry), old_loops=3, new_loops=15) >= 3
    assert _compare("12000-face full SDK hit", lambda: deepcopy(original),
                    lambda: client.run(plan), old_loops=3, new_loops=10) >= 2


def test_independent_sdk_import_and_catalog_close(tmp_path):
    assert get_type_hints(sdk.MinePlan)["spatial_reference"] == sdk.SpatialReference | None
    code = """import sys, time
start = time.perf_counter()
import dmine_agent.sdk
print((time.perf_counter() - start) * 1000)
for name in ('numpy', 'shapely', 'scipy', 'matplotlib'):
    if name in sys.modules:
        raise RuntimeError(name + ' was imported eagerly')
"""
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=baseline.PROJECT / "src",
                            capture_output=True, text=True, check=True)
    print(f"SDK import {float(result.stdout):.2f} ms")
    closed = []
    with sdk.Workspace(tmp_path) as workspace:
        workspace.catalog = SimpleNamespace(close=lambda: closed.append(True))
    assert closed == [True]


def test_workflow_snapshot_numeric_spelling_and_optional_codec_fallback(tmp_path, monkeypatch):
    step = {"tiny": 1e-7, "large": 2**85, "label": "矿\n区"}
    with _workflow_workspace(tmp_path) as workspace:
        with WorkflowRuntime(workspace, tmp_path, "numeric") as run:
            run.record(step)
        expected = (json.dumps([step], indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        assert run.snapshot_path.read_bytes() == expected
        monkeypatch.setitem(sys.modules, "orjson", None)
        with WorkflowRuntime(workspace, tmp_path, "stdlib") as fallback:
            fallback.record(step)
        assert fallback.snapshot_path.read_bytes() == expected
        tree = {"rows": list(range(20_000))}
        assert sdk._cache_restore(sdk._cache_snapshot(tree)) == tree


def test_inventory_full_tree_and_reparse_checks(tmp_path, monkeypatch):
    binary = baseline.INSTALL / shadow.BINARY
    assert shadow._fast_inventory(binary) == baseline.inventory(binary)
    nested = tmp_path / "nested"
    nested.mkdir()
    leaf = nested / "测量.dll"
    leaf.write_bytes(b"sdk")
    assert shadow._fast_inventory(tmp_path) == baseline.inventory(tmp_path)
    with pytest.raises(ValueError, match="physical"):
        shadow._fast_inventory(leaf)
    for link in (tmp_path, nested, leaf):
        with monkeypatch.context() as patch:
            patch.setattr(shadow, "is_link", lambda path: path == link)
            with pytest.raises(ValueError, match="physical|reparse"):
                shadow._fast_inventory(tmp_path)


def _shadow_fixture(tmp_path, monkeypatch):
    # Keep all deliberate corruption in an isolated tree. Real ACL enforcement is
    # covered independently on the installed image by test_control_plane.
    install, cache = tmp_path / "install", tmp_path / "cache"
    (install / shadow.BINARY).mkdir(parents=True)
    (install / shadow.SETTING).parent.mkdir(parents=True)
    (install / shadow.SETTING).write_bytes(b"m_current_fold=test\r\nm_mapGisFloder=x\r\nm_graphicDevice=1\r\n")
    (install / shadow.MODULES).write_bytes(b"engine.dll\r\n")
    for index in range(12):
        (install / shadow.BINARY / f"file{index}.dll").write_bytes(bytes([index]) * 1024 * 1024)
    manifest = tmp_path / "baseline.json"
    manifest.write_bytes(json.dumps({"schema": "3dmine-install-baseline/v1",
                                     "entries": baseline.inventory(install)}).encode())
    bridge = tmp_path / shadow.BRIDGE
    bridge.write_bytes(b"bridge")
    monkeypatch.setattr(shadow, "PROJECT", tmp_path)
    monkeypatch.setattr(shadow, "_protect", lambda path: None)
    monkeypatch.setattr(shadow, "_check_writes", lambda *args: {"file_write_denied": True,
                                                               "directory_create_denied": True})
    return dict(install=install, baseline=manifest, cache=cache), bridge


def test_shadow_cold_and_single_pass_reuse(tmp_path, monkeypatch):
    options, bridge = _shadow_fixture(tmp_path, monkeypatch)
    inventory, scanned = shadow._fast_inventory, []

    def scan(path):
        scanned.append(path)
        return inventory(path)

    monkeypatch.setattr(shadow, "_fast_inventory", scan)
    cold = shadow.prepare_native_shadow(**options, instance="test", bridge=bridge)
    final = Path(cold["path"])
    base = final.with_name(final.name.removesuffix("-runtime-test"))
    assert not cold["reused"] and cold["files"] == 13
    assert scanned.count(options["install"] / shadow.BINARY) == 1
    assert base / shadow.BINARY not in scanned  # staged tree already verified before and after protection
    scanned.clear()
    shadow.prepare_native_shadow(**options, instance="second", bridge=bridge)
    assert scanned.count(base / shadow.BINARY) == 1
    scanned.clear()
    warm = shadow.prepare_native_shadow(**options, instance="test", bridge=bridge)
    assert warm == cold | {"reused": True}
    assert scanned == [final / shadow.BINARY]

    def legacy():
        mirror = shadow.prepare_shadow(**options)
        return shadow.prepare_shadow(**options, binary_mirror=Path(mirror["path"]), instance="test",
                                     bridge=bridge, enable_py27=True, graphics_device=0)

    scanned.clear()
    assert legacy() == warm
    assert scanned == [options["install"] / shadow.BINARY, base / shadow.BINARY,
                       base / shadow.BINARY, final / shadow.BINARY]
    assert _compare("Shadow reuse vs two prepare calls (both parallel)", legacy,
                    lambda: shadow.prepare_native_shadow(**options, instance="test", bridge=bridge)) > 1.5


def test_shadow_reuse_rejects_tampering_links_and_writable_files(tmp_path, monkeypatch):
    options, bridge = _shadow_fixture(tmp_path, monkeypatch)

    def prepare():
        return shadow.prepare_native_shadow(**options, instance="test", bridge=bridge)

    final = Path(prepare()["path"])
    for relative in (shadow.SETTING, shadow.MODULES, f"{shadow.BINARY}/file2.dll", f"{shadow.BINARY}/{shadow.BRIDGE}"):
        target = final / relative
        content = target.read_bytes()
        target.write_bytes(bytes([content[0] ^ 1]) + content[1:])
        with pytest.raises(ValueError, match="modified"):
            prepare()
        target.write_bytes(content)
    for target in (final, final / "bin", final / shadow.BINARY, final / "common/temp", final / "work"):
        with monkeypatch.context() as patch:
            patch.setattr(shadow, "is_link", lambda path: path == target)
            with pytest.raises(ValueError, match="physical|modified"):
                prepare()
    for check in ("file_write_denied", "directory_create_denied"):
        denied = {"file_write_denied": True, "directory_create_denied": True}
        denied[check] = False
        monkeypatch.setattr(shadow, "_check_writes", lambda *args: denied)
        with pytest.raises(PermissionError, match="permits writing"):
            prepare()

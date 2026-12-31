"""Control-plane regressions with real CAS, durable ledger and simulated pipe faults."""

from collections import Counter
from contextlib import closing
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import sqlite3
from struct import calcsize, unpack_from
import sys
from threading import RLock
from types import SimpleNamespace

import anyio
from jsonschema import Draft202012Validator
import pytest

from dmine_agent import cas, cli, protocol_fsm, sdk
from dmine_agent.baseline import PROJECT, is_link, sha256
from dmine_agent.catalog_fts import Catalog
from dmine_agent.digital_twin import DigitalTwin
from dmine_agent.executors import native_pipe_client as pipe, native_workspace as nw, py27_sandbox as py27
from dmine_agent.executors.native_pipe_client import Action, BridgeReply, Status
from dmine_agent.executors.ports import Dispatch, Route
from dmine_agent.headless.crs_guard import SpatialReference
from dmine_agent.ledger import OperationLedger, WriteConflict
from dmine_agent.mcp_server import make_server
from dmine_agent.sdk import MineClient, Workspace
from dmine_agent.surfaces import PROFILES, ToolService, list_bytes, tool_output


def dispatch(op, inputs=None, route=Route.L1, operation_id="Test"):
    return Dispatch(operation_id, 0, "node", route, op, inputs or {}, {})


def test_missing_path_and_optional_py27_runtime(tmp_path, monkeypatch):
    missing = tmp_path / "missing"
    assert not is_link(missing)
    file = tmp_path / "file"
    file.touch()
    assert not is_link(file / "child")
    home, shadow = tmp_path / "py27", tmp_path / "shadow"
    binary = shadow / "bin/nt_x64"
    binary.mkdir(parents=True)
    (shadow / "work").mkdir()
    (binary / "mine.pyd").touch()
    (binary / "mine_enum.py").touch()
    monkeypatch.setattr(py27, "SHADOW_CACHE", tmp_path)
    monkeypatch.setattr(py27, "PY27_HOME", home)
    calls = []

    def delegate(request):
        calls.append(request)
        return {"artifact": {"entities": []}, "ui_state": {"ui_tree_revision": 8}}

    sandbox = py27.Py27Sandbox(shadow, native=SimpleNamespace(execute=delegate))
    assert not sandbox.available
    inputs = {"procedure": {"operation": "document"}, "ui_tree_revision": 7}
    output = sandbox.execute(dispatch("py27.exec@1", inputs, Route.L2))
    assert output == {"result": {"entities": []}, "ui_state": {"ui_tree_revision": 8}}
    assert calls == [dispatch("bridge.inventory@1", {"ui_tree_revision": 7})]
    for op, args in [("py27.probe@1", {}), ("py27.point3d@1", dict(x=0, y=0, z=0)),
                     ("py27.exec@1", {"procedure": {"operation": "vector", "points": [[1, 2, 3], [0, 0, 1]]}})]:
        with pytest.raises(py27.Py27SandboxError, match="Py2.7 runtime is unavailable"):
            sandbox.execute(dispatch(op, args, Route.L2))
    home.mkdir()
    assert not py27.Py27Sandbox(shadow).available
    (home / "python.exe").touch()
    assert py27.Py27Sandbox(shadow).available
    for linked in (home, home / "python.exe", shadow, shadow / "bin", binary, shadow / "work",
                   binary / "mine.pyd", binary / "mine_enum.py"):
        monkeypatch.setattr(py27, "is_link", lambda path: path == linked)
        with pytest.raises(ValueError):
            py27.Py27Sandbox(shadow)


def test_ledger_pre_dispatch_abort_and_readers_during_writer(tmp_path):
    ledger = OperationLedger(tmp_path)
    ledger.begin("never-sent", 0, b"input")
    assert ledger.reconcile("never-sent")["state"] == "ABORTED"
    ledger.begin("sent", 0, b"input")
    ledger.mark_side_effect_possible("sent")
    with closing(sqlite3.connect(ledger.path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        assert ledger.status("sent") == ledger.pending()
        assert ledger.native_receipt("sent") is None
    with pytest.raises(WriteConflict):
        ledger.apply("sent")
    assert ledger.reconcile("sent")["reconciliation_outcome"] == "RECONCILE_REQUIRED"
    reopened = OperationLedger(tmp_path)
    assert reopened.reconcile("sent")["state"] == "OUTCOME_UNKNOWN"
    with pytest.raises(WriteConflict):
        reopened.begin("retry", 0, b"input")


def test_mark_unknown_is_not_an_abort_even_without_effect_flag(tmp_path):
    ledger = OperationLedger(tmp_path)
    ledger.begin("maybe", 0, b"input")
    ledger.mark_unknown("maybe")
    assert ledger.reconcile("maybe")["state"] == "OUTCOME_UNKNOWN"


def test_upgrade_existing_ledger_keeps_history_and_fences_old_unknowns(tmp_path):
    root = tmp_path / ".agent"
    root.mkdir()
    path = tmp_path / "legacy.3dm"
    write_export(path)
    store = cas.ContentStore(root / "cas")
    payload = store.put(nw._json({"action": Action.SAVE_ACTIVE, "file": path.name}))
    data = store.put(nw._json({"artifact": nw._export_receipt(path)}))
    with closing(sqlite3.connect(root / "ledger.sqlite")) as db, db:
        db.execute("CREATE TABLE operations(operation_id TEXT PRIMARY KEY, expected INTEGER, digest TEXT, state TEXT)")
        db.execute("CREATE TABLE native_receipts(operation_id TEXT PRIMARY KEY, digest TEXT)")
        db.execute("INSERT INTO operations VALUES ('old/node', 0, ?, 'COMMITTED')", (payload,))
        db.execute("INSERT INTO native_receipts VALUES ('old/node', ?)", (data,))
        db.execute("INSERT INTO operations VALUES ('lost/node', 1, ?, 'OUTCOME_UNKNOWN')", (payload,))
    slot = Slot(tmp_path)
    assert slot.native.observe_outcome("old/node")["replayed"]
    assert slot.native.observe_outcome("lost/node")["state"] == "OUTCOME_UNKNOWN"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="artifact"):
        slot.native.observe_outcome("old/node")


class Slot:
    """Use the production twin and ledger. Only replace the process and pipe."""

    def __init__(self, work):
        self.work = work
        self.ledger = OperationLedger(work / ".agent")
        self.twin = DigitalTwin(work / ".agent/ui_revision")
        self.session_id = "live"
        self.pipe = SimpleNamespace(call=self.call)
        self.calls = []
        self.reply = BridgeReply(Status.OK, 1, 10, 4, 0, "Drawing")
        self.pool = SimpleNamespace(lock=RLock(), probe=True, _slot=lambda _: self)
        self.native = nw.NativePipeExecutor(self.pool, "local")
        self.observe()

    def observe(self):
        assert self.session_id is not None
        return self.twin.update(self.session_id, self.reply)

    def stop(self):
        self.session_id = None

    def call(self, action, revision, leaf):
        self.calls.append((action, leaf))
        assert self.ledger.pending()["effect_uncertain"]
        self.emit(self.work / leaf)
        self.reply = replace(self.reply, revision=revision + 1)
        return self.reply

    @staticmethod
    def emit(path):
        write_export(path)


def write_export(path, data=b"new"):
    path.write_bytes(data)
    path.with_name(path.name + ".json").write_bytes(nw._json({"schema": "dmine-active-export/v1",
                                                              "bytes": len(data), "entities": 1}))


EXPORT = dispatch("bridge.export@1", {"filename": "same.3dm", "ui_tree_revision": 1})


def test_old_named_file_is_never_dispatch_evidence(tmp_path):
    slot = Slot(tmp_path)
    target = tmp_path / "same.3dm"
    write_export(target, b"old")
    with pytest.raises(FileExistsError):
        slot.native.execute(EXPORT)
    assert not slot.calls
    # Old-style reservations did not contain a per-dispatch staging token.
    slot.ledger.begin("Test/node", 0, nw._json({"action": Action.SAVE_ACTIVE, "file": target.name}))
    slot.ledger.mark_unknown("Test/node")
    result = slot.native.observe_outcome("Test/node")
    assert result["state"] == "OUTCOME_UNKNOWN" and result["code"] == "RECONCILE_REQUIRED"
    assert target.read_bytes() == b"old" and slot.ledger.native_receipt("Test/node") is None
    assert slot.ledger.publisher.current().generation == 0


def test_export_collision_after_dispatch_preserves_unrelated_file(tmp_path):
    slot = Slot(tmp_path)

    def lost(path):
        write_export(path)
        write_export(tmp_path / "same.3dm", b"old")
        raise ConnectionError

    slot.emit = lost
    assert slot.native.execute(EXPORT)["state"] == "OUTCOME_UNKNOWN"
    assert slot.native.observe_outcome("Test/node")["state"] == "OUTCOME_UNKNOWN"
    assert (tmp_path / "same.3dm").read_bytes() == b"old"
    assert slot.ledger.native_receipt("Test/node") is None
    assert slot.ledger.publisher.current().generation == 0


@pytest.mark.parametrize("fault", ["lost_reply", "before_receipt", "before_publish", "after_pointer", "none"])
def test_reconcile_once_and_replay_only_verified_outputs(tmp_path, monkeypatch, fault):
    slot = Slot(tmp_path)
    ledger = slot.ledger

    def disconnect(*args):
        raise ConnectionError("disconnect")

    with monkeypatch.context() as patch:
        if fault == "lost_reply":
            def emit(path):
                write_export(path)
                disconnect()
            slot.emit = emit
        elif fault == "before_receipt":
            patch.setattr(ledger, "record_native_receipt", disconnect)
        elif fault == "before_publish":
            patch.setattr(ledger, "publish_native", disconnect)
        elif fault == "after_pointer":
            publish = ledger.publisher.publish

            def lost(*args):
                publish(*args)
                disconnect()
            patch.setattr(ledger.publisher, "publish", lost)
        initial = slot.native.execute(EXPORT)
    assert initial["state"] == ("COMMITTED" if fault == "none" else "OUTCOME_UNKNOWN")
    assert ledger.publisher.current().generation == int(fault in {"none", "after_pointer"})
    slot.ledger = OperationLedger(ledger.path.parent)
    result = slot.native.observe_outcome("Test/node")
    assert result["state"] == "COMMITTED"
    assert result["replayed"] is True and result["live_ui_state"] is False and "ui_state" not in result
    assert slot.native.execute(EXPORT) == result
    assert ledger.publisher.current().generation == 1 and len(slot.calls) == 1
    target = tmp_path / "same.3dm"
    artifact, proof = result["artifact"], result["provenance"]
    assert artifact["path"] == str(target) and artifact["filename"] == target.name
    assert proof["token"] in slot.calls[0][1] and slot.calls[0][1] != target.name
    assert not Path(proof["staged_path"]).exists()
    assert proof["session_id"] == "live" and proof["dispatch_id"] == "Test/node"
    assert proof["input_digest"] == ledger.status("Test/node")["digest"]
    assert proof["output_sha256"] == artifact["sha256"] == sha256(target)
    with monkeypatch.context() as patch:
        patch.setattr(cas, "is_link", lambda path: path == target)
        with pytest.raises(ValueError, match="artifact"):
            slot.native.execute(EXPORT)
    target.write_bytes(b"bad")
    with pytest.raises(ValueError, match="artifact"):
        slot.native.execute(EXPORT)
    target.unlink()
    with pytest.raises(ValueError, match="artifact"):
        slot.native.observe_outcome("Test/node")
    assert len(slot.calls) == 1


def test_failure_after_receipt_will_not_publish_tampered_artifact(tmp_path, monkeypatch):
    slot = Slot(tmp_path)
    with monkeypatch.context() as patch:
        def fail(_):
            raise ConnectionError
        patch.setattr(slot.ledger, "publish_native", fail)
        assert slot.native.execute(EXPORT)["state"] == "OUTCOME_UNKNOWN"
    (tmp_path / "same.3dm").write_bytes(b"bad")
    assert slot.native.observe_outcome("Test/node")["state"] == "OUTCOME_UNKNOWN"
    assert slot.ledger.publisher.current().generation == 0


def test_explicit_bridge_refusal_releases_writer_but_unconfirmed_action_does_not(tmp_path):
    slot = Slot(tmp_path)
    slot.pipe.call = lambda *_: replace(slot.reply, status=Status.UNSUPPORTED)
    result = slot.native.execute(dispatch("bridge.inventory@1", {"ui_tree_revision": 1}))
    assert result["state"] == "ABORTED" and result["reconciliation_outcome"] == "NO_EFFECT_CONFIRMED"
    assert slot.ledger.pending() is None
    slot.pipe.call = lambda *_: replace(slot.reply, status=Status.FAILED)
    next_input = {"ui_tree_revision": slot.observe()["ui_tree_revision"]}
    result = slot.native.execute(dispatch("bridge.inventory@1", next_input, operation_id="Second"))
    assert result["state"] == "OUTCOME_UNKNOWN"
    assert slot.ledger.reconcile("Second/node")["state"] == "OUTCOME_UNKNOWN"


def test_postcondition_failure_is_unknown_for_native_and_ui(tmp_path, monkeypatch):
    slot = Slot(tmp_path / "native")
    slot.emit = lambda _: None
    response = slot.native.execute(dispatch("bridge.command@1", {"command": "AppServerM0::ZoomBack",
                                            "ui_tree_revision": 1, "modal": "Absent"}))
    assert response["code"] == "EXPECTED_MODAL_MISSING"
    assert response["state"] == slot.ledger.reconcile("Test/node")["state"] == "OUTCOME_UNKNOWN"
    ui = Slot(tmp_path / "ui")
    executor = nw.UiaExecutor(ui.native)
    target = dict(source="UIA", hwnd=1, root=10, path="0", windowClass="Button", role="Button", name="OK")
    state = ui.twin.update(ui.session_id, ui.reply, rows=[target])
    executor._observation = (state, {"rows": [target], "modals": []})
    revision = state["ui_tree_revision"]
    monkeypatch.setattr(executor, "_probe", lambda *_: {"action": {
        "consumedRevision": revision, "modals": [], "status": "POSTCONDITION_FAILED"}})
    ui.pipe.call = lambda _: ui.reply
    response = executor.execute(dispatch("ui.act@1", {"ui_tree_revision": revision,
        "action": {"verb": "click", "selector": {"name": "OK"}}}, Route.L3))
    assert response["code"] == "POSTCONDITION_FAILED"
    assert response["state"] == ui.ledger.reconcile("Test/node")["state"] == "OUTCOME_UNKNOWN"


def test_saga_distinguishes_session_retirement_and_durable_export(tmp_path):
    slot = Slot(tmp_path)
    slot.emit = lambda path: write_export(path) if path.suffix == ".3dm" else None
    client = MineClient(Workspace(tmp_path, executors=[slot.native]))
    plan = (client.plan("Saga")
            .add("zoom", "bridge.zoom_back@1", inputs={"ui_tree_revision": 1})
            .add("save", "bridge.export@1", depends_on=["zoom"],
                 inputs={"ui_tree_revision": "@zoom.ui_state", "filename": "saved.3dm"})
            .add("stale", "bridge.fit_world@1", inputs={"ui_tree_revision": 1}))
    failed = client.run(plan)
    assert failed["blocked_node"] == "stale" and slot.session_id is None
    saga = failed["saga"]
    assert saga["state"] == saga["compensation_outcome"] == "PARTIAL_COMMIT"
    assert saga["compensations"] == [{"node": "zoom", "state": "SESSION_RETIRED"}]
    path = tmp_path / "saved.3dm"
    assert saga["residual_side_effects"] == [{"node": "save", "operation": "bridge.export@1",
        "state": "COMMITTED", "path": str(path), "filename": path.name, "sha256": sha256(path)}]


def test_saga_unknown_requires_original_dispatch(tmp_path):
    slot = Slot(tmp_path)
    slot.emit = lambda _: None
    client = MineClient(Workspace(tmp_path, executors=[slot.native]))
    failure = client.run(client.plan("Unknown").add("export", "bridge.export@1", inputs=EXPORT.inputs))
    saga = failure["saga"]
    assert saga["state"] == saga["compensation_outcome"] == "RECONCILE_REQUIRED"
    assert saga["residual_side_effects"][0]["dispatch_id"] == "Unknown/export"


def test_saga_keeps_workflow_artifacts_when_later_node_raises(tmp_path):
    (tmp_path / "drawing.3ds").write_bytes(b"source")
    artifact = {"path": "products/result.3dm", "sha256": "c" * 64}

    def execute(request):
        if request.operation == "workflow.dtm_contour@1":
            return {"receipt": {"artifacts": [artifact]}}
        raise RuntimeError("offline")

    w = Workspace(tmp_path, executors=[SimpleNamespace(route=Route.L1, execute=execute)])
    ref = w.register("drawing.3ds", "drawing")
    plan = (MineClient(w).plan("Workflow").add("build", "workflow.dtm_contour@1", inputs={"file_ref": ref})
            .add("inspect", "bridge.inspect@1").as_dict())
    envelope = ToolService(w).call("dmine_plan_run", {"plan": plan})
    assert envelope["status"] == "error" and envelope["data"]["code"] == "RUNTIME_ERROR"
    saga = envelope["data"]["saga"]
    assert saga["state"] == "PARTIAL_COMMIT"
    assert saga["residual_side_effects"] == [artifact | {"node": "build", "operation": "workflow.dtm_contour@1",
                                                         "state": "COMMITTED"}]


def test_draft_confirmation_job_and_abi():
    source = (PROJECT / "native/Module_99_AgentBridge/bridge.cpp").read_text(encoding="utf-8")
    job = source.split("struct Job {")[1].split("};")[0]
    complete = source.split("void complete(")[1].split("void release(")[0]
    assert "const bool draft_dispatch;" in job and "input.action == RunDraftCommand" in source
    assert "job->draft_dispatch" in complete and "job->output.flags |= 4u" in complete
    assert "complete(active_job, Modal)" in source and "complete(job, result, flags)" in source
    assert "draft_dispatch =" not in source
    assert "length >= ARRAYSIZE(work_path)" in source
    assert "WC_ERR_INVALID_CHARS" in source and "MultiByteToWideChar" in source
    assert pipe._REQUEST.size == 80 and pipe._REPLY.size == 544
    assert calcsize("<IIIid64s64s64s64s") == 280


MESH = {"vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "faces": [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]}
FIELDS = dict(density_field="SG", category_field="type", ore_label="ore", grade_field="TFe")
RESERVES = dict(schema="dmine-reserves/v1", volume_m3=5, ore_tonnes=10, other_tonnes=0,
                grade_percent=2, metal_tonnes=0.2)


@pytest.mark.parametrize("changes", [
    {"grade_percent": 125, "metal_tonnes": 12.5}, {"grade_percent": 125, "ore_tonnes": 0, "metal_tonnes": 0},
    {"metal_tonnes": 100}, {"metal_tonnes": .201}, {"volume_m3": -1}, {"other_tonnes": -1},
    {"ore_tonnes": -1}, {"metal_tonnes": -1}, {"grade_percent": -1},
    {"grade_percent": 100, "metal_tonnes": 10.0000001},
])
def test_reserve_receipt_requires_physical_mass_balance(tmp_path, changes):
    path = tmp_path / "receipt.json"
    path.write_bytes(nw._json(RESERVES | changes))
    with pytest.raises(ValueError):
        nw._reserve_receipt(path)
    path.write_bytes(nw._json(RESERVES | {"metal_tonnes": .200019}))
    assert nw._reserve_receipt(path)["metal_tonnes"] == .200019


def test_legacy_reserve_wire_is_unchanged_and_explicit_units_fail_closed():
    args = FIELDS | {"solid_ref": MESH}
    legacy = nw._reserve_payload(args)
    assert legacy == nw._reserve_payload(args | {"grade_unit": "percent"})
    assert len(legacy) == 440 == 280 + 24 * len(MESH["vertices"]) + 16 * len(MESH["faces"])
    assert unpack_from("<IIIid", legacy) == (0x31535244, 4, 4, 0, 2.7)
    for mismatch in [{"grade_unit": "g/t"}, {"grade_unit": "fraction"}, {"grade_field": "Au (g/t)"}]:
        with pytest.raises(ValueError, match="percent"):
            nw._reserve_payload(args | mismatch)


def test_reserves_crs_and_model_binding_precede_dispatch(tmp_path):
    slot = Slot(tmp_path)
    w = Workspace(tmp_path, executors=[slot.native])
    client = MineClient(w)
    (tmp_path / "mesh.json").write_bytes(nw._json(MESH))
    (tmp_path / "model.blk").write_bytes(b"model-A")
    args = FIELDS | {"solid_ref": w.register("mesh.json", "mesh"), "ui_tree_revision": 1,
                     "block_model_ref": w.register("model.blk", "drawing")}
    plan = client.plan("Bind").add("reserve", "bridge.block_reserves@1", inputs=args)
    missing = client.compile(plan)
    assert missing["status"] == "blocked" and missing["elicitation"][0]["field"] == "spatial_reference"
    plan.spatial_reference = SpatialReference(4490, "LON_LAT_Z_UP", "degree")
    with pytest.raises(ValueError, match="projected"):
        client.compile(plan)
    plan.spatial_reference = SpatialReference(4528)
    with pytest.raises(ValueError, match="prefix"):
        client.run(plan)
    plan.spatial_reference = SpatialReference(4549)
    args["grade_unit"] = "g/t"
    with pytest.raises(ValueError, match="percent"):
        client.run(plan)
    args["grade_unit"] = "percent"
    assert client.compile(plan)["status"] == "ready" and not slot.calls

    def wrong_model(path):
        path.write_bytes(nw._json(RESERVES))
        path.with_name(path.name + ".verified").write_bytes(nw._json({"block_model_sha256": "0" * 64}))

    slot.emit = wrong_model
    result = client.run(plan)
    assert result["outputs"]["reserve"]["state"] == "OUTCOME_UNKNOWN"
    assert slot.native.observe_outcome("Bind/reserve")["state"] == "OUTCOME_UNKNOWN"
    assert slot.ledger.publisher.current().generation == 0


@pytest.mark.parametrize("op", ["bridge.inventory@1", "bridge.export@1", "bridge.block_reserves@1"])
def test_history_has_no_live_revision_and_cannot_feed_later_node(tmp_path, op):
    slot = Slot(tmp_path)
    w = Workspace(tmp_path, executors=[slot.native])
    client = MineClient(w)
    args = {"ui_tree_revision": 1}
    if op == "bridge.export@1":
        args["filename"] = "export.3dm"
    elif op == "bridge.block_reserves@1":
        (tmp_path / "mesh.json").write_bytes(nw._json(MESH))
        (tmp_path / "model.blk").write_bytes(b"model")
        args.update(FIELDS, solid_ref=w.register("mesh.json", "mesh"),
                    block_model_ref=w.register("model.blk", "drawing"))

    def interrupted(path):
        if op == "bridge.inventory@1":
            path.write_bytes(nw._json({"schema": "dmine-active-entities/v1", "entities": []}))
        elif op == "bridge.export@1":
            write_export(path)
        else:
            path.write_bytes(nw._json(RESERVES))
            digest = path.with_suffix(".model").read_text(encoding="ascii")
            path.with_name(path.name + ".verified").write_bytes(nw._json({"block_model_sha256": digest}))
        raise ConnectionError

    slot.emit = interrupted
    plan = client.plan("History", spatial_reference=SpatialReference(4549)).add("result", op, inputs=args)
    assert client.run(plan)["outputs"]["result"]["state"] == "OUTCOME_UNKNOWN"
    reconciled = slot.native.observe_outcome("History/result")
    replay = client.run(plan)["outputs"]["result"]
    assert replay == reconciled and replay["state"] == "COMMITTED"
    assert replay["replayed"] and not replay["live_ui_state"] and "ui_state" not in replay
    if op == "bridge.block_reserves@1":
        assert replay["artifact"]["block_model_sha256"] == sha256(tmp_path / "model.blk")
    plan.add("act", "bridge.fit_world@1", inputs={"ui_tree_revision": "@result.ui_state"}, depends_on=["result"])
    with pytest.raises(ValueError, match="live UI revision"):
        client.run(plan)
    assert len(slot.calls) == 1


@pytest.mark.parametrize("issue", [
    {"row_counts": {"定位表": 0}}, {"survey_issues": {"X": "missing_survey"}}, {"missing_collar": True},
    {"blocked": True}, {"orphan_surveys": ["A"]}, {"interval_findings": {"岩性表": {"A": {"missing_collar": True}}}},
])
def test_mdb_findings_block_the_plan(monkeypatch, issue):
    audit = {"row_counts": {"定位表": 1}, "interval_findings": {}} | issue
    monkeypatch.setattr(sdk, "audit_mdb", lambda *a, **kw: audit)
    request = dispatch("drillhole.mdb_audit@1", {"mdb_ref": "sample.mdb"}, Route.L0)
    assert sdk._HeadlessExecutor().execute(request)["blocked"] is True


def test_deeply_frozen_plan_and_typed_executor_arguments(tmp_path):
    w = Workspace(tmp_path, executors=[SimpleNamespace(route=Route.L2), SimpleNamespace(route=Route.L3)])
    action = {"selector": {"name": "A"}, "verb": "click"}
    procedure = {"operation": "vector", "points": [[1, 2, 3], [4, 5, 6]]}
    plan = (MineClient(w).plan("Snapshot")
            .add("ui", "ui.act@1", inputs={"action": action, "ui_tree_revision": 1})
            .add("vector", "py27.exec@1", inputs={"procedure": procedure})).as_dict()
    frozen = w.compile(plan)
    action["selector"]["name"] = "B"
    procedure["points"][0][0] = 999
    ui, vector = frozen.nodes
    assert ui.inputs["action"]["selector"]["name"] == "A"
    assert vector.inputs["procedure"]["points"][0] == (1, 2, 3)
    with pytest.raises(TypeError):
        ui.inputs["action"]["selector"]["name"] = "C"
    with pytest.raises(TypeError):
        vector.inputs["procedure"]["points"][0][0] = 100
    assert all(a.cache_key != b.cache_key for a, b in zip(frozen.nodes, w.compile(plan).nodes))
    args = w._arguments(vector, {}, {})
    assert py27.validate_procedure(args["procedure"])
    assert json.loads(json.dumps(w._arguments(ui, {}, {})))["action"]["selector"]["name"] == "A"


def test_py27_conditional_revision_is_elicited_before_any_dispatch(tmp_path):
    w = Workspace(tmp_path, executors=[SimpleNamespace(route=Route.L2)])
    (tmp_path / "file.blk").write_bytes(b"invalid")
    asset = w.register("file.blk", "native")
    client = MineClient(w)
    inputs = {"procedure": {"operation": "document"}}
    plan = client.plan("Cross").add("first", "native.header@1", inputs={"file_ref": asset}).add(
        "doc", "py27.exec@1", inputs=inputs)
    blocked = client.run(plan)
    assert blocked["status"] == "blocked" and "outputs" not in blocked
    assert blocked["elicitation"] == [{"node": "doc", "field": "ui_tree_revision", "expected": "revision"}]
    inputs.update(procedure={"operation": "vector", "points": [[1, 2, 3], [0, 0, 0]]}, ui_tree_revision=4)
    with pytest.raises(ValueError, match="standalone Py2.7 procedures do not accept a UI revision"):
        client.compile(plan)


def test_asset_snapshot_binds_both_mesh_bytes_and_path_consumers(tmp_path, monkeypatch):
    mesh, drawing = tmp_path / "mesh.json", tmp_path / "draw.blk"
    mesh.write_bytes(nw._json(MESH))
    drawing.write_bytes(b"original")

    def mutate_original(request):
        mesh.write_bytes(b"{}")
        drawing.write_bytes(b"modified")
        return {"ui_state": {}}

    w = Workspace(tmp_path, executors=[SimpleNamespace(route=Route.L1, execute=mutate_original)])
    file_ref = w.register(drawing.name, "native")
    solid = w.register(mesh.name, "mesh")
    client = MineClient(w)
    plan = (client.plan("Snapshot").add("mutate", "bridge.inspect@1")
            .add("mesh", "solid.firewall_check@1", inputs={"solid_ref": solid})
            .add("file", "native.header@1", inputs={"file_ref": file_ref}))
    monkeypatch.setattr(sdk, "audit_native", lambda path: {"bytes": path.read_bytes()})
    result = client.run(plan)
    assert result["outputs"]["file"]["header"]["bytes"] == b"original"
    assert result["outputs"]["mesh"]["clean_solid"] == MESH
    with pytest.raises(PermissionError, match="changed"):
        client.run(plan)
    mesh.write_bytes(nw._json(MESH))
    drawing.write_bytes(b"original")
    monkeypatch.setattr(sdk.shutil, "copyfile", lambda src, dest: dest.write_bytes(b"wrong"))
    with pytest.raises(PermissionError, match="changed"):
        client.run(plan)
    assert drawing.read_bytes() == b"original"


@pytest.mark.parametrize(("exc", "code"), [
    (sqlite3.OperationalError("database error"), "SQLITE_ERROR"),
    (WriteConflict("stale writer"), "WRITE_CONFLICT"),
    (py27.Py27SandboxError("Py2.7 runtime is unavailable: python.exe"), "PY27_UNAVAILABLE"),
    (RuntimeError("runtime"), "RUNTIME_ERROR"), (OverflowError("integer"), "VALIDATION_ERROR"),
    (LookupError("encoding"), "VALIDATION_ERROR"), (Exception("uncategorized"), "INTERNAL_ERROR"),
])
def test_service_and_mcp_preserve_error_envelope(exc, code):
    from mcp.types import CallToolRequest

    def fail(_):
        raise exc

    name = "dmine_status"
    service = ToolService(Workspace())
    service.tools[name] = replace(service.tools[name], run=fail)
    envelope = service.call(name, {})
    assert envelope == {"status": "error", "data": {"message": str(exc), "code": code, "retryable": False}}
    Draft202012Validator(tool_output(name)).validate(envelope)
    server = make_server(service)
    request = CallToolRequest(method="tools/call", params={"name": name, "arguments": {}})
    result = anyio.run(server.request_handlers[CallToolRequest], request).root
    assert result.isError is True and result.structuredContent == envelope
    assert json.loads(result.content[0].text) == envelope


def test_repl_continues_on_error(monkeypatch, capsys):
    service = ToolService(Workspace())

    def fail(_):
        raise RuntimeError("offline")

    service.tools["dmine_catalog_info"] = replace(service.tools["dmine_catalog_info"], run=fail)
    monkeypatch.setattr(sys, "stdin", io.StringIO(
        'broken\n{"tool":"dmine_catalog_info"}\n{"tool":"dmine_status"}\nexit\n'))
    assert cli._repl(service) == 0
    invalid, failure, success = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert invalid["data"]["code"] == "VALIDATION_ERROR"
    assert failure["data"] == {"code": "RUNTIME_ERROR", "message": "offline", "retryable": False}
    assert success["data"]["tier"] == "L0_HEADLESS" and success["data"]["py27_available"] is False


def test_profile_budget_and_block_encoding(tmp_path):
    assert {key: len(value) for key, value in PROFILES.items()} == {"compact": 15, "hybrid": 22, "code_mode": 4}
    assert list_bytes("hybrid") < 20000
    service = ToolService(Workspace(tmp_path))
    for tool in service.describe():
        assert tool["inputSchema"]["type"] == tool["outputSchema"]["type"] == "object"
        Draft202012Validator.check_schema(tool["inputSchema"])
        Draft202012Validator.check_schema(tool["outputSchema"])
    schema = service.tools["dmine_block_text_stats"].input_schema
    assert schema["properties"]["encoding"] == {"enum": ["utf-8", "utf-8-sig", "gb18030", "cp936"]}
    assert "encoding" not in schema["required"]
    path = tmp_path / "blocks.csv"
    path.write_text("X,Y,Z,品位\n1,2,3,4\n", encoding="utf-8-sig")
    ref = service.workspace.register(path.name, "block_text")
    result = service.call("dmine_block_text_stats", {"ref": ref, "encoding": "utf-8-sig"})
    assert result["status"] == "ok" and result["data"]["rows"] == 1
    assert "品位" in result["data"]["statistics"]


def test_legacy_catalog_full_recall_no_writes_and_stable_rank():
    catalog = Catalog(sdk.DEFAULT_CATALOG)
    before = sha256(catalog.path)
    assert catalog.metadata()["journal_mode"] == "delete"
    assert catalog.search('") OR absentTokenZQ * --') == []
    assert catalog.search("zoomback")[0]["key"] == "AppServerM0::ZoomBack"
    assert catalog.search("ordinarykriging")[0]["key"] == "OrdinaryKriging"
    assert catalog.search("pydb3dpolyline")[0]["key"] == "pyDb3DPolyline"
    with closing(catalog._connect()) as db:
        docs = list(db.execute("""SELECT kind,key,title FROM docs WHERE
            kind IN ('command','pyd_class','python_enum','alias') ORDER BY id"""))
    counts = Counter()
    original = []
    for kind, key, title in docs:
        hits = [item["key"] for item in catalog.search(title.lower(), kind=kind)]
        assert key in hits, (kind, title, hits)
        if kind == "command":
            suffix = title.split("::")[-1].lower()
            assert key in [item["key"] for item in catalog.search(suffix, kind=kind)]
        counts[kind] += 1
        original.append([r["key"] for r in catalog.search(title, kind=kind)])
    assert counts == {"command": 753, "pyd_class": 96, "python_enum": 59, "alias": 37}
    # Ordered key lists recorded against the original 2017.5 read-only catalog.
    assert hashlib.sha256(json.dumps(original).encode()).hexdigest() == (
        "9d677cb87f5e560394668d39be84676a5ec3ed793d164d8e2496c4dafd933c54")
    cases = json.loads((PROJECT / "data/catalog-top5.json").read_bytes())
    protocol = json.loads((PROJECT / "benchmarks/suites/protocol_30.json").read_bytes())
    queries = cases + [case for case in protocol["cases"] if case["check"] == "catalog"]
    assert len(cases) == 25 and len(queries) == 36
    ordered = []
    for case in queries:
        hits = [r["key"] for r in catalog.search(case["query"], 5, case.get("kind"))]
        assert set(case.get("expected", case.get("expected_keys"))) <= set(hits)
        ordered.append(hits)
    assert hashlib.sha256(json.dumps(ordered).encode()).hexdigest() == (
        "1f1f99cea37418051c85fdc97f926a07122632a448636974cf7eda2baefaa39a")
    assert sha256(catalog.path) == before
    assert all(not Path(str(catalog.path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))


def test_optimized_fsm_rejects_commit_without_receipt():
    source = Path(protocol_fsm.__file__).read_text(encoding="utf-8")
    ns = {"__name__": "optimized_fsm"}
    exec(compile(source, "<fsm>", "exec", optimize=1), ns)
    assert ns["verify"]() == {"states": 130, "transitions": 212, "terminal_states": 7,
                              "invariant_violations": 0, "eventual_settlement_under_weak_fairness": True}
    original = ns["successors"]

    def corrupt(state):
        yield from original(state)
        if state == ns["State"]():
            yield "Ack", ns["update"](state, 0, phase="COMMITTED")
    ns["successors"] = corrupt
    with pytest.raises(RuntimeError, match="committed without a receipt"):
        ns["verify"]()


def test_topic_cleanup_preserves_preexisting_and_replaced_files_and_zero_metal(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT / "scripts"))
    import run_wave2_topics as topics
    import run_wave4_reserves as reserves

    monkeypatch.setattr(topics, "NativePipeClient", lambda _: None)
    owned = topics.Session(None, tmp_path, 1, tmp_path, "test")
    owned.work.mkdir()
    source = tmp_path / "source"
    source.write_bytes(b"input")
    preexisting = [owned.work / ("test-" + name) for name in
                   ("input.blk", "output.json", "strings.3ds", "direct-0.res")]
    for target in preexisting:
        target.write_bytes(b"existing")
    for action in [lambda: owned.stage(source, "input.blk"), lambda: owned.report(Action.INVENTORY, "output"),
                   lambda: owned.save_strings("strings")]:
        with pytest.raises(FileExistsError):
            action()
    monkeypatch.setattr(owned, "open", lambda *args: None)
    monkeypatch.setattr(owned, "report", lambda *args: {"surfaces": [MESH | {"closed": True}]})
    with pytest.raises(FileExistsError):
        reserves.native_totals(owned)
    assert not owned.staged
    created = owned.stage(source, "new.blk")
    replaced = owned.stage(source, "replacement.blk")
    source.replace(replaced)
    owned.cleanup()
    assert not created.exists() and replaced.read_bytes() == b"input"
    assert all(target.read_bytes() == b"existing" for target in preexisting)
    independent = {"volume_m3": 2, "ore_tonnes": 5, "metal_tonnes": 0}
    native = {"volume_m3": 3, "ore_tonnes": 5, "metal_tonnes": .003}
    assert reserves.reserve_residuals(native, independent) == {"volume_m3": .5, "ore_tonnes": 0, "metal_tonnes": .003}

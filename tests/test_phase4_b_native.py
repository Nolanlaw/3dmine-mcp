"""Offline workflow recovery, native input validation, and bridge compatibility."""

import json
from pathlib import Path
from struct import calcsize, pack
from types import SimpleNamespace

import numpy as np
import pytest

from dmine_agent import sdk
from dmine_agent.command_registry import CommandRegistry, RESTRICTED
from dmine_agent.executors import native_pipe_client as pipe, native_workspace as native
from dmine_agent.executors.ports import Dispatch, Route
from dmine_agent.executors.workflow_runtime import WorkflowRuntime


@pytest.fixture
def workspace(tmp_path):
    pool = SimpleNamespace(_slot=lambda name: SimpleNamespace(pid=123))
    with sdk.Workspace(tmp_path, executors=[SimpleNamespace(route=Route.L1, pool=pool)]) as ws:
        yield ws


def _step(index):
    return {"step": index, "inputs": {"中文": ["矿井⚒️", "北区", index + 0.01]}}


def _log(workspace):
    with WorkflowRuntime(workspace, workspace.root, "b", checkpoint_interval=2) as runtime:
        for i in range(6):
            runtime.record(_step(i))
    return runtime.log_path, runtime.snapshot_path


@pytest.mark.parametrize("keep_newline", [True, False])
def test_nul_padded_log_retains_all_steps_and_can_resume(workspace, keep_newline):
    log, snapshot = _log(workspace)
    original = log.read_bytes()
    damaged = (original if keep_newline else original[:-1]) + b"\0" * 3
    log.write_bytes(damaged)
    expected = [_step(i) for i in range(6)]
    assert WorkflowRuntime.recover_steps(log) == expected
    assert log.read_bytes() == damaged
    with WorkflowRuntime(workspace, workspace.root, "b") as resumed:
        assert resumed.steps == expected
        resumed.record(_step(99))
    assert log.read_bytes().startswith(original) and b"\0" not in log.read_bytes()
    assert WorkflowRuntime.recover_steps(log) == json.loads(snapshot.read_bytes()) == expected + [_step(99)]


@pytest.mark.parametrize("partial", [b'{"name":"\xe7\x9f', b'{"result":', b'{"name":"abc',
                                     b'{"number":1e-', b'{"flag":tr'])
def test_torn_tail_recovers_only_complete_prefix(workspace, partial):
    log, snapshot = _log(workspace)
    original = log.read_bytes()
    log.write_bytes(original + partial)
    assert WorkflowRuntime.recover_steps(log) == [_step(i) for i in range(6)]
    with WorkflowRuntime(workspace, workspace.root, "b") as resumed:
        resumed.record(_step(7))
    assert WorkflowRuntime.recover_steps(log) == json.loads(snapshot.read_bytes())
    assert len(resumed.steps) == 7 and log.read_bytes().startswith(original)


def test_conflicting_snapshot_and_corrupt_lines_preserve_evidence(workspace):
    log, snapshot = _log(workspace)
    original, saved = log.read_bytes(), snapshot.read_bytes()
    prefix = b"".join(original.splitlines(keepends=True)[:5])
    for damage in (prefix + b'{"step":', prefix + b'{"step":5}\0garbage',
                   prefix + b'{malformed}\n', b'{"x":\0}\n' + original):
        log.write_bytes(damage)
        with pytest.raises(ValueError):
            with WorkflowRuntime(workspace, workspace.root, "b"):
                pass
        assert snapshot.read_bytes() == saved and log.read_bytes() == damage


def test_record_owns_exact_json_value_across_checkpoints(workspace):
    with WorkflowRuntime(workspace, workspace.root, "b", checkpoint_interval=2) as runtime:
        step = _step(0)
        runtime.record(step)
        step["inputs"]["中文"][0] = "已改"
        runtime.record(_step(1))
        assert json.loads(runtime.snapshot_path.read_bytes()) == [_step(0), _step(1)]
        runtime.record(_step(2))
        step.clear()
    expected = [_step(i) for i in range(3)]
    with WorkflowRuntime(workspace, workspace.root, "b") as resumed:
        assert resumed.steps == runtime.steps == expected
    assert WorkflowRuntime.recover_steps(runtime.log_path) == json.loads(runtime.snapshot_path.read_bytes()) == expected


def test_workflow_keeps_large_integers_and_json_types(workspace):
    with WorkflowRuntime(workspace, workspace.root, "wide") as runtime:
        runtime.record({"tuple": (2 ** 90 + 3, 1e-7), "key": {7: True}})
    expected = [{"tuple": [2 ** 90 + 3, 1e-7], "key": {"7": True}}]
    assert runtime.steps == json.loads(runtime.snapshot_path.read_bytes()) == expected
    assert WorkflowRuntime.recover_steps(runtime.log_path) == expected


def test_phase_binds_client_rechecks_desktop_and_requires_new_pid(tmp_path, monkeypatch):
    from dmine_agent.executors._workflows.base import phase

    calls = []
    desktop = SimpleNamespace(name="owned", input_desktop_name=lambda: "interactive")

    def call(action, *args):
        calls.append((action, args))
        return SimpleNamespace(status=pipe.Status.OK, revision=7)

    slot = SimpleNamespace(desktop=desktop, pid=123, pipe=SimpleNamespace(call=call))
    pool = SimpleNamespace(_slot=lambda name: slot)
    executor = SimpleNamespace(route=Route.L1, pool=pool, execute=lambda req: {"ui_state": {}})
    monkeypatch.setattr(sdk.Workspace, "native", classmethod(
        lambda cls, root, *, shadow: cls(root, executors=[executor])))
    pids = []
    with phase(tmp_path, tmp_path, "read", pids) as runtime:
        assert isinstance(runtime.client, sdk.MineClient)
        runtime.await_ready()
    assert calls == [(pipe.Action.INSPECT, ()), (pipe.Action.PROBE, (7, ""))]
    assert pids == [123] and runtime.snapshot_path.is_file()
    with pytest.raises(ValueError, match="newly launched"):
        with phase(tmp_path, tmp_path, "again", pids):
            pytest.fail("reused PID was accepted")
    slot.pid = 456
    with pytest.raises(RuntimeError, match="input desktop"):
        with phase(tmp_path, tmp_path, "changed", pids):
            desktop.input_desktop_name = lambda: "changed"


def test_shared_workflow_verifies_work_copy_replays_and_detects_tampering(tmp_path, monkeypatch):
    from dmine_agent.executors import modeling
    from dmine_agent.executors._workflows import base

    monkeypatch.setattr(base, "PROJECT", tmp_path)
    monkeypatch.setattr(modeling, "MODELING", tmp_path / "modeling")
    calls = []

    def prepare(**kwargs):
        assert kwargs["bridge"] == sdk.NATIVE_BRIDGE
        calls.append(kwargs["instance"])
        return {"path": tmp_path}

    def recipe(shadow, raw, source, pids):
        assert shadow == tmp_path and source == raw / "input.3ds"
        assert source.read_bytes() == b"drawing"
        pids.extend([1, 2])
        return [source], {"drift": 0}

    monkeypatch.setattr(modeling, "prepare_shadow", prepare)
    monkeypatch.setattr(modeling, "_terrain", recipe)
    source = tmp_path / "source.3ds"
    source.write_bytes(b"drawing")
    request = Dispatch("Model", 0, "recipe", Route.L1, "workflow.dtm_contour@1", {"file_ref": source}, {})
    result = modeling.run_workflow(request, "offline")
    assert result["receipt"]["native_pids"] == [1, 2]
    assert result == modeling.run_workflow(request, "offline") and len(calls) == 1
    product = tmp_path / result["receipt"]["artifacts"][0]["path"]
    product.write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        modeling.run_workflow(request, "offline")
    source.write_bytes(b"new source")
    with pytest.raises(ValueError, match="another source"):
        modeling.run_workflow(request, "offline")
    monkeypatch.setattr(sdk.shutil, "copyfile", lambda src, dst: dst.write_bytes(b"mismatch"))
    with pytest.raises(ValueError, match="work copy"):
        modeling.run_workflow(request, "different")
    assert len(calls) == 1


def test_failed_recipe_retains_evidence_and_cannot_be_replayed(tmp_path, monkeypatch):
    from dmine_agent.executors import blasting_cad
    from dmine_agent.executors._workflows import base

    monkeypatch.setattr(base, "PROJECT", tmp_path)
    monkeypatch.setattr(blasting_cad, "BLASTING", tmp_path / "blasting")
    monkeypatch.setattr(blasting_cad, "prepare_shadow", lambda **kwargs: {"path": tmp_path})
    calls = []

    def fail(shadow, raw, pids, variant, staged):
        assert staged["design_ref"] == raw / "design.3dm" and variant == "open_pit"
        pids.append(123)
        calls.append(variant)
        raise RuntimeError("offline readback failure")

    monkeypatch.setattr(blasting_cad, "_run_variant", fail)
    source = tmp_path / "demo.3dm"
    source.write_bytes(b"demo")
    inputs = {"variant": "open_pit", "design_ref": source, "pit_ref": source}
    request = Dispatch("Failure", 0, "step", Route.L1, "workflow.blasting_cad@1", inputs, {})
    result = blasting_cad.run_workflow(request, "offline")
    assert result["blocked"] and result["code"] == "BLASTING_NOT_VERIFIED"
    failure = tmp_path / result["evidence"]
    assert json.loads(failure.read_bytes())["pid_history"] == [123]
    assert not (failure.parent / "result.json").exists()
    assert blasting_cad.run_workflow(request, "offline")["blocked"] and len(calls) == 1


VERTICES = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
FIELDS = dict(density_field="SG", category_field="type", ore_label="ore", grade_field="TFe")


def _payload(vertices, faces):
    return native._reserve_payload(FIELDS | {"solid_ref": {"vertices": vertices, "faces": faces}})


@pytest.mark.parametrize("entry", [native._pack_reserve_geometry, _payload])
@pytest.mark.parametrize("kind", ["face_bool", "vertex_bool", "list_complex", "infinite_imaginary",
                                  "bool_array", "object_array", "object_faces", "nested_bool"])
def test_geometry_rejects_lossy_coercions_before_conversion(entry, kind):
    vertices, faces = VERTICES.tolist(), FACES.tolist()
    if kind == "face_bool":
        faces[0][0] = False
    elif kind == "vertex_bool":
        vertices[1][0] = True
    elif kind == "list_complex":
        vertices[0][0] = complex(0, 1)
    elif kind == "infinite_imaginary":
        vertices = VERTICES.astype(complex) + complex(0, np.inf)
    elif kind == "bool_array":
        vertices = VERTICES.astype(bool)
    elif kind == "object_array":
        vertices = VERTICES.astype(object)
    elif kind == "object_faces":
        faces = FACES.astype(object)
    elif kind == "nested_bool":
        faces[0] = (np.bool_(False), 2, 1)
    with pytest.raises(ValueError, match="real|boolean"):
        entry(vertices, faces)


def test_facade_readers_are_resolved_at_call_time(monkeypatch, tmp_path):
    monkeypatch.setattr(native, "_pack_reserve_geometry", lambda *args: b"stub")
    assert _payload(VERTICES, FACES)[280:] == b"stub"
    report = tmp_path / "receipt.json"
    report.write_bytes(b"{}")
    monkeypatch.setattr(native, "is_link", lambda path: True)
    assert native._reserve_receipt(report) is None
    monkeypatch.setattr(native, "_reserve_receipt", lambda path: "read")
    monkeypatch.setattr(native, "_export_receipt", lambda path: "export")
    assert native._READ_ARTIFACT[pipe.Action.DIRECT_RESERVES](report) == "read"
    assert native._READ_ARTIFACT[pipe.Action.SAVE_ACTIVE](report) == "export"


def test_dispatch_resolves_patched_payload_and_json_before_slot(monkeypatch):
    events = []
    monkeypatch.setattr(native, "_reserve_payload", lambda inputs: events.append("reserve") or b"payload")

    def encode(value):
        events.append("json")
        raise RuntimeError("stop before slot")

    monkeypatch.setattr(native, "_json", encode)
    request = Dispatch("Offline", 0, "receipt", Route.L1, "bridge.block_reserves@1",
                       FIELDS | {"solid_ref": {}, "ui_tree_revision": 1}, {})
    with pytest.raises(RuntimeError, match="before slot"):
        native.NativePipeExecutor(None, "offline")._run(None, request, pipe.Action.DIRECT_RESERVES)
    assert events == ["reserve", "json"]


def test_bridge_source_and_wire_contract():
    root = Path(__file__).resolve().parents[1] / "native/Module_99_AgentBridge"
    source = (root / "bridge.cpp").read_text(encoding="utf-8")
    job = source.split("struct Job {")[1].split("};")[0]
    assert "const bool draft_dispatch;" in job and "input.action == RunDraftCommand" in source
    assert "draft_dispatch =" not in source
    assert source.index("void complete(") < source.index("void release(")
    complete = source.split("void complete(")[1].split("void release(")[0]
    assert "job->draft_dispatch" in complete and "job->output.flags |= 4u" in complete
    for token in ("complete(active_job, Modal)", "complete(job, result, flags)",
                  "length >= ARRAYSIZE(work_path)", "WC_ERR_INVALID_CHARS", "MultiByteToWideChar"):
        assert token in source
    assert (pipe._REQUEST.size, pipe._REPLY.size, calcsize("<IIIid64s64s64s64s")) == (80, 544, 280)
    header = pack("<IIIid64s64s64s64s", 0x31535244, 4, 4, 0, 2.7, b"SG", b"type", b"ore", b"TFe")
    geometry = VERTICES.astype("<f8").tobytes() + b"".join(pack("<4i", 3, *face) for face in FACES)
    assert _payload(VERTICES, FACES) == header + geometry


def test_all_37_restricted_commands_stop_at_both_policy_gates():
    executor = native.NativePipeExecutor(None, "offline")
    keys = [key for key, restricted in CommandRegistry().commands.items() if restricted]
    assert len(keys) == 37
    for key in keys:
        for action, op, extra in (
            (pipe.Action.RUN_COMMAND, "bridge.command@1", {}),
            (pipe.Action.RUN_DRAFT_COMMAND, "native.blasting_cad@1", {"draft_for_human_signoff": False}),
        ):
            inputs = {"command": key, "ui_tree_revision": 1} | extra
            request = Dispatch("Offline", 0, "deny", Route.L1, op, inputs, {})
            assert executor._run(None, request, action) == {"blocked": True, "code": RESTRICTED, "command": key}

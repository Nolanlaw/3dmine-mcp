"""Observe and act on a single revision of an owned native desktop."""

import json
from pathlib import Path
import shutil
from time import monotonic, sleep
from uuid import uuid4

from ...baseline import sha256
from ...camel_ir import valid_ui_action
from ...digital_twin import UiConflict
from ...ledger import WriteConflict
from .. import _native
from ..native_pipe_client import Action
from ..ports import Dispatch, Route
from ..private_desktop import runtime_environment
from . import receipts
from .receipts import _commit, _failed_dispatch, replay_or_pending


def _parameter_hash(parameters, action):
    parameter_hash = None
    if parameters is not None:
        if (not isinstance(parameters, Path) or parameters.suffix.lower() != ".opt" or _native.is_link(parameters)
                or action["verb"] not in {"set_text", "set_value"} or action.get("text") != ""):
            raise ValueError("a registered OPT file can only populate an empty text control")
        parameter_hash = sha256(parameters)
    return parameter_hash


def _stage_parameters(slot, token, parameters, parameter_hash, wire):
    if parameters is not None:
        target = slot.work / (token + ".opt")
        with target.open("xb") as destination, parameters.open("rb") as source:
            shutil.copyfileobj(source, destination)
        if sha256(target) != parameter_hash:
            raise WriteConflict("parameter file changed during staging")
        wire["text"] = str(target)


def _readback(receipt, wire, state, after):
    if receipt["consumedRevision"] != wire["revision"]:
        raise ValueError("wrong revision in UI action readback")
    expected = wire["expected"]
    previous_modals = {item["hwnd"]: item["title"] for item in wire["modals"]}
    current_modals = {item["hwnd"]: item["title"] for item in receipt["modals"]}
    transitions = len(previous_modals.keys() ^ current_modals.keys())
    code = receipt["status"]
    modal_identity_ok = (all(previous_modals[hwnd] == current_modals[hwnd]
                             for hwnd in previous_modals.keys() & current_modals.keys()) and
                         (after.window in current_modals if after.modal else not current_modals))
    if (after.revision != state["native_revision"] + transitions or not modal_identity_ok) and code == "OK":
        code = "MODAL_INTERCEPTED"
    if (expected == "closed" and wire["modal"] in current_modals or
            expected == "modal" and after.title != wire["nextModal"]):
        if code == "OK":
            code = "POSTCONDITION_FAILED"
    return code


class UiaExecutor:
    route = Route.L3

    def __init__(self, native):
        self.native = native
        self.workspace = native.workspace
        if native.pool.probe is None:
            raise ValueError("UIA executor requires the workspace probe")
        self._observation = None

    def invalidate_connection(self):
        self._observation = None
        self.native.invalidate_connection()

    def compensate_session(self, session_id):
        self._observation = None
        return self.native.compensate_session(session_id)

    def _probe(self, slot, action=None):
        pool = self.native.pool
        output = slot.work / f"uia-{uuid4().hex}.json"
        desktop = slot.desktop
        name = desktop.name.rsplit("\\", 1)[-1]
        args = (slot.pid, name, output)
        if action is not None:
            args += ("--act", receipts.encode(action).decode())
        process = desktop.launch(pool.probe, args, cwd=slot.work, env=runtime_environment(slot.shadow))
        try:
            deadline = monotonic() + 15
            exit_code = desktop.poll(process)
            while exit_code is None and monotonic() < deadline:
                sleep(.05)
                exit_code = desktop.poll(process)
            if exit_code != 0:
                raise OSError(f"private UIA probe did not complete: {exit_code}")
            data = json.loads(output.read_bytes())
        finally:
            desktop.stop(process)
            output.unlink(missing_ok=True)
        schema = "dmine-uia/v1" if action is None else "dmine-uia-action/v1"
        if (data["schema"], data["processId"], data["desktop"]) != (schema, slot.pid, name):
            raise ValueError("UIA probe returned a different desktop or process identity")
        return data

    def _observe(self, slot):
        before = slot.observe()
        tree = self._probe(slot)
        after = slot.pipe.call(Action.INSPECT)
        modal_visible = {"hwnd": after.window, "title": after.title} in tree["modals"]
        if after.revision != before["native_revision"] or bool(tree["modals"]) != after.modal or (
                after.modal and not modal_visible):
            self._observation = None
            state = slot.twin.update(slot.session_id, after)
            return {"blocked": True, "code": "MODAL_INTERCEPTED" if after.modal else "STALE_UI_REVISION",
                    "ui_state": state}
        state = slot.twin.update(slot.session_id, after, rows=tree["rows"])
        self._observation = (state, tree)
        return {"ui_state": state, "tree": tree}

    def _target(self, state, action, revision):
        observed, tree = self._observation or ({}, {})
        if state != observed or revision != observed.get("ui_tree_revision"):
            return None, {"blocked": True, "code": "STALE_UI_REVISION", "ui_state": state}
        modals = tree["modals"]
        modal = state["window"] if state["modal_title"] is not None else None
        if ((modal is None and modals) or
                (modal is not None and {"hwnd": modal, "title": state["modal_title"]} not in modals) or
                action.get("modal") != state["modal_title"]):
            return None, {"blocked": True, "code": "MODAL_INTERCEPTED", "ui_state": state}
        matches = [row for row in tree["rows"] if all(row[key] == value for key, value in action["selector"].items())]
        if len(matches) != 1:
            return None, {"blocked": True, "code": "TARGET_AMBIGUOUS" if matches else "TARGET_MISSING", "ui_state": state}
        target = matches[0]
        if modal is not None and target["root"] != modal:
            return None, {"blocked": True, "code": "MODAL_INTERCEPTED", "ui_state": state}
        expected = action.get("expected", "target")
        if expected == "closed" and modal is None:
            raise ValueError("closed postcondition requires an observed modal")
        wire = {key: target[key] for key in ("source", "hwnd", "root", "path", "windowClass", "role", "name")}
        wire.update(revision=revision, modal=modal or 0, modalTitle=state["modal_title"], modals=modals, verb=action["verb"],
                    text=action.get("text"), index=action.get("index", 0), key=action.get("key"),
                    expected=expected, nextModal=action.get("next_modal"))
        return wire, None

    def _act(self, slot, request):
        action = request.inputs["action"]
        if not valid_ui_action(action):
            raise ValueError("invalid UI action")
        action_id = f"{request.operation_id}/{request.node_id}"
        revision = request.inputs["ui_tree_revision"]
        parameters = request.inputs.get("parameter_ref")
        parameter_hash = _parameter_hash(parameters, action)
        payload = receipts.encode({"action": "ui.act@1", "input": action, "ui_tree_revision": revision,
                                   "asset_generation": request.expected_generation, "parameter_sha256": parameter_hash})
        prior = replay_or_pending(slot, action_id, payload)
        if prior is not None:
            return self.native._result(slot, prior)

        state = slot.observe()
        wire, refusal = self._target(state, action, revision)
        if refusal is not None:
            return refusal
        try:
            slot.twin.consume(revision, modal_window=wire["modal"] or None, require_tree=True)
        except UiConflict as exc:
            return {"blocked": True, "code": exc.code, "ui_state": exc.state}
        self._observation = None
        token = uuid4().hex
        _, inserted = slot.ledger.reserve(action_id, slot.ledger.publisher.current().generation, payload,
                                          session_id=slot.session_id, token=token)
        if not inserted:
            return self.native._result(slot, slot.ledger.status(action_id))
        try:
            _stage_parameters(slot, token, parameters, parameter_hash, wire)
            row = slot.ledger.mark_side_effect_possible(action_id)
            receipt = self._probe(slot, wire)["action"]
            after = slot.pipe.call(Action.INSPECT)
            after_state = slot.twin.update(slot.session_id, after, force_revision=True)
            code = _readback(receipt, wire, state, after)
            result = {"ui_state": after_state, "action": receipt | {"status": code}}
            if code != "OK":
                return result | _failed_dispatch(slot, action_id, after_state) | {"code": code}
            _commit(slot, row, result)
        except Exception:
            return _failed_dispatch(slot, action_id, state)
        return self.native._result(slot, slot.ledger.status(action_id), replayed=False)

    def execute(self, request: Dispatch):
        if request.route != self.route:
            raise PermissionError("UI executor received a different route")
        pool = self.native.pool
        with pool.lock:
            slot = pool._slot(self.workspace)
            if request.operation in {"uia.snapshot@1", "ui.observe@1"} and not request.inputs:
                return self._observe(slot)
            if (request.operation == "ui.act@1" and
                    {"ui_tree_revision", "action"} <= request.inputs.keys() <= {"ui_tree_revision", "action", "parameter_ref"}):
                return self._act(slot, request)
            raise ValueError("unregistered UIA operation")

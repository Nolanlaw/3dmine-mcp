"""Fence, stage and dispatch one native operation under the owning pool lock."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from uuid import uuid4

from ...baseline import sha256
from ...camel_ir import BLASTING_CAD, MODELING_INPUTS
from ...cas import verify_artifact
from ...command_registry import CommandRegistry, ENGINEERING_SIGNOFF, RESTRICTED
from ...digital_twin import UiConflict
from ...ledger import WriteConflict
from .. import _native
from ..native_pipe_client import Action, Status
from ..ports import Dispatch, Route
from . import receipts
from .receipts import (_ARTIFACT_SUFFIX, _READ_ARTIFACT, _artifact_paths, _commit,
                       _dispatch_artifact, _export_pair, _failed_dispatch, replay_or_pending)
from .reserve_abi import _reserve_payload

_NATIVE_ACTIONS = {
    "bridge.open@1": Action.OPEN, "bridge.zoom_back@1": Action.ZOOM_BACK,
    "bridge.fit_world@1": Action.FIT_WORLD, "bridge.capture@1": Action.CAPTURE,
    "bridge.solid_geometry@1": Action.SOLID_GEOMETRY,
    "bridge.command@1": Action.RUN_COMMAND, "bridge.export@1": Action.SAVE_ACTIVE,
    "bridge.inventory@1": Action.INVENTORY,
    "bridge.block_reserves@1": Action.DIRECT_RESERVES,
    "native.blasting_cad@1": Action.RUN_DRAFT_COMMAND,
}
_OPEN_SUFFIXES = {".3dm", ".3ds", ".dxf", ".blk"}
_COMMANDS = {Action.RUN_COMMAND, Action.RUN_DRAFT_COMMAND}
_EXTRA = {
    Action.OPEN: {"file_ref"},
    Action.RUN_COMMAND: {"command"},
    Action.SAVE_ACTIVE: {"filename"},
    Action.RUN_DRAFT_COMMAND: {"command", "draft_for_human_signoff"},
    Action.DIRECT_RESERVES: {"solid_ref", "density_field", "category_field", "ore_label", "grade_field"},
}


def _validate_inputs(action, inputs):
    required = {"ui_tree_revision"} | _EXTRA.get(action, set())
    optional = {"profile", "modal"} if action in _COMMANDS else set()
    if action == Action.DIRECT_RESERVES:
        optional = {"grade_unit", "block_model_ref"}
    if not required <= inputs.keys() <= required | optional:
        raise ValueError("incorrect native action inputs")


@dataclass(frozen=True)
class _Inputs:
    identity: dict
    source: Path | None
    reserves: bytes | None


def _resolve(request, action, operation_id, command):
    prefix = hashlib.sha256(operation_id.encode()).hexdigest()[:40]
    file = None
    leaf = ""
    identity = None
    reserves = None
    model_digest = None
    if action == Action.OPEN:
        file = request.inputs["file_ref"]
        if not isinstance(file, Path) or file.suffix.lower() not in _OPEN_SUFFIXES or _native.is_link(file):
            raise ValueError("OpenFile requires a physical 3DM, 3DS, DXF or BLK asset")
        leaf = prefix + file.suffix.lower()
        identity = sha256(file)
    elif action in _ARTIFACT_SUFFIX:
        leaf = prefix + _ARTIFACT_SUFFIX[action]
        if action == Action.DIRECT_RESERVES:
            reserves = _reserve_payload(request.inputs)
            identity = hashlib.sha256(reserves).hexdigest()
            model = request.inputs.get("block_model_ref")
            if model is not None:
                if not isinstance(model, Path) or model.suffix.lower() != ".blk" or _native.is_link(model):
                    raise ValueError("block_model_ref requires a physical .blk asset")
                model_digest = sha256(model)
    elif action in _COMMANDS:
        leaf = command
    elif action == Action.SAVE_ACTIVE:
        leaf = request.inputs["filename"]
        if (not re.fullmatch(r"[A-Za-z0-9_-]{1,48}\.(?:3dm|3ds|blk|dxf)", leaf)
                or Path(leaf).is_reserved()):
            raise ValueError("unsafe native export filename")
    inputs = {"action": int(action), "file": leaf, "input_sha256": identity,
              "asset_generation": request.expected_generation,
              "ui_tree_revision": request.inputs["ui_tree_revision"]}
    if action in _COMMANDS:
        inputs["expected_modal"] = request.inputs.get("modal")
    if model_digest:
        inputs["block_model_sha256"] = model_digest
    return _Inputs(inputs, file, reserves)


@dataclass(frozen=True)
class _Staging:
    token: str
    staged: Path | None
    target: Path | None
    leaf: str

    def copy_inputs(self, work, resolved):
        if resolved.reserves is not None:
            with self.staged.with_suffix(".res").open("xb") as stream:
                stream.write(resolved.reserves)
            if model := resolved.identity.get("block_model_sha256"):
                with self.staged.with_suffix(".model").open("xb") as stream:
                    stream.write(model.encode("ascii"))
        if resolved.source is not None:
            with resolved.source.open("rb") as source, (work / self.leaf).open("xb") as stream:
                shutil.copyfileobj(source, stream)
            verify_artifact(work / self.leaf, resolved.identity["input_sha256"])


def _staging(work, resolved):
    inputs = resolved.identity
    token = uuid4().hex
    staged, target = _artifact_paths(work, inputs, token)
    leaf = inputs["file"]
    if staged:
        paths = [staged]
        if inputs["action"] == Action.SAVE_ACTIVE:
            paths = [*_export_pair(staged), *_export_pair(target)]
        elif inputs.get("block_model_sha256"):
            paths.append(staged.with_name(staged.name + ".verified"))
        if any(os.path.lexists(path) for path in paths):
            raise FileExistsError("native output already exists")
        leaf = staged.name
    elif resolved.source is not None:
        leaf = token + resolved.source.suffix.lower()
    return _Staging(token, staged, target, leaf)


def _reserve(slot, operation_id, payload, staging):
    return slot.ledger.reserve(operation_id, slot.ledger.publisher.current().generation, payload,
                               session_id=slot.session_id, token=staging.token,
                               staged_path=str(staging.staged) if staging.staged else None,
                               expected_path=str(staging.target) if staging.target else None)


def _reply_result(slot, operation_id, inputs, reply, state):
    action, leaf = inputs["action"], inputs["file"]
    expected_modal = inputs.get("expected_modal")
    if reply.status in {Status.INVALID, Status.BUSY, Status.STALE_UI_REVISION,
                        Status.UNSUPPORTED, Status.POLICY_RESTRICTED_DISCOVERY_ONLY}:
        slot.ledger.confirm_no_effect(operation_id)
        return {"blocked": True, "code": reply.status.name, "operation_id": operation_id,
                "state": "ABORTED", "reconciliation_outcome": "NO_EFFECT_CONFIRMED", "ui_state": state}
    if action == Action.RUN_DRAFT_COMMAND and not reply.draft:
        # Fail closed: a bridge that does not confirm the draft bit on
        # its own snapshot has not acknowledged the sign-off gate.
        return _failed_dispatch(slot, operation_id, state)
    confirmed_modal = (action == Action.RUN_COMMAND and expected_modal is not None and
                       reply.status == Status.MODAL_INTERCEPTED and reply.title == expected_modal)
    draft_observed = (action == Action.RUN_DRAFT_COMMAND and
                      reply.status in {Status.OK, Status.MODAL_INTERCEPTED} and
                      (expected_modal is None or
                       (reply.status == Status.MODAL_INTERCEPTED and reply.title == expected_modal)))
    if reply.status != Status.OK and not confirmed_modal and not draft_observed:
        return _failed_dispatch(slot, operation_id, state) | {"code": reply.status.name}
    result = {"ui_state": state}
    if action == Action.RUN_COMMAND:
        result["command"] = {"key": leaf, "status": reply.status.name}
        if expected_modal is not None and not confirmed_modal:
            return result | _failed_dispatch(slot, operation_id, state) | {"code": "EXPECTED_MODAL_MISSING"}
    elif action == Action.RUN_DRAFT_COMMAND:
        if expected_modal is not None and not draft_observed:
            return result | _failed_dispatch(slot, operation_id, state) | {"code": "EXPECTED_MODAL_MISSING"}
        result["command"] = {"key": leaf, "status": reply.status.name,
                             "draft_bridge_flag": bool(reply.draft),
                             "observed_modal": reply.title if reply.modal else None}
        result["engineering_signoff"] = dict(ENGINEERING_SIGNOFF)
    return result


class NativePipeExecutor:
    route = Route.L1

    def __init__(self, pool, workspace):
        self.pool = pool
        self.workspace = workspace
        self._commands = None

    @staticmethod
    def _result(slot, row, *, replayed=True):
        state = row["state"]
        result = {"operation_id": row["operation_id"], "state": state}
        if state == "COMMITTED":
            data = slot.ledger.native_receipt(row["operation_id"])
            if data is None:
                raise WriteConflict("committed native dispatch lacks a durable receipt")
            receipt = json.loads(data)
            if "artifact" in receipt and not row.get("dispatch"):
                artifact = receipt["artifact"]
                verify_artifact(Path(artifact["path"]), artifact["sha256"])
            if replayed:
                receipt.update(replayed=True, live_ui_state=False)
                if "artifact" in receipt:
                    receipt.pop("ui_state", None)
            return result | receipt
        return result | {"blocked": True, "code": "RECONCILE_REQUIRED" if state != "ABORTED" else "ABORTED"}

    def _command(self, action, inputs):
        if self._commands is None:
            self._commands = CommandRegistry()
        key = self._commands.resolve(inputs["command"], inputs.get("profile"))
        restricted = self._commands.commands[key]
        if action == Action.RUN_DRAFT_COMMAND and not restricted:
            return key, "NOT_A_BLASTING_DRAFT_COMMAND"
        if restricted and (action == Action.RUN_COMMAND or inputs["draft_for_human_signoff"] is not True):
            return key, RESTRICTED
        return key, None

    def _run(self, slot, request, action):
        _validate_inputs(action, request.inputs)
        command = None
        if action in _COMMANDS:
            command, denial = self._command(action, request.inputs)
            if denial:
                return {"blocked": True, "code": denial, "command": command}

        operation_id = f"{request.operation_id}/{request.node_id}"
        resolved = _resolve(request, action, operation_id, command)
        payload = receipts.encode(resolved.identity)
        prior = replay_or_pending(slot, operation_id, payload)
        if prior is not None:
            return self._result(slot, prior)

        staging = _staging(slot.work, resolved)
        state = slot.observe()
        try:
            native_revision = slot.twin.consume(request.inputs["ui_tree_revision"])
        except UiConflict as exc:
            return {"blocked": True, "code": exc.code, "ui_state": exc.state}
        row, inserted = _reserve(slot, operation_id, payload, staging)
        if not inserted:
            return self._result(slot, row)
        try:
            staging.copy_inputs(slot.work, resolved)
            row = slot.ledger.mark_side_effect_possible(operation_id)
            reply = slot.pipe.call(action, native_revision, staging.leaf)
            state = slot.twin.update(slot.session_id, reply)
            result = _reply_result(slot, operation_id, resolved.identity, reply, state)
            if result.get("blocked"):
                return result
            if action in _READ_ARTIFACT:
                result["artifact"] = _dispatch_artifact(slot, row, resolved.identity)
            _commit(slot, row, result)
        except Exception:
            return _failed_dispatch(slot, operation_id, state)
        return self._result(slot, slot.ledger.status(operation_id), replayed=False)

    def execute(self, request: Dispatch):
        if request.route != self.route:
            raise PermissionError("native executor received a different route")
        with self.pool.lock:
            if request.operation in MODELING_INPUTS:
                from ..modeling import run_workflow

                return run_workflow(request, self.workspace)
            if request.operation in BLASTING_CAD:
                from ..blasting_cad import run_workflow

                return run_workflow(request, self.workspace)
            slot = self.pool._slot(self.workspace)
            if request.operation == "bridge.inspect@1" and not request.inputs:
                try:
                    return {"ui_state": slot.observe()}
                except WriteConflict:
                    return self._result(slot, slot.ledger.pending())
            if request.operation == "bridge.observe_outcome@1" and set(request.inputs) == {"dispatch_id"}:
                return self.observe_outcome(request.inputs["dispatch_id"])
            try:
                action = _NATIVE_ACTIONS[request.operation]
            except KeyError as exc:
                raise ValueError("unregistered native operation") from exc
            return self._run(slot, request, action)

    def observe_outcome(self, operation_id):
        with self.pool.lock:
            slot = self.pool._slot(self.workspace)
            row = slot.ledger.status(operation_id)
            if row["state"] in {"DISPATCHING", "OUTCOME_UNKNOWN"}:
                if row["dispatch"] and not row["effect_uncertain"] and row["state"] == "DISPATCHING":
                    return self._result(slot, slot.ledger.reconcile(operation_id))
                slot.ledger.mark_unknown(operation_id)
                slot.stop()
                if not row["dispatch"]:
                    return self._result(slot, slot.ledger.status(operation_id))
                try:
                    if slot.ledger.native_receipt(operation_id) is not None:
                        slot.ledger.publish_native(operation_id)
                    else:
                        payload = json.loads(slot.ledger.store.get(row["digest"]))
                        if payload["action"] in _READ_ARTIFACT:
                            artifact = _dispatch_artifact(slot, row, payload)
                            _commit(slot, row, {"artifact": artifact})
                except (OSError, ValueError, TypeError, LookupError, WriteConflict):
                    # Never substitute the user-facing filename for lost staging evidence.
                    return self._result(slot, slot.ledger.status(operation_id))
                row = slot.ledger.status(operation_id)
            return self._result(slot, row)

    def fence_session(self, session_id):
        with self.pool.lock:
            slot = self.pool._slot(self.workspace)
            if not session_id or session_id != slot.session_id:
                raise ValueError("session does not belong to this native executor")
            slot.stop()

    def invalidate_connection(self):
        with self.pool.lock:
            self.pool._slot(self.workspace).stop()

    def compensate_session(self, session_id):
        """Fence an owned desktop without rewriting its durable operation history."""
        with self.pool.lock:
            slot = self.pool._slot(self.workspace)
            if slot.session_id != session_id:
                return "SESSION_ALREADY_RETIRED"
            slot.stop()
            return "SESSION_RETIRED"

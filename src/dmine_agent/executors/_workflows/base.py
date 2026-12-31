"""Bind an isolated workspace, verify source copies, and publish a reusable receipt."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Callable

from ..._sdk.client import MineClient
from ..._sdk.operations import NATIVE_BRIDGE
from ...baseline import PROJECT, is_link, sha256
from ...interchange import json_bytes
from ...ledger import file_lock
from ..workflow_runtime import WorkflowRuntime, write


def artifact_record(path):
    return {"path": path.relative_to(PROJECT).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size}


@contextmanager
def phase(shadow, raw, tag, pids, *, drawing=None):
    with MineClient.workspace_type.native(raw, shadow=shadow) as workspace:
        with WorkflowRuntime(workspace, raw, tag) as run:
            if drawing is None:
                run.inspect()
            else:
                run.open(drawing)
            if run.slot.pid in pids:
                raise ValueError("native readback requires a newly launched process")
            pids.append(run.slot.pid)
            active = run.slot.desktop.input_desktop_name()
            detail = {"tag": tag} if drawing is None else {"opened": drawing}
            run.record({"pid": run.slot.pid, "desktop": run.slot.desktop.name, **detail})
            try:
                yield run
            finally:
                desktop = run.slot.desktop
                if desktop is None and drawing is not None:
                    raise RuntimeError("native workflow could not verify the input desktop")
                if desktop is not None and desktop.input_desktop_name() != active:
                    label = "blasting" if drawing is None else "native"
                    raise RuntimeError(f"{label} workflow could not verify the input desktop")


def _stage(raw, copies, kind):
    staged = {}
    for port, (source, leaf, digest) in copies.items():
        target = raw / leaf
        if target.parent != raw:
            raise ValueError("workflow input must be a direct child of the work directory")
        shutil.copyfile(source, target)
        if sha256(target) != digest:
            label = "blasting work copy" if kind == "blasting" else "work copy"
            raise ValueError(f"registered source changed while making its {label}")
        staged[port] = target
    return staged


@dataclass(frozen=True)
class Workflow:
    root: Path
    kind: str
    instance: str
    prepare: Callable

    def _blocked(self, path):
        return {"blocked": True, "code": self.kind.upper() + "_NOT_VERIFIED",
                "evidence": path.relative_to(PROJECT).as_posix()}

    def _reuse(self, raw, done, inputs):
        if is_link(raw) or not done.is_file() or is_link(done):
            return self._blocked(raw)
        result = json.loads(done.read_bytes())
        if result["inputs"] != inputs:
            raise ValueError(f"{self.kind} operation ID is already associated with another source")
        for artifact in result["artifacts"]:
            path = PROJECT / artifact["path"]
            if path.parent != raw or is_link(path) or artifact_record(path) != artifact:
                label = "blasting" if self.kind == "blasting" else "workflow"
                raise ValueError(f"native {label} artifact changed since verification")
        return {"receipt": result}

    def run(self, request, workspace, inputs, copies, recipe):
        scope = [workspace, request.operation_id, request.node_id]
        key = hashlib.sha256(json_bytes(scope)).hexdigest()[:24]
        raw = self.root / key
        done = raw / "result.json"
        with file_lock(self.root / f"{key}.lock"):
            if raw.exists():
                return self._reuse(raw, done, inputs)
            raw.mkdir(parents=True)
            staged = _stage(raw, copies, self.kind)
            shadow = Path(self.prepare(instance=f"{self.instance}-{key}", bridge=NATIVE_BRIDGE,
                                       enable_py27=True, graphics_device=0)["path"])
            pids = []
            try:
                result = {"inputs": inputs, **recipe(shadow, raw, staged, pids)}
            except (OSError, RuntimeError, ValueError) as exc:
                failure = raw / "failure.json"
                write(failure, {"inputs": inputs, "pid_history": pids, "type": type(exc).__name__, "error": str(exc)})
                return self._blocked(failure)
            write(done, result)
            return {"receipt": result}

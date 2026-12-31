"""Exclusive native leases, private desktops and owned process lifetimes."""

from contextlib import ExitStack
from pathlib import Path
import re
from threading import RLock
from uuid import uuid4

from ...baseline import LEGACY_SHADOW_CACHE, PROJECT, PY27_HOME, SHADOW_CACHE
from ...digital_twin import DigitalTwin
from ...ledger import OperationLedger, WriteConflict, file_lock
from .. import _native
from ..native_pipe_client import Action, NativePipeClient, Status
from ..private_desktop import PrivateDesktop, runtime_environment
from .pipe_runner import NativePipeExecutor

_WORKSPACE_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,95}")


class _WorkspaceSlot:
    def __init__(self, shadow, lifetime):
        self.shadow = shadow
        self.binary = shadow / "bin/nt_x64"
        self.work = shadow / "work"
        self.state = self.work / ".agent"
        if _native.is_link(self.state):
            raise ValueError("native control files must be physically inside the workspace shadow")
        lifetime.enter_context(file_lock(self.state / "runtime.lock"))
        self.ledger = OperationLedger(self.state)
        self.twin = DigitalTwin(self.state / "ui_revision")
        self.session_id = self.desktop = self.pipe = None
        self.pid = None

    def start(self):
        if self.desktop is not None and self.desktop.poll(self.pid) is None:
            return
        self.stop()
        with ExitStack() as cleanup:
            desktop = cleanup.enter_context(PrivateDesktop())
            pid = desktop.launch(self.binary / "VisualMine.exe", cwd=self.binary,
                                 env=runtime_environment(self.shadow, PY27_HOME))
            pipe = NativePipeClient(pid)
            try:
                reply = pipe.call(Action.INSPECT)
            except OSError as exc:
                windows = [w["title"] for w in desktop.windows(pid) if w["visible"] and w["title"]]
                raise OSError(f"bridge startup failed (process exit {desktop.poll(pid)}, windows {windows})") from exc
            if reply.status != Status.OK:
                raise OSError(f"bridge startup returned {reply.status.name}")
            self.desktop, self.pipe, self.pid = desktop, pipe, pid
            self.session_id = uuid4().hex
            cleanup.pop_all()

    def stop(self):
        if self.desktop is not None:
            self.desktop.close()
            self.desktop = self.pipe = self.pid = self.session_id = None

    def observe(self):
        pending = self.ledger.pending()
        if pending is not None and (self.desktop is None or self.desktop.poll(self.pid) is not None):
            raise WriteConflict("retired native session requires outcome reconciliation")
        self.start()
        return self.twin.update(self.session_id, self.pipe.call(Action.INSPECT))


class NativeProcessPool:
    def __init__(self, shadows, *, probe=None):
        self._roots = {}
        for name, given in shadows.items():
            path = Path(given)
            root = path.resolve(strict=True)
            if (not _WORKSPACE_ID.fullmatch(name) or root.parent not in {LEGACY_SHADOW_CACHE, SHADOW_CACHE}
                    or "-runtime-" not in root.name or
                    _native.is_link(path) or root in self._roots.values()):
                raise ValueError("each workspace requires a different physical prepared shadow")
            required = ("bin", "bin/nt_x64", "common", "common/config", "work", "bin/nt_x64/VisualMine.exe",
                        "bin/nt_x64/Module_99_AgentBridge.dll")
            for relative in required:
                component = root / relative
                if _native.is_link(component):
                    raise ValueError("shadow runtime includes a reparse point")
                if not component.exists():
                    raise FileNotFoundError(component)
            self._roots[name] = root
        self.probe = None if probe is None else Path(probe).resolve(strict=True)
        if self.probe is not None and (not self.probe.is_relative_to(PROJECT) or
                                       self.probe.name != "DmineUiaProbe.exe" or _native.is_link(Path(probe))):
            raise ValueError("expected the workspace UIA probe executable")
        self.lock = RLock()
        self._leases = ExitStack()
        self._slots = {}
        self._closed = False

    def _slot(self, workspace):
        if self._closed:
            raise RuntimeError("native process pool is closed")
        if workspace not in self._slots:
            with ExitStack() as lease:
                slot = _WorkspaceSlot(self._roots[workspace], lease)
                self._leases.enter_context(lease.pop_all())
                self._leases.callback(slot.stop)
            self._slots[workspace] = slot
        return self._slots[workspace]

    def executor(self, workspace):
        if workspace not in self._roots:
            raise KeyError(workspace)
        return NativePipeExecutor(self, workspace)

    def close(self):
        with self.lock:
            self._closed = True
            self._leases.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

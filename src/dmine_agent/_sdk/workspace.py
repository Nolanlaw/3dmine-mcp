"""Workspace ownership, generation fencing, and registered asset snapshots."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import RLock
from types import MappingProxyType

from ..baseline import is_link, sha256
from ..camel_ir import CapabilityAuthority, DataBinding, compile_plan
from ..catalog_fts import Catalog
from ..executors.ports import Route
from ..observability import CircuitBreaker, TraceBuffer
from .cache import PlanCache
from .client import MineClient
from .dag import PlanRunner
from .headless import _HeadlessExecutor
from .operations import (ASSET_NAME, DEFAULT_CATALOG, DEFAULT_DIRECTORY, DRAWING_NAME, NATIVE_BRIDGE,
                         NATIVE_PROBE, OPERATIONS, SUFFIXES)


@dataclass(frozen=True)
class _Asset:
    path: Path
    binding: DataBinding


def _directory(root):
    root = Path(root).resolve()
    if root.exists() and not root.is_dir():
        raise NotADirectoryError(root)
    return root


class Workspace(PlanRunner, PlanCache):
    def __init__(self, root: Path = DEFAULT_DIRECTORY, *, name="local", catalog: Path = DEFAULT_CATALOG,
                 executors=(), trace_buffer=None, cache_max_entries: int = 128,
                 cache_max_bytes: int = 64 * 1024 * 1024):
        if any(type(limit) is not int or limit < 0 for limit in (cache_max_entries, cache_max_bytes)):
            raise ValueError("cache limits must be nonnegative integers")
        self.root = _directory(root)
        self.name = name
        self.catalog = Catalog(catalog)
        self._generation = 0
        self._assets = {}
        self._listed = {}  # size and time of every file taken from the folder
        self._list_native = None  # set once the folder has been read
        self._executors = {Route.L0: _HeadlessExecutor()}
        for executor in executors:
            if executor.route in self._executors or not isinstance(executor.route, Route):
                raise ValueError("workspace routes require one executor per route")
            if getattr(executor, "workspace", self.name) != self.name:
                raise ValueError("executor belongs to a different workspace")
            self._executors[executor.route] = executor
        self.operations = MappingProxyType({name: spec for name, spec in OPERATIONS.items()
                                            if spec.route in self._executors})
        self._authority = CapabilityAuthority(self.operations)
        self._lock = RLock()
        self._native_lock = RLock()
        self._cache_lock = RLock()
        self._cache = OrderedDict()
        self._cache_max_entries, self._cache_max_bytes = cache_max_entries, cache_max_bytes
        self._cache_bytes = self._cache_hits = self._cache_misses = self._cache_evictions = 0
        self.traces = TraceBuffer() if trace_buffer is None else trace_buffer
        self._circuits = {route: CircuitBreaker() for route in self._executors if route != Route.L0}
        self._lifetime = ExitStack()

    def client(self):
        return MineClient(self)

    def _workflow_port(self):
        """Bind the owned session and its wire protocol without starting the process."""
        from ..executors import native_pipe_client

        pool = self._executors[Route.L1].pool
        return pool._slot(self.name), native_pipe_client

    @classmethod
    def demo(cls, root: Path = DEFAULT_DIRECTORY, *, catalog: Path = DEFAULT_CATALOG):
        workspace = cls(root, catalog=catalog)
        workspace._register_directory()
        return workspace

    @classmethod
    def native(cls, root: Path = DEFAULT_DIRECTORY, *, catalog: Path = DEFAULT_CATALOG, name="local",
               instance=None, shadow: Path | None = None, probe: Path = NATIVE_PROBE):
        """Own a capability workspace and its fenced native executors until close."""
        root = _directory(root)
        from ..executors.native_workspace import NativeProcessPool, UiaExecutor
        from ..executors.py27_sandbox import Py27Sandbox
        from ..shadow_launcher import prepare_native_shadow

        if os.name != "nt":
            raise OSError("native VisualMine runtime requires Windows")
        if shadow is None:
            if not NATIVE_BRIDGE.is_file() or not probe.is_file():
                raise FileNotFoundError("build the workspace native bridge and UIA probe")
            instance = f"{instance or 'surface'}-{sha256(NATIVE_BRIDGE)[:12]}"
            shadow = Path(prepare_native_shadow(instance=instance, bridge=NATIVE_BRIDGE)["path"])
        with ExitStack() as lifetime:
            pool = lifetime.enter_context(NativeProcessPool({name: shadow}, probe=probe))
            native = pool.executor(name)
            workspace = cls(root, catalog=catalog, name=name, executors=(
                native, Py27Sandbox(shadow, native=native), UiaExecutor(native)))
            workspace._register_directory(native=True)
            workspace._lifetime = lifetime.pop_all()
        return workspace

    def _register_directory(self, *, native=False):
        _directory(self.root)
        self._list_native = native
        if self.root.is_dir():
            for entry in sorted(self.root.iterdir()):
                kind = next((kind for kind, suffixes in SUFFIXES.items() if entry.suffix.lower() in suffixes), None)
                if not kind or not entry.is_file() or is_link(entry) or not ASSET_NAME.fullmatch(entry.name):
                    continue
                info = entry.stat()
                stamp = info.st_size, info.st_mtime_ns
                if self._listed.get(entry.name) == stamp:
                    continue
                self.register(entry.name, kind)
                if native and entry.suffix.lower() in SUFFIXES["drawing"] and DRAWING_NAME.fullmatch(entry.name):
                    self.register(entry.name, "drawing")
                self._listed[entry.name] = stamp

    def refresh(self):
        """Notice files that were added, changed or deleted since the folder was read."""
        if self._list_native is None:
            return
        with self._native_lock, self._lock:
            gone = [key for key, asset in self._assets.items() if not asset.path.is_file()]
            for key in gone:
                self._listed.pop(self._assets.pop(key).path.name, None)
            self._generation += bool(gone)
        self._register_directory(native=self._list_native)

    def close(self):
        with self._native_lock:
            try:
                self._lifetime.close()
            finally:
                if hasattr(self.catalog, "close"):
                    self.catalog.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def generation(self):
        with self._lock:
            return self._generation

    def register(self, relative_name: str, kind: str) -> str:
        rule = DRAWING_NAME if kind == "drawing" else ASSET_NAME
        if not rule.fullmatch(relative_name) or relative_name in {".", ".."}:
            raise ValueError("workspace asset must be a simple filename")
        path = self.root / relative_name
        if path.suffix.lower() not in SUFFIXES.get(kind, set()) or is_link(path) or not path.is_file():
            raise ValueError("asset is not a physical workspace file of the declared type")
        key = f"work://{'drawing' if kind == 'drawing' else 'copy'}/{relative_name}"
        asset = _Asset(path, DataBinding(kind, sha256(path)))
        # A native plan owns its generation until its last side effect is settled.
        with self._native_lock, self._lock:
            if self._assets.get(key) != asset:
                self._assets[key] = asset
                self._generation += 1
        return key

    def assets(self) -> list[dict]:
        with self._lock:
            return [{"ref": key, "kind": asset.binding.kind, "sha256": asset.binding.digest}
                    for key, asset in sorted(self._assets.items())]

    def path_for(self, ref, kind) -> Path:
        with self._lock:
            asset = self._assets.get(ref)
            if asset is None or asset.binding.kind != kind or is_link(asset.path):
                raise PermissionError("unregistered or incompatible workspace asset, see dmine_workspace_assets for the current refs")
        digest = sha256(asset.path)
        with self._lock:
            if digest != asset.binding.digest or self._assets.get(ref) != asset:
                raise PermissionError("workspace asset changed after registration, call dmine_workspace_assets to read it again")
        return asset.path

    _default_path_for = path_for

    def capability(self, scopes=None, *, ttl=300):
        with self._lock:
            return self._authority.issue(self.name, self.generation, self.operations if scopes is None else scopes,
                                         ttl=ttl)

    def compile(self, plan):
        with self._lock:
            return compile_plan(plan, workspace=self.name, generation=self.generation,
                                authority=self._authority, operations=self.operations,
                                assets={ref: asset.binding for ref, asset in self._assets.items()})

    def _snapshot_assets(self, compiled, lifetime):
        """Hash exactly the bytes supplied to consumers, including path-only vendor APIs."""
        snapshots = {}
        directory = None
        path_for = self.path_for
        overridden = getattr(path_for, "__func__", None) is not Workspace._default_path_for
        changed = "workspace asset changed after registration"
        with self._lock:
            if self._generation != compiled.expected_generation:
                raise PermissionError("stale workspace generation")
            registered = {ref: self._assets.get(ref) for ref in compiled.bindings}
        for ref, binding in compiled.bindings.items():
            asset = registered[ref]
            if asset is None or asset.binding != binding:
                raise PermissionError(changed)
            resolved = path_for(ref, binding.kind) if overridden else asset.path
            if is_link(resolved):
                raise PermissionError(changed)
            if not resolved.is_file():
                # Only a custom reader can consume a virtual path. Meshes always require bytes.
                if not overridden or binding.kind == "mesh":
                    raise PermissionError(changed)
                snapshots[ref] = resolved
                continue
            if binding.kind == "mesh":
                content = resolved.read_bytes()
                digest = hashlib.sha256(content).hexdigest()
                snapshots[ref] = content
            else:
                if directory is None:
                    directory = Path(lifetime.enter_context(TemporaryDirectory(prefix="dmine-input-")))
                target = directory / str(len(snapshots)) / resolved.name
                target.parent.mkdir()
                shutil.copyfile(resolved, target)
                digest = sha256(target)
                snapshots[ref] = target
            if digest != binding.digest:
                raise PermissionError(changed)
        return snapshots

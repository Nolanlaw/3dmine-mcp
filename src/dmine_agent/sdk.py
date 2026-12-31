"""Public SDK entry points and replaceable data readers."""

# Existing clients patch shutil.copyfile through this module.
import shutil

from .baseline import PROJECT, is_link, sha256
from .camel_ir import (BLASTING_CAD, MODELING_INPUTS, CapabilityAuthority, DataBinding, InputPort, Operation,
                       OUTPUT, SpatialReference, compile_plan, thaw_value)
from .catalog_fts import Catalog
from .executors.ports import Dispatch, Route
from .executors.py27_sandbox import Py27SandboxError
from .observability import CircuitBreaker, CircuitOpen, Trace, TraceBuffer, request_traceparent
from ._sdk.cache import _cache_restore, _cache_snapshot, _object_size
from ._sdk.client import MineClient, MinePlan
from ._sdk.headless import _HeadlessExecutor, audit_mdb, audit_native
from ._sdk.operations import (ASSET_NAME, DEFAULT_CATALOG, DEFAULT_DIRECTORY, NATIVE_BRIDGE,
                              NATIVE_PROBE, OPERATIONS, SUFFIXES)
from ._sdk.workspace import Workspace, _Asset

__all__ = [
    "ASSET_NAME", "BLASTING_CAD", "DEFAULT_CATALOG", "DEFAULT_DIRECTORY", "MODELING_INPUTS",
    "NATIVE_BRIDGE", "NATIVE_PROBE", "OPERATIONS", "OUTPUT", "PROJECT", "SUFFIXES",
    "CapabilityAuthority", "Catalog", "CircuitBreaker", "CircuitOpen", "DataBinding", "Dispatch",
    "InputPort", "MineClient", "MinePlan", "Operation", "Py27SandboxError", "Route", "SpatialReference",
    "Trace", "TraceBuffer", "Workspace", "audit_mdb", "audit_native", "compile_plan", "is_link",
    "request_traceparent", "sha256", "shutil", "thaw_value", "_Asset", "_HeadlessExecutor",
    "_cache_restore", "_cache_snapshot", "_object_size",
]

# Reader overrides must take effect even for workspaces that are already open.
_HeadlessExecutor.read_mdb = staticmethod(lambda *args, **kwargs: audit_mdb(*args, **kwargs))
_HeadlessExecutor.read_native = staticmethod(lambda path: audit_native(path))

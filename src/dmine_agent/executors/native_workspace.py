"""Native execution and compatibility entry points for receipt readers and ABI codecs."""

from ..baseline import LEGACY_SHADOW_CACHE, PROJECT, PY27_HOME, SHADOW_CACHE, is_link, sha256
from ..camel_ir import BLASTING_CAD, MODELING_INPUTS, require_percent_grade, valid_ui_action
from ..cas import bind_file, verify_artifact
from ..command_registry import CommandRegistry, ENGINEERING_SIGNOFF, RESTRICTED
from ..digital_twin import DigitalTwin, UiConflict
from ..ledger import OperationLedger, WriteConflict, file_lock
from .native_pipe_client import Action, NativePipeClient, Status
from .ports import Dispatch, Route
from .private_desktop import PrivateDesktop, runtime_environment
from . import _native
from ._native import pipe_runner, receipts, reserve_abi
from ._native.pipe_runner import NativePipeExecutor
from ._native.pool import NativeProcessPool
from ._native.receipts import (_READ_ARTIFACT, _capture_receipt, _export_receipt, _geometry_receipt,
                               _inventory_receipt, _json, _reserve_receipt)
from ._native.reserve_abi import _pack_reserve_geometry
from ._native.uia import UiaExecutor

__all__ = [
    "BLASTING_CAD", "ENGINEERING_SIGNOFF", "LEGACY_SHADOW_CACHE", "MODELING_INPUTS", "PROJECT",
    "PY27_HOME", "RESTRICTED", "SHADOW_CACHE", "Action", "CommandRegistry", "DigitalTwin", "Dispatch",
    "NativePipeClient", "NativePipeExecutor", "NativeProcessPool", "OperationLedger", "PrivateDesktop",
    "Route", "Status", "UiConflict", "UiaExecutor", "WriteConflict", "bind_file", "file_lock", "is_link",
    "require_percent_grade", "runtime_environment", "sha256", "valid_ui_action", "verify_artifact",
    "_READ_ARTIFACT", "_capture_receipt", "_export_receipt", "_geometry_receipt", "_inventory_receipt",
    "_json", "_pack_reserve_geometry", "_reserve_payload", "_reserve_receipt",
]


def _reserve_payload(inputs):
    return reserve_abi._reserve_payload(inputs, pack_geometry=_pack_reserve_geometry)


# Resolve late-bound hooks on every invocation, including lost-reply reconciliation.
_native.is_link = lambda path: is_link(path)
receipts.encode = lambda value: _json(value)
pipe_runner._reserve_payload = lambda inputs: _reserve_payload(inputs)
_READ_ARTIFACT.update({
    Action.SAVE_ACTIVE: lambda path: _export_receipt(path),
    Action.DIRECT_RESERVES: lambda path: _reserve_receipt(path),
    Action.INVENTORY: lambda path: _inventory_receipt(path),
    Action.CAPTURE: lambda path: _capture_receipt(path),
    Action.SOLID_GEOMETRY: lambda path: _geometry_receipt(path),
})

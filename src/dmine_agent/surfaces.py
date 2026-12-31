"""Public MCP tool surface. Runtime entries load on first use."""

from ._mcp.errors import error_envelope
from ._mcp.schemas import (
    BOOL, FACES, GRADES, INT, INTERVAL, MODEL, NODE, NUM, OBJ, OUTPUT, PLAN, PLAN_RESULT,
    POINTS, REF, RESULTS, SPATIAL, SPATIAL_KEYS, STANDARD, STR, VERTICES, XYZ,
    _OPERATION_NAMES, _OUTPUT_MODES, _PROJECTABLE, array, bounded, object_schema, tool_output,
)
from ._mcp.service import ToolService, list_bytes
from ._mcp.validators import _PROJECTION_CHECKS, _plain_json, _require_finite

_RUNTIME = ("Tool", "tool", "PROFILES", "COMPACT", "HYBRID", "CODE_MODE")
__all__ = [
    "BOOL", "FACES", "GRADES", "INT", "INTERVAL", "MODEL", "NODE", "NUM", "OBJ", "OUTPUT", "PLAN",
    "PLAN_RESULT", "POINTS", "REF", "RESULTS", "SPATIAL", "SPATIAL_KEYS", "STANDARD", "STR",
    "VERTICES", "XYZ", "array", "bounded", "object_schema", "tool_output", "ToolService", "list_bytes",
    "error_envelope",
    "_OPERATION_NAMES", "_OUTPUT_MODES", "_PROJECTABLE", "_PROJECTION_CHECKS", "_plain_json",
    "_require_finite",
]
__all__.extend((*_RUNTIME, "Route"))


def __getattr__(name):
    if name in _RUNTIME:
        from ._mcp import tools

        return getattr(tools, name)
    if name == "Route":
        from .executors.ports import Route

        return Route
    raise AttributeError(name)

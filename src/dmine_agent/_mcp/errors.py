"""Transport-safe diagnostics preserving stable error codes and saga evidence."""

import re
import sys

_LOCAL_PATH = re.compile(r"""(?:(?<![A-Za-z0-9_])[A-Za-z]:[\\/]|\\\\)[^\r\n'"]*""")
_MAX_MESSAGE = 512


def _safe_message(message):
    text = _LOCAL_PATH.sub("[local path]", message[:_MAX_MESSAGE + 1])
    if len(message) > _MAX_MESSAGE:
        return text[:_MAX_MESSAGE - 1] + "…"
    return text


def _is_exception(exc, module, name):
    # The defining module is already loaded if it raised this exception.
    return isinstance(exc, getattr(sys.modules.get(module), name, ()))


def error_envelope(exc):
    import sqlite3

    message = str(exc)
    if _is_exception(exc, __package__.rpartition(".")[0] + ".executors.py27_sandbox", "Py27SandboxError"):
        code = "PY27_UNAVAILABLE" if "unavailable" in message.lower() else "PY27_ERROR"
    elif _is_exception(exc, __package__.rpartition(".")[0] + ".ledger", "WriteConflict"):
        code = "WRITE_CONFLICT"
    elif isinstance(exc, sqlite3.Error):
        code = "SQLITE_ERROR"
    elif isinstance(exc, PermissionError):
        code = "PERMISSION_DENIED"
    elif (isinstance(exc, (ValueError, TypeError, LookupError, OverflowError))
          or _is_exception(exc, "jsonschema.exceptions", "ValidationError")):
        code = "VALIDATION_ERROR"
    elif isinstance(exc, OSError):
        code = "IO_ERROR"
    elif isinstance(exc, RuntimeError):
        code = "RUNTIME_ERROR"
    else:
        code = "INTERNAL_ERROR"
    retryable = (isinstance(exc, sqlite3.OperationalError) and
                 getattr(exc, "sqlite_errorcode", None) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED))
    data = {"code": code, "message": _safe_message(message), "retryable": retryable}
    if hasattr(exc, "saga"):
        data.update(saga=exc.saga, retryable=False)
    return {"status": "error", "data": data}

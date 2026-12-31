"""Same-directory replacement and Windows readers that permit atomic rename."""

import errno
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

from .locks import backoff


def _retry_sharing(operation, *args):
    if os.name != "nt":
        return operation(*args)
    deadline = monotonic() + 2.0
    for attempt in range(64):
        try:
            return operation(*args)
        except PermissionError as exc:
            code = getattr(exc, "winerror", None)
            transient = code in (5, 32, 33) if code is not None else exc.errno == errno.EACCES
            remaining = deadline - monotonic()
            if not transient or remaining <= 0 or attempt == 63:
                raise
            backoff(attempt, remaining)


if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _create_file = _kernel.CreateFileW
    _create_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                             wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    _create_file.restype = wintypes.HANDLE
    _kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel.CloseHandle.restype = wintypes.BOOL
    _GENERIC_READ = 0x80000000
    _SHARE_READ_WRITE_DELETE = 1 | 2 | 4
    _OPEN_EXISTING = 3


def _read_once(path):
    if os.name != "nt":
        return path.read_bytes()
    handle = _create_file(str(path), _GENERIC_READ, _SHARE_READ_WRITE_DELETE,
                          None, _OPEN_EXISTING, 0, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _kernel.CloseHandle(handle)
        raise
    try:
        with os.fdopen(fd, "rb", closefd=False) as stream:
            return stream.read()
    finally:
        os.close(fd)


def read_shared(path: Path) -> bytes:
    return _retry_sharing(_read_once, path)


def atomic_write(path: Path, content: bytes, *, immutable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if immutable:
            try:
                os.link(temp, path)
            except FileExistsError:
                pass
        else:
            _retry_sharing(os.replace, temp, path)
        if os.name != "nt":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        temp.unlink(missing_ok=True)

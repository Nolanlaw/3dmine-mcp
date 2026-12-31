"""Deadline-based advisory locking for cooperating local processes."""

from contextlib import contextmanager
import errno
from math import isfinite
import os
from pathlib import Path
from random import uniform
from time import monotonic, sleep


def backoff(attempt, remaining):
    ceiling = min(0.05, 0.001 * 2 ** min(attempt, 6))
    sleep(min(remaining, uniform(ceiling / 2, ceiling)))


def _lock(stream, *, release=False):
    if os.name == "nt":
        import msvcrt

        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK if release else msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream, fcntl.LOCK_UN if release else fcntl.LOCK_EX | fcntl.LOCK_NB)


def _acquire(stream, started, timeout, context):
    deadline = started + timeout
    attempt = 0
    while True:
        try:
            _lock(stream)
            return
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            remaining = deadline - monotonic()
            if remaining <= 0:
                waited = (monotonic() - started) * 1000
                error = TimeoutError(f"{context} timed out on {stream.name} (lock_wait_ms={waited:.3f})")
                error.lock_wait_ms = waited
                raise error from exc
            backoff(attempt, remaining)
            attempt += 1


@contextmanager
def file_lock(path: Path, *, on_wait=None, timeout=20.0, context="file lock"):
    """Report a single wait sample on acquisition or failure, before entering the body."""
    if timeout < 0 or not isfinite(timeout):
        raise ValueError("file lock timeout must be finite and nonnegative")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        started = monotonic()
        try:
            _acquire(stream, started, timeout, context)
        except TimeoutError as exc:
            if on_wait is not None:
                on_wait(exc.lock_wait_ms)
            raise
        try:
            if on_wait is not None:
                on_wait((monotonic() - started) * 1000)
            yield
        finally:
            _lock(stream, release=True)

"""Bounded SQLite readers and change detection for rollback-journal catalogs."""

from dataclasses import dataclass
from pathlib import Path
import sqlite3
from threading import current_thread
from weakref import WeakKeyDictionary

from .._infra.files import is_link, is_reparse


def _close_connections(connections):
    while connections:
        connections.pop().close()


@dataclass(frozen=True)
class Fingerprint:
    mtime_ns: int
    size: int
    identity: tuple
    counter: bytes
    data_version: int

    def __iter__(self):
        # Existing callers unpack the original two stat fields.
        return iter((self.mtime_ns, self.size))

    def matches(self, info):
        return (self.mtime_ns == info.st_mtime_ns and self.size == info.st_size
                and self.identity == (info.st_dev, info.st_ino))


def _counter(stream):
    # SQLite file format §1.3.6. Avoid executing SQL for unchanged hot hits.
    # The counter is not reliable in WAL mode, where even mode=ro can create
    # -shm/-wal files. Reject such catalogs before SQLite reads the schema.
    stream.seek(18)
    header = stream.read(10)
    if len(header) != 10 or header[:2] != b"\x01\x01":
        raise sqlite3.DatabaseError("catalog requires a rollback-journal SQLite file")
    return header[6:10]


def open_reader(path: Path):
    if is_link(path):
        raise ValueError("catalog must be a physical file, not a reparse point")
    with path.open("rb") as stream:
        _counter(stream)
    db = sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
    except BaseException:
        db.close()
        raise
    return db


class ReaderPool:
    """The Catalog lock covers each loan through the last cursor fetch.

    Affinity is a weak hint for statement reuse, never ownership. A reader
    can be borrowed by another thread as soon as the lock is released.
    """

    def __init__(self, max_connections=8):
        self.limit = max_connections
        self.connections = set()
        self._preferred = WeakKeyDictionary()
        self._monitor = self._header = None

    @property
    def db(self):
        return self._preferred.get(current_thread())

    def reader(self, connect):
        thread = current_thread()
        db = self._preferred.get(thread)
        if db is None:
            idle = self.connections.difference(self._preferred.values())
            if idle:
                db = idle.pop()
            elif len(self.connections) < self.limit:
                db = connect()
                self.connections.add(db)
            else:
                db = self._monitor
            self._preferred[thread] = db
        return db

    def refresh(self, path, previous, connect):
        info = path.lstat()
        if is_reparse(info):
            raise ValueError("catalog must be a physical file, not a reparse point")
        if self._monitor is None or not isinstance(previous, Fingerprint) or not previous.matches(info):
            self.close()
            try:
                self._header = path.open("rb", buffering=0)
                counter = _counter(self._header)
                self._monitor = self.reader(connect)
            except BaseException:
                self.close()
                raise
        else:
            counter = _counter(self._header)
            if counter == previous.counter:
                return previous
        # data_version is connection-local. Always ask the original reader,
        # including after same-size commits followed by an mtime restoration.
        try:
            version = self._monitor.execute("PRAGMA data_version").fetchone()[0]
        except sqlite3.Error:
            self.close()
            raise
        return Fingerprint(info.st_mtime_ns, info.st_size, (info.st_dev, info.st_ino), counter, version)

    def close(self):
        self._preferred.clear()
        self._monitor = None
        _close_connections(self.connections)
        if self._header is not None:
            self._header.close()
            self._header = None

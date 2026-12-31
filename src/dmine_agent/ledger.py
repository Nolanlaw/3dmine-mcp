"""Durable dispatch, single writer and reconciliation from an atomic pointer."""

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
from threading import Lock
from time import perf_counter

from ._infra.atomic import atomic_write, read_shared
from ._infra.locks import file_lock
from .cas import ContentStore, verify_artifact


class WriteConflict(RuntimeError):
    pass


@dataclass(frozen=True)
class Generation:
    generation: int = 0
    operation_id: str | None = None
    digest: str | None = None


class WorkspaceGenerationPublisher:
    def __init__(self, root: Path, *, lock_timeout=20.0):
        self.lock_timeout = lock_timeout
        self.path = root / "generation.json"
        self.lock = root / "generation.lock"
        self._metrics_lock = Lock()
        self._last_lock_wait_ms = self._total_lock_wait_ms = 0.0

    def _record_wait(self, milliseconds):
        with self._metrics_lock:
            self._last_lock_wait_ms = milliseconds
            self._total_lock_wait_ms += milliseconds

    def _locked(self, context="generation"):
        return file_lock(self.lock, on_wait=self._record_wait, timeout=self.lock_timeout, context=context)

    @property
    def last_lock_wait_ms(self):
        with self._metrics_lock:
            return self._last_lock_wait_ms

    @property
    def total_lock_wait_ms(self):
        with self._metrics_lock:
            return self._total_lock_wait_ms

    def current(self) -> Generation:
        with self._locked("read generation"):
            return self._read_current()

    def _read_current(self) -> Generation:
        """Read while already fenced. File locks are not recursive."""
        try:
            return Generation(**json.loads(read_shared(self.path)))
        except FileNotFoundError:
            return Generation()

    def publish(self, expected: int, operation_id: str, digest: str) -> Generation:
        with self._locked(f"publish {operation_id} at generation {expected}"):
            current = self._read_current()
            if current.generation != expected:
                raise WriteConflict("generation CAS rejected a stale writer")
            updated = Generation(expected + 1, operation_id, digest)
            try:
                atomic_write(self.path, json.dumps(asdict(updated)).encode())
            except OSError:
                # A late failure can follow replacement. Only the exact CAS
                # tuple proves this publication, never dispatch the effect again.
                if self._read_current() != updated:
                    raise
            return updated


class OperationLedger:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "ledger.sqlite"
        self.publisher = WorkspaceGenerationPublisher(root)
        self.store = ContentStore(root / "cas")
        self._metrics_lock = Lock()
        self._metrics = {"read_tx": 0, "write_tx": 0, "total_lock_wait_ms": 0.0,
                         "max_lock_wait_ms": 0.0, "last_lock_wait_ms": 0.0, "total_exec_ms": 0.0}
        with closing(sqlite3.connect(self.path, timeout=20)) as db:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise OSError("operation ledger requires SQLite WAL mode")
        with self._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS operations (
                operation_id TEXT PRIMARY KEY, expected INTEGER NOT NULL,
                digest TEXT NOT NULL, state TEXT NOT NULL CHECK(state IN
                ('DISPATCHING','OUTCOME_UNKNOWN','COMMITTED','ABORTED')),
                effect_uncertain INTEGER NOT NULL DEFAULT 0, dispatch TEXT
            )""")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(operations)")}
            if "effect_uncertain" not in columns:
                db.execute("ALTER TABLE operations ADD COLUMN effect_uncertain INTEGER NOT NULL DEFAULT 0")
            if "dispatch" not in columns:
                db.execute("ALTER TABLE operations ADD COLUMN dispatch TEXT")
            db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS single_writer
                ON operations ((1)) WHERE state IN ('DISPATCHING','OUTCOME_UNKNOWN')""")
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                sequence INTEGER PRIMARY KEY, operation_id TEXT NOT NULL,
                state TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS native_receipts (
                operation_id TEXT PRIMARY KEY, digest TEXT NOT NULL)""")

    def metrics(self) -> dict:
        """SQLite transactions, including schema setup and rolled-back transactions."""
        with self._metrics_lock:
            return self._metrics.copy()

    @contextmanager
    def _transaction(self, *, readonly=False):
        source = self.path.resolve().as_uri() + "?mode=ro" if readonly else self.path
        db = sqlite3.connect(source, uri=readonly, timeout=20, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            if not readonly:
                db.execute("PRAGMA synchronous=FULL")
            started = perf_counter()
            db.execute("BEGIN" if readonly else "BEGIN IMMEDIATE")
            acquired = perf_counter()
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise
            finally:
                lock_wait_ms = (acquired - started) * 1000
                exec_ms = (perf_counter() - acquired) * 1000
                with self._metrics_lock:
                    metrics = self._metrics
                    metrics["read_tx" if readonly else "write_tx"] += 1
                    metrics["last_lock_wait_ms"] = lock_wait_ms
                    metrics["total_lock_wait_ms"] += lock_wait_ms
                    metrics["max_lock_wait_ms"] = max(metrics["max_lock_wait_ms"], lock_wait_ms)
                    metrics["total_exec_ms"] += exec_ms
        finally:
            db.close()

    @staticmethod
    def _row(db, operation_id):
        row = db.execute("SELECT * FROM operations WHERE operation_id = ?", (operation_id,)).fetchone()
        if row is None:
            raise KeyError(operation_id)
        return dict(row)

    @staticmethod
    def _change(db, operation_id, state):
        db.execute("UPDATE operations SET state = ? WHERE operation_id = ?", (state, operation_id))
        db.execute("INSERT INTO events (operation_id,state) VALUES (?,?)", (operation_id, state))

    def begin(self, operation_id: str, expected: int, data: bytes, **kwargs) -> dict:
        return self.reserve(operation_id, expected, data, **kwargs)[0]

    def reserve(self, operation_id: str, expected: int, data: bytes, *, session_id=None,
                token=None, staged_path=None, expected_path=None) -> tuple[dict, bool]:
        """Return whether this caller inserted the durable dispatch reservation."""
        if not operation_id or type(expected) is not int or expected < 0:
            raise ValueError("operation ID and nonnegative expected generation required")
        digest = self.store.put(data)
        with self._transaction() as db:
            try:
                existing = self._row(db, operation_id)
            except KeyError:
                if self.publisher.current().generation != expected:
                    raise WriteConflict("stale generation")
                dispatch = None
                if session_id is not None or token is not None:
                    if not session_id or not token:
                        raise ValueError("native dispatch needs a session and an ownership token")
                    metadata = {"dispatch_id": operation_id, "input_digest": digest, "session_id": session_id,
                                "token": token, "staged_path": staged_path, "expected_path": expected_path}
                    dispatch = self.store.put(json.dumps(metadata, sort_keys=True).encode())
                try:
                    db.execute("""INSERT INTO operations (operation_id,expected,digest,state,dispatch)
                                  VALUES (?,?,?,'DISPATCHING',?)""", (operation_id, expected, digest, dispatch))
                except sqlite3.IntegrityError as exc:
                    raise WriteConflict("another operation requires completion or reconciliation") from exc
                db.execute("INSERT INTO events (operation_id,state) VALUES (?,'DISPATCHING')",
                           (operation_id,))
                return self._row(db, operation_id), True
            if (expected, digest) != (existing["expected"], existing["digest"]):
                raise WriteConflict("operation ID already has different immutable inputs")
            return existing, False

    def status(self, operation_id: str) -> dict:
        with self._transaction(readonly=True) as db:
            return self._row(db, operation_id)

    def pending(self) -> dict | None:
        with self._transaction(readonly=True) as db:
            row = db.execute("SELECT * FROM operations WHERE state IN ('DISPATCHING','OUTCOME_UNKNOWN')").fetchone()
            return dict(row) if row is not None else None

    def native_dispatch(self, row):
        if not row["dispatch"]:
            return None
        metadata = json.loads(self.store.get(row["dispatch"]))
        if (metadata["dispatch_id"], metadata["input_digest"]) != (row["operation_id"], row["digest"]):
            raise WriteConflict("native dispatch does not match the reserved inputs")
        return metadata

    def mark_side_effect_possible(self, operation_id: str) -> dict:
        """Commit the fence before crossing the pipe or UI boundary."""
        with self._transaction() as db:
            row = self._row(db, operation_id)
            if row["state"] != "DISPATCHING" or row["effect_uncertain"]:
                raise WriteConflict("dispatch is already fenced")
            db.execute("UPDATE operations SET effect_uncertain=1 WHERE operation_id=?", (operation_id,))
            return self._row(db, operation_id)

    def _verify_receipt(self, row, data):
        dispatch = self.native_dispatch(row)
        if dispatch is None:
            return  # Old ledgers have no provenance and cannot recover by filename.
        receipt = json.loads(data)
        artifact = receipt.get("artifact")
        digest = artifact["sha256"] if artifact is not None else None
        if (not row["effect_uncertain"] or receipt.get("provenance") != (dispatch | {"output_sha256": digest})
                or (artifact is not None) != (dispatch["expected_path"] is not None)
                or receipt.get("ui_state", {}).get("session_id", dispatch["session_id"]) != dispatch["session_id"]):
            raise WriteConflict("native receipt does not match the original dispatch")
        if artifact is not None:
            if artifact["path"] != dispatch["expected_path"]:
                raise WriteConflict("unexpected native output path")
            verify_artifact(Path(artifact["path"]), digest)

    def record_native_receipt(self, operation_id: str, data: bytes) -> None:
        """Persist independently checked output before advancing the generation."""
        digest = self.store.put(data)
        with self._transaction() as db:
            row = self._row(db, operation_id)
            if row["state"] not in {"DISPATCHING", "OUTCOME_UNKNOWN"}:
                raise WriteConflict("native operation is already closed")
            self._verify_receipt(row, data)
            db.execute("INSERT INTO native_receipts VALUES (?,?)", (operation_id, digest))

    def native_receipt(self, operation_id: str) -> bytes | None:
        with self._transaction(readonly=True) as db:
            receipt = db.execute("SELECT digest FROM native_receipts WHERE operation_id = ?", (operation_id,)).fetchone()
            if receipt is None:
                return None
            row = self._row(db, operation_id)
        data = self.store.get(receipt["digest"])
        self._verify_receipt(row, data)
        return data

    def _require_receipt(self, db, row):
        receipt = db.execute("SELECT digest FROM native_receipts WHERE operation_id = ?",
                             (row["operation_id"],)).fetchone()
        if receipt is None:
            raise WriteConflict("native operation requires durable outcome evidence")
        self._verify_receipt(row, self.store.get(receipt["digest"]))

    def publish_native(self, operation_id: str) -> None:
        with self._transaction() as db:
            row = self._row(db, operation_id)
            if row["state"] not in {"DISPATCHING", "OUTCOME_UNKNOWN"}:
                raise WriteConflict("native operation is already closed")
            self._require_receipt(db, row)
            self.store.get(row["digest"])
            current = self.publisher.current()
            if current != Generation(row["expected"] + 1, operation_id, row["digest"]):
                self.publisher.publish(row["expected"], operation_id, row["digest"])
            self._change(db, operation_id, "COMMITTED")

    def apply(self, operation_id: str) -> Generation:
        with self._transaction() as db:
            row = self._row(db, operation_id)
            if row["state"] != "DISPATCHING" or row["effect_uncertain"] or row["dispatch"]:
                raise WriteConflict("operation cannot dispatch; inspect or reconcile the original ID")
            self.store.get(row["digest"])
            generation = self.publisher.publish(row["expected"], operation_id, row["digest"])
            self._change(db, operation_id, "COMMITTED")
            return generation

    def mark_unknown(self, operation_id: str) -> None:
        with self._transaction() as db:
            if self._row(db, operation_id)["state"] == "DISPATCHING":
                self._change(db, operation_id, "OUTCOME_UNKNOWN")

    def confirm_no_effect(self, operation_id: str) -> None:
        """Close only a synchronous refusal before the vendor action ran."""
        with self._transaction() as db, self.publisher._locked(f"abort {operation_id}"):
            row = self._row(db, operation_id)
            if (row["state"] != "DISPATCHING" or self.publisher._read_current().generation != row["expected"]
                    or db.execute("SELECT 1 FROM native_receipts WHERE operation_id=?", (operation_id,)).fetchone()):
                raise WriteConflict("cannot confirm a side-effect-free rejection")
            db.execute("UPDATE operations SET effect_uncertain=0 WHERE operation_id=?", (operation_id,))
            self._change(db, operation_id, "ABORTED")

    def reconcile(self, operation_id: str, *, effect_uncertain=False) -> dict:
        """The L0 publisher is fenced by this SQLite transaction and its file lock."""
        with self._transaction() as db, self.publisher._locked(f"reconcile {operation_id}"):
            row = self._row(db, operation_id)
            if row["state"] in {"DISPATCHING", "OUTCOME_UNKNOWN"}:
                pointer = self.publisher._read_current()
                if pointer == Generation(row["expected"] + 1, operation_id, row["digest"]):
                    self.store.get(row["digest"])
                    if row["dispatch"]:
                        self._require_receipt(db, row)
                    self._change(db, operation_id, "COMMITTED")
                elif pointer.generation == row["expected"] and pointer.operation_id != operation_id:
                    if effect_uncertain or row["effect_uncertain"] or row["state"] == "OUTCOME_UNKNOWN":
                        if row["state"] != "OUTCOME_UNKNOWN":
                            self._change(db, operation_id, "OUTCOME_UNKNOWN")
                        return self._row(db, operation_id) | {"reconciliation_outcome": "RECONCILE_REQUIRED"}
                    self._change(db, operation_id, "ABORTED")
                else:
                    raise WriteConflict("pointer does not prove the original outcome")
            return self._row(db, operation_id)

"""Phase 4A infrastructure, crash fences and read-only catalog regressions."""

import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from graphlib import TopologicalSorter
from importlib.util import resolve_name
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sqlite3
from statistics import median
from threading import Barrier, Timer
from time import monotonic, perf_counter_ns, sleep

import pytest

from dmine_agent import baseline, catalog_fts, ledger, shadow_launcher
from dmine_agent._infra import atomic
from dmine_agent.catalog_fts import Catalog
from dmine_agent.ledger import Generation, OperationLedger, WriteConflict, file_lock


ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / ".wave1/catalog.sqlite"
CAT_SHA = "46faf1453fe8838297ed772500d984a98eb33186e7e305ff0c821bbf151f7218"
KEY = "AppServerM0::ZoomBack"
WORKERS, OPERATIONS = 12, 20


def _imports(path, package):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            target = resolve_name("." * node.level + (node.module or ""), package)
            yield target
            yield from (target + "." + alias.name for alias in node.names)


def test_scc1_including_delayed_imports():
    root = ROOT / "src/dmine_agent"
    files = [root / f"{name}.py" for name in ("baseline", "cas", "ledger", "shadow_launcher")]
    files.extend((root / "_infra").rglob("*.py"))
    modules = {".".join(path.relative_to(root.parent).with_suffix("").parts).removesuffix(".__init__"): path
               for path in files}
    graph = {}
    for name, path in modules.items():
        package = name if path.stem == "__init__" else name.rpartition(".")[0]
        graph[name] = set(_imports(path, package)).intersection(modules)
    assert "dmine_agent.shadow_launcher" not in graph["dmine_agent.baseline"]
    assert "dmine_agent.baseline" not in graph["dmine_agent.cas"]
    assert set(TopologicalSorter(graph).static_order()) == set(modules)
    print("SCC-1", len(graph), "nodes", sum(map(len, graph.values())), "edges, DAG")


def _initialize_workers(barrier):
    global _start
    _start = barrier


def _reserve(book, oid, worker, native):
    deadline = monotonic() + 90
    kwargs = {"session_id": f"session-{worker}", "token": "local-sim"} if native else {}
    while True:
        generation = book.publisher.current().generation
        try:
            return book.begin(oid, generation, oid.encode(), **kwargs)
        except WriteConflict:
            if monotonic() >= deadline:
                raise
            sleep(.004 + .001 * (worker % 5))


def _worker(root, worker):
    book = OperationLedger(root)
    _start.wait(timeout=60)
    for index in range(OPERATIONS):
        oid = f"W{worker:02}_{index:02}"
        mode = index % 5
        native = mode in (1, 4)
        row = _reserve(book, oid, worker, native)
        assert row["state"] == "DISPATCHING" and book.pending() == book.status(oid) == row
        if native:
            row = book.mark_side_effect_possible(oid)
            if mode == 4:
                book.mark_unknown(oid)
                assert book.reconcile(oid)["reconciliation_outcome"] == "RECONCILE_REQUIRED"
            provenance = book.native_dispatch(row) | {"output_sha256": None}
            receipt = json.dumps({"provenance": provenance, "id": oid}).encode()
            book.record_native_receipt(oid, receipt)
            assert book.native_receipt(oid) == receipt
            book.publish_native(oid)
        elif mode == 0:
            book.apply(oid)
        elif mode == 2:
            book.confirm_no_effect(oid)
        else:
            book.reconcile(oid)
        final = book.status(oid)
        assert final["state"] == ("ABORTED" if mode in (2, 3) else "COMMITTED")
        assert book.reconcile(oid) == final
    return os.getpid()


def _check_events(book, rows, events):
    generation = 0
    active = last = None
    states = {}
    for oid, state in events:
        if state == "DISPATCHING":
            assert active is None and rows[oid]["expected"] == generation
            active = oid
        assert oid == active
        states.setdefault(oid, []).append(state)
        if state in ("COMMITTED", "ABORTED"):
            active = None
        if state == "COMMITTED":
            last = oid
            generation += 1
    assert active is None and book.pending() is None
    for oid, row in rows.items():
        mode = int(oid[-2:]) % 5
        expected = ["DISPATCHING"] + (["OUTCOME_UNKNOWN"] if mode == 4 else [])
        assert states[oid] == expected + [row["state"]]
        assert book.store.get(row["digest"]) == oid.encode()
    assert generation == 144
    assert book.publisher.current() == Generation(generation, last, rows[last]["digest"])


def test_twelve_processes_240_operations(tmp_path):
    book = OperationLedger(tmp_path)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(WORKERS, mp_context=context, initializer=_initialize_workers,
                             initargs=(context.Barrier(WORKERS),)) as pool:
        futures = [pool.submit(_worker, tmp_path, worker) for worker in range(WORKERS)]
        # Only reservation conflicts are retried. Any PermissionError in a child fails here.
        assert len({future.result(timeout=180) for future in futures}) == WORKERS
    with closing(sqlite3.connect(book.path.as_uri() + "?mode=ro", uri=True)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        events = db.execute("SELECT operation_id,state FROM events ORDER BY sequence").fetchall()
        receipts = {r[0] for r in db.execute("SELECT operation_id FROM native_receipts")}
        db.row_factory = sqlite3.Row
        rows = {r["operation_id"]: dict(r) for r in db.execute("SELECT * FROM operations")}
    wanted = {f"W{i:02}_{j:02}" for i in range(WORKERS) for j in range(OPERATIONS)}
    assert set(rows) == wanted and len(rows) == 240
    assert receipts == {oid for oid in wanted if int(oid[-2:]) % 5 in (1, 4)}
    counts = Counter(row["state"] for row in rows.values())
    assert counts == {"COMMITTED": 144, "ABORTED": 96}
    _check_events(book, rows, events)
    print("12 processes, 240 terminal", counts, "generation", book.publisher.current().generation,
          "receipts", len(receipts), "events", len(events))


def test_nonblocking_lock_timeout_and_telemetry(tmp_path, monkeypatch):
    publisher = OperationLedger(tmp_path).publisher
    waits, modes = [], []
    if os.name == "nt":
        import msvcrt

        locking = msvcrt.locking

        def observe(fd, mode, size):
            modes.append(mode)
            return locking(fd, mode, size)

        monkeypatch.setattr(msvcrt, "locking", observe)
    with file_lock(publisher.lock, on_wait=waits.append):
        publisher.lock_timeout = .05
        started = monotonic()
        with pytest.raises(TimeoutError, match="publish timeout-test.*generation.lock.*lock_wait_ms") as caught:
            publisher.publish(0, "timeout-test", "a" * 64)
        assert str(publisher.lock) in str(caught.value)
        assert .04 <= monotonic() - started < 2
        assert publisher.total_lock_wait_ms == publisher.last_lock_wait_ms >= 40
        assert caught.value.lock_wait_ms >= 40
        with pytest.raises(TimeoutError):
            with file_lock(publisher.lock, timeout=.02, on_wait=waits.append):
                pytest.fail("unexpected acquisition")
    assert len(waits) == 2 and waits[0] >= 0 and waits[1] >= 15
    assert publisher.current() == Generation()
    if os.name == "nt":
        assert msvcrt.LK_LOCK not in modes and modes.count(msvcrt.LK_NBLCK) >= 4


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing semantics")
def test_pointer_retry_when_reader_denies_delete(tmp_path, monkeypatch):
    publisher = OperationLedger(tmp_path).publisher
    publisher.publish(0, "first", "a" * 64)
    original = atomic._read_once
    attempts = []

    def sharing_violation(path):
        attempts.append(path)
        if len(attempts) < 3:
            raise PermissionError(13, "sharing violation")
        return original(path)

    monkeypatch.setattr(atomic, "_read_once", sharing_violation)
    assert publisher.current().generation == 1 and len(attempts) == 3
    with publisher.path.open("rb") as reader:
        timer = Timer(.08, reader.close)
        timer.start()
        try:
            updated = publisher.publish(1, "second", "b" * 64)
        finally:
            timer.join()
    assert updated == publisher.current() == Generation(2, "second", "b" * 64)


def test_late_publication_error_checks_original_id(tmp_path, monkeypatch):
    book = OperationLedger(tmp_path)
    book.begin("once", 0, b"intent")

    def late_error(path, payload):
        atomic.atomic_write(path, payload)
        raise OSError("lost publication response")

    monkeypatch.setattr(ledger, "atomic_write", late_error)
    assert book.apply("once") == book.publisher.current()
    assert book.reconcile("once")["state"] == "COMMITTED"
    assert book.publisher.current().generation == 1


def test_inventory_checks_again_with_open_handle(tmp_path, monkeypatch):
    path = tmp_path / "binary.dll"
    path.write_bytes(b"physical")
    visits = []

    def swapped(candidate):
        if candidate == path:
            visits.append(candidate)
        return len(visits) >= 3

    monkeypatch.setattr(shadow_launcher, "is_link", swapped)
    with pytest.raises(ValueError, match="reparse"):
        shadow_launcher._fast_inventory(tmp_path)
    assert len(visits) >= 3


def _handles():
    if os.name == "nt":
        import ctypes

        count = ctypes.c_ulong()
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        assert kernel.GetProcessHandleCount(ctypes.c_void_p(-1), ctypes.byref(count))
        return count.value
    if Path("/proc/self/fd").exists():
        return len(os.listdir("/proc/self/fd"))
    return None


def test_80_short_lived_readers_and_immediate_delete(tmp_path):
    path = tmp_path / "pool.sqlite"
    shutil.copyfile(CAT, path)
    samples = []
    with closing(Catalog(path)) as cat:
        for batch in range(10):
            gate = Barrier(8, timeout=10)

            def read(index):
                gate.wait()
                return cat.search("矿", index % 50 + 1)

            with ThreadPoolExecutor(8) as workers:
                assert all(workers.map(read, range(batch * 8, batch * 8 + 8)))
            assert 1 <= len(cat._connections) <= 8
            samples.append(_handles())
        if samples[0] is not None:
            assert samples[-1] <= samples[0] + 8, samples
        readers = tuple(cat._connections)
        assert all(db.execute("PRAGMA query_only").fetchone()[0] == 1 for db in readers)
    assert not cat._connections
    path.unlink()
    assert not path.exists()
    print("80 threads, pool", len(readers), "handles", samples)


def _values(cat):
    return (cat.metadata()["version"], cat.document("command", KEY)["body"][0],
            cat.search("zoomback")[0]["excerpt"][0])


@pytest.mark.parametrize("backup", [False, True])
def test_same_stat_update_invalidates_all_three_hot_keys(tmp_path, backup):
    path = tmp_path / "live.sqlite"
    shutil.copyfile(CAT, path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO metadata VALUES ('version',1)")
        db.execute("UPDATE docs SET body='1'||body WHERE kind='command' AND key=?", (KEY,))
    before = path.stat()
    with closing(Catalog(path)) as cat:
        assert _values(cat) == (1, "1", "1")
        version = cat._fingerprint.data_version
        reader, = cat._connections
        names = cat._names
        target = path
        if backup:
            target = tmp_path / "replacement.sqlite"
            shutil.copyfile(path, target)
        with closing(sqlite3.connect(target)) as db, db:
            db.execute("UPDATE metadata SET value=2 WHERE key='version'")
            db.execute("UPDATE docs SET body='2'||substr(body,2) WHERE kind='command' AND key=?", (KEY,))
        if backup:
            with closing(sqlite3.connect(target.as_uri() + "?mode=ro", uri=True)) as src, \
                    closing(sqlite3.connect(path)) as dst:
                src.backup(dst)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = path.stat()
        assert (before.st_ino, before.st_size, before.st_mtime_ns) == (
            after.st_ino, after.st_size, after.st_mtime_ns)
        with ThreadPoolExecutor(10) as workers:
            results = list(workers.map(lambda _: _values(cat), range(200)))
        assert reader in cat._connections and version != cat._fingerprint.data_version
        assert cat._names is not names
        stale = sum(result != (2, "2", "2") for result in results)
        assert stale == 0
        print("same stat, stale triples", stale, "/", len(results))


def test_catalog_rejects_links_and_reparse_points(tmp_path, monkeypatch):
    directory = tmp_path / "source"
    directory.mkdir()
    target = directory / "catalog.sqlite"
    shutil.copyfile(CAT, target)
    link = tmp_path / "link.sqlite"
    try:
        link.symlink_to(target)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi

        junction = tmp_path / "junction"
        _winapi.CreateJunction(str(directory), str(junction))
        try:
            with pytest.raises(ValueError, match="physical"):
                Catalog(junction / target.name)
        finally:
            junction.rmdir()
    else:
        with pytest.raises(ValueError, match="physical"):
            Catalog(link)
    monkeypatch.setattr(catalog_fts, "is_link", lambda p: p == target)
    with pytest.raises(ValueError, match="reparse"):
        Catalog(target)


def test_catalog_rejects_wal_before_sqlite_creates_sidecars(tmp_path):
    path = tmp_path / "wal.sqlite"
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        db.execute("CREATE TABLE metadata(key, value)")
    with closing(Catalog(path)) as cat, pytest.raises(sqlite3.DatabaseError, match="rollback"):
        cat.metadata()
    assert list(tmp_path.iterdir()) == [path]


def _median_us(query, repetitions):
    times = []
    for _ in range(repetitions):
        start = perf_counter_ns()
        query()
        times.append((perf_counter_ns() - start) / 1000)
    return median(times)


def _catalog_unchanged():
    assert baseline.sha256(CAT) == CAT_SHA
    assert not any(Path(str(CAT) + tail).exists() for tail in ("-journal", "-wal", "-shm"))


def test_readonly_catalog_hot_medians():
    _catalog_unchanged()
    with closing(Catalog(CAT)) as cat:
        assert cat.search("矿", 5)
        assert cat.document("help", "3_7zuankong.htm")["body"]
        reader, = cat._connections
        assert reader.execute("PRAGMA query_only").fetchone()[0] == 1
        search = _median_us(lambda: cat.search("矿", 5), 501)
        document = _median_us(lambda: cat.document("help", "3_7zuankong.htm"), 501)
        uncached = _median_us(lambda: cat._search(reader, "矿", 5, None), 31)
        print(f"catalog median us search={search:.2f} document={document:.2f} uncached={uncached:.2f}")
        assert uncached > 10 * search
        _catalog_unchanged()
    _catalog_unchanged()


def test_iq_missing_py27_and_unchanged_native_seal(tmp_path, monkeypatch):
    from dmine_agent.qa import qualification as qa

    for name in ("PY27", "BRIDGE", "PROBE"):
        monkeypatch.setattr(qa, name, tmp_path / getattr(qa, name).name)
    qa.BRIDGE.write_bytes(b"bridge")
    qa.PROBE.write_bytes(b"probe")
    inputs = ({"ok": True}, {"ok": True}, {"ok": True}, {"ok": True, "metadata": {}, "path": CAT})
    options = {"baseline": baseline.BASELINE, "report_path": tmp_path / "no-report.json"}
    result = qa.open_sealed(qa.qualify(*inputs, **options))
    iq = qa.open_sealed(result["IQ"])
    assert not iq["ok"] and iq["py27_available"] is False
    assert "PY27 unavailable" in iq["errors"]["py27"]
    assert result["OQ"]["previous_sha256"] == result["IQ"]["sha256"]
    assert result["PQ"]["previous_sha256"] == result["OQ"]["sha256"]
    qa.PY27.write_bytes(b"runtime")
    complete = qa.qualify(*inputs, **options)
    expected = {"stage": "IQ", "ok": True, "installation": inputs[0],
                "baseline_sha256": baseline.sha256(baseline.BASELINE), "catalog": {},
                "shadow_protection": {"files": None, "file_write_denied": None, "directory_create_denied": None},
                "native_sha256": {p.name: baseline.sha256(p) for p in (qa.BRIDGE, qa.PROBE, qa.PY27)}}
    assert complete["IQ"] == expected | {"sha256": qa.digest(qa.json_bytes(expected))}

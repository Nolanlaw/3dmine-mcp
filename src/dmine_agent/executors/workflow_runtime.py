"""Drive an owned workflow through the shared native SDK and private desktop."""

from functools import cached_property
import json
from pathlib import Path
import shutil
from time import monotonic, sleep
from uuid import uuid4
from weakref import finalize

from ..cas import atomic_write, is_link, sha256


def write(path, value):
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def _snapshot_record(data):
    """Decode exactly the persisted value, including arbitrary precision integers."""
    try:
        import orjson
        snapshot = orjson.loads(data)
        # Some JSON codecs silently round wide integers. Only keep lossless
        # decodes. This also certifies formatting for the final pretty print.
        if orjson.dumps(snapshot) == data:
            return snapshot, True
    except (ImportError, TypeError, ValueError):
        pass
    return json.loads(data), False


def _write_snapshot(path, steps, verified=False):
    # Optional C/Rust formatter. Only use its indentation if every compact token
    # agrees with the legacy encoder (in particular, exponent spelling and escaping).
    try:
        import orjson
    except ImportError:
        return write(path, steps)
    try:
        if not verified:
            compact = json.dumps(steps, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
            verified = orjson.dumps(steps) == compact
        if verified:
            pretty = orjson.dumps(steps, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE)
            return atomic_write(path, pretty)
    except TypeError:
        pass  # e.g. Python integers outside the encoder's 64-bit range
    write(path, steps)


def _tail(line):
    """Accept a padded final object, or discard only a provably incomplete tail."""
    data = line.rstrip(b"\0")
    if not data:
        return None, 0
    try:
        step = json.loads(data)
    except UnicodeDecodeError as exc:
        if exc.reason != "unexpected end of data" or exc.end != len(data):
            raise
    except json.JSONDecodeError as exc:
        remainder = exc.doc[exc.pos:]
        partial = exc.msg == "Expecting value" and any(
            token.startswith(remainder) for token in ("true", "false", "null", "-"))
        number = (exc.msg == "Expecting ',' delimiter" and exc.pos > 0 and exc.doc[exc.pos - 1].isdigit()
                  and remainder.lower() in {".", "e", "e+", "e-"})
        if not (not remainder or partial or number or exc.msg.startswith("Unterminated string") or
                (exc.msg.startswith("Invalid \\u") and len(remainder) < 5)):
            raise
    else:
        if len(data) != len(line) and not isinstance(step, dict):
            raise ValueError("padded workflow record must be an object")
        return step, len(data)
    return None, 0


class _StepLog:
    """Keep finalization independent of the runtime, its client and the native slot."""

    def __init__(self, log_path, snapshot_path):
        self.snapshot_path = snapshot_path
        self.steps = []
        self.saved = 0
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if is_link(log_path):
            raise ValueError("workflow log must be a physical file")
        self.stream = log_path.open("a+b")
        try:
            self.verified = True
            if self.stream.tell() or snapshot_path.exists():
                self.stream.seek(0)
                self.steps = self.read(self.stream, resume=True, snapshot_path=snapshot_path)
                self.verified = False
        except BaseException:
            self.stream.close()
            raise

    @staticmethod
    def read(stream, *, resume=False, snapshot_path=None):
        steps = []
        tail = None
        for line in stream:
            if line.endswith(b"\n"):
                steps.append(json.loads(line))
                continue
            step, kept = _tail(line)
            tail = stream.tell() - len(line) + kept, kept
            if kept:
                steps.append(step)
            break
        if resume:
            # Check before truncating or appending. A newer or conflicting
            # checkpoint requires reconciliation, not an implicit rollback.
            if snapshot_path is not None and snapshot_path.exists():
                if is_link(snapshot_path):
                    raise ValueError("workflow snapshot must be a physical file")
                saved = json.loads(snapshot_path.read_bytes())
                if not isinstance(saved, list) or saved != steps[:len(saved)]:
                    raise ValueError("workflow log conflicts with an existing checkpoint")
            if tail is not None:
                end, kept = tail
                stream.truncate(end)
                stream.seek(end)
                if kept:
                    stream.write(b"\n")
                stream.flush()
        return steps

    def append(self, step):
        data = json.dumps(step, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        snapshot, verified = _snapshot_record(data)
        self.stream.write(data + b"\n")
        self.stream.flush()
        self.steps.append(snapshot)
        self.verified &= verified

    def flush_snapshot(self):
        if self.saved != len(self.steps):
            _write_snapshot(self.snapshot_path, self.steps, self.verified)
            self.saved = len(self.steps)

    def close(self):
        self.stream.close()
        self.flush_snapshot()


class WorkflowRuntime:
    def __init__(self, workspace, raw, tag, *, checkpoint_interval=None):
        if checkpoint_interval is not None and (type(checkpoint_interval) is not int or checkpoint_interval < 1):
            raise ValueError("checkpoint_interval must be a positive integer")
        self._workspace = workspace
        self.slot, self._wire = workspace._workflow_port()
        self.raw, self.tag = Path(raw), tag
        self.checkpoint_interval = checkpoint_interval
        self.log_path = self.raw / f"{self.tag}-steps.jsonl"
        self.snapshot_path = self.raw / f"{self.tag}-steps.json"
        self._log = _StepLog(self.log_path, self.snapshot_path)
        self.steps = self._log.steps
        self._finish = finalize(self, self._log.close)
        # Existing modeling and blasting phases own a Workspace context, even on errors.
        if hasattr(workspace, "_lifetime"):
            workspace._lifetime.callback(self._finish)

    @cached_property
    def client(self):
        return self._workspace.client()

    @staticmethod
    def recover_steps(jsonl_path):
        with Path(jsonl_path).open("rb") as stream:
            return _StepLog.read(stream)

    def flush_snapshot(self):
        self._log.flush_snapshot()

    def close(self):
        self._finish()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def record(self, step):
        self._log.append(step)
        if self.checkpoint_interval and len(self.steps) % self.checkpoint_interval == 0:
            self.flush_snapshot()

    def run(self, op, inputs=None):
        plan = self.client.plan("Topic-" + uuid4().hex, [op]).add("step", op, inputs=inputs)
        result = self.client.run(plan)["outputs"]["step"]
        self.record({"operation": op, "inputs": inputs, "result": result})
        if (result.get("blocked") is True or result.get("status") == "blocked") and op != "ui.observe@1":
            raise RuntimeError(f"{op} blocked: {result}")
        return result

    def inspect(self):
        return self.run("bridge.inspect@1")["ui_state"]

    def open(self, name):
        return self.run("bridge.open@1", {"file_ref": f"work://drawing/{name}",
                                         "ui_tree_revision": self.inspect()["ui_tree_revision"]})["ui_state"]

    def command(self, key, *, modal=None):
        args = {"command": key, "ui_tree_revision": self.inspect()["ui_tree_revision"]}
        return self.run("bridge.command@1", args | ({"modal": modal} if modal else {}))

    def draft_command(self, key, *, modal=None, draft=True):
        """Dispatch one of the 37 sign-off-gated blasting CAD commands."""
        args = {"command": key, "draft_for_human_signoff": draft,
                "ui_tree_revision": self.inspect()["ui_tree_revision"]}
        return self.run("native.blasting_cad@1", args | ({"modal": modal} if modal else {}))

    def observe(self):
        for _ in range(6):
            result = self.run("ui.observe@1")
            if result.get("blocked") is not True and result.get("status") != "blocked":
                return result
            sleep(.15)
        raise RuntimeError(f"UI observation did not stabilize: {result}")

    def act(self, observed, verb, selector, *, parameter=None, **options):
        state = observed["ui_state"]
        action = {"verb": verb, "selector": {"root": state["window"], **selector},
                  "modal": state["modal_title"], **options}
        args = {"ui_tree_revision": state["ui_tree_revision"], "action": action}
        if parameter:
            args["parameter_ref"] = parameter
        return self.run("ui.act@1", args)

    def click(self, name, **options):
        return self.act(self.observe(), "click", {"source": "MSAA", "windowClass": "Button",
                                                 "path": "0", "name": name}, **options)

    def export(self, leaf):
        receipt = self.run("bridge.export@1", {"filename": leaf, "ui_tree_revision": self.inspect()["ui_tree_revision"]})
        saved = self.raw / leaf
        shutil.copyfile(receipt["artifact"]["path"], saved)
        if sha256(saved) != receipt["artifact"]["sha256"]:
            raise ValueError("archive copy differs from the native export")
        return saved

    def fit(self):
        self.run("bridge.fit_world@1", {"ui_tree_revision": self.inspect()["ui_tree_revision"]})

    def capture(self, leaf):
        result = self.run("bridge.capture@1", {"ui_tree_revision": self.inspect()["ui_tree_revision"]})
        path = self.raw / leaf
        shutil.copyfile(result["artifact"]["path"], path)
        return path

    def viewport(self):
        snapshot = self.observe()
        window = snapshot["ui_state"]["window"]
        matches = [r["hwnd"] for r in snapshot["tree"]["rows"] if r["source"] == "MSAA" and r["path"] == "0"
                   and r["root"] == window and r["nativeWindow"]
                   and r["windowClass"].startswith("Afx:") and r["windowClass"].endswith(":2b")]
        if len(matches) != 1 or snapshot["ui_state"]["modal_title"] is not None:
            raise ValueError("native workflow needs one observed VisualMine viewport")
        return matches[0]

    def invoke(self, action, argument=""):
        revision = self.slot.pipe.call(self._wire.Action.INSPECT).revision
        return self.slot.pipe.call(action, revision, argument)

    def viewport_input(self, view, verb, x=.5, y=.5):
        if self.invoke(self._wire.Action.INSPECT).modal:
            raise RuntimeError("a native modal owns input")
        self.slot.desktop.viewport_input(self.slot.pid, view, verb, x, y)
        self.record({"viewport": view, "verb": verb, "position": [x, y]})

    def await_ready(self, view=None):
        statuses = self._wire.Status
        escape = monotonic() + 2.5
        deadline = monotonic() + 15
        while monotonic() < deadline:
            status = self.invoke(self._wire.Action.PROBE)
            if status.status == statuses.OK:
                return
            if status.status not in (statuses.BUSY, statuses.STALE_UI_REVISION):
                raise RuntimeError(f"native workflow stopped before completion: {status}")
            if view is not None and monotonic() > escape:
                self.viewport_input(view, "escape")
                view = None
            sleep(.1)
        raise TimeoutError("native workflow did not become ready")

    def geometry(self, label):
        leaf = f"{self.tag}-{label}.json"
        path = self.slot.work / leaf
        if path.exists():
            raise FileExistsError(path)
        reply = self.invoke(self._wire.Action.TOPIC_GEOMETRY, leaf)
        if reply.status != self._wire.Status.OK or not path.is_file():
            raise RuntimeError(f"native topic geometry did not return a file: {reply}")
        result = self.raw / leaf
        shutil.copyfile(path, result)
        return json.loads(result.read_bytes())

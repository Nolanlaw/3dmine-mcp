"""Phase 2 stdio, JSON Schema, projection and read-only catalog contracts."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Barrier
from time import perf_counter
from timeit import repeat
from types import SimpleNamespace
from uuid import uuid4
from weakref import ref

from jsonschema import Draft202012Validator, ValidationError
import mcp.types as types
import pytest

from dmine_agent import __version__, mcp_server, surfaces
from dmine_agent.catalog_fts import Catalog
from dmine_agent.surfaces import ToolService, tool_output

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / ".wave1/catalog.sqlite"
CATALOG_SHA = "46faf1453fe8838297ed772500d984a98eb33186e7e305ff0c821bbf151f7218"
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
       "DMINE_NATIVE_RUNTIME": "0"}
HEAVY = {"mcp", "anyio", "pydantic", "starlette", "httpx", "jsonschema", "numpy", "scipy", "shapely",
         "pyproj", "matplotlib", "dmine_agent.sdk", "dmine_agent.headless", "dmine_agent.protocol_fsm",
         "dmine_agent.ledger", "dmine_agent.executors.py27_sandbox"}
INIT = {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "phase2", "version": "1"}}


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _request(method, identifier=1, **params):
    return {"jsonrpc": "2.0", "id": identifier, "method": method, "params": params}


def _wire(monkeypatch, service, *requests):
    lines = [item if isinstance(item, bytes) else _json(item).encode() for item in requests]
    monkeypatch.setattr(sys, "stdin", io.BytesIO(b"\n".join(lines) + b"\n"))
    output = io.StringIO()
    mcp_server.run_stdio_fast(service, output)
    return output.getvalue().encode("utf-8").splitlines()


@pytest.mark.parametrize("module", ["mcp_server", "surfaces", "cli"])
def test_independent_import_hygiene(module):
    code = f"""
import sys
from dmine_agent import {module}
if '{module}' == 'cli':
    for args, expected in [(['--help'], 0), (['--invalid'], 2)]:
        try:
            cli.main(args)
        except SystemExit as err:
            assert err.code == expected
        else:
            raise AssertionError(args)
loaded = {HEAVY!r}.intersection(sys.modules)
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-B", "-c", code], env=ENV, cwd=ROOT, check=True,
                   capture_output=True, timeout=15)


def test_discover_projections_stay_on_standard_library_path():
    code = f"""
from contextlib import closing
import sys
from types import SimpleNamespace
from dmine_agent.catalog_fts import Catalog
from dmine_agent.surfaces import ToolService
with closing(Catalog('.wave1/catalog.sqlite')) as catalog:
    service = ToolService(SimpleNamespace(catalog=catalog))
    for mode in ('full', 'summary', 'diagnostic', 'artifact_ref'):
        result = service.call('dmine_discover', dict(query='zoomback', output_mode=mode))
        assert result['status'] == 'ok', result
        assert result['data'].get('projection', 'full') == mode
loaded = {HEAVY!r}.intersection(sys.modules)
assert not loaded, loaded
"""
    proc = subprocess.run([sys.executable, "-B", "-c", code], env=ENV, cwd=ROOT, capture_output=True, timeout=15)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("native", [False, True])
def test_process_cold_start_and_eof(native):
    code = f"""
import sys
from dmine_agent import mcp_server
rc = mcp_server.main()
loaded = {HEAVY!r}.intersection(sys.modules)
assert not loaded, loaded
raise SystemExit(rc)
"""
    argv = [sys.executable, "-B", "-c", code, "--transport", "stdio"]
    if native:
        argv.append("--native")
    requests = [_request("initialize", **INIT), {"jsonrpc": "2.0", "method": "notifications/initialized"},
                _request("tools/list", str(uuid4()))]
    wire = "".join(_json(item) + "\n" for item in requests).encode()
    start = perf_counter()
    result = subprocess.run(argv, env=ENV, cwd=ROOT, input=wire, capture_output=True, timeout=15)
    elapsed = (perf_counter() - start) * 1000
    assert result.returncode == 0, result.stderr
    init, listing = result.stdout.splitlines()
    types.InitializeResult.model_validate(json.loads(init)["result"])
    assert len(types.ListToolsResult.model_validate(json.loads(listing)["result"]).tools) == 22
    assert len(listing) < 19600
    print(f"native={native}, launch through list and EOF {elapsed:.1f} ms, UUID tools/list {len(listing)} B")
    assert elapsed < 1200


def test_profiles_and_exact_registry():
    from dmine_agent.sdk import OPERATIONS

    assert tuple(OPERATIONS) == surfaces._OPERATION_NAMES
    assert {name: len(items) for name, items in surfaces.PROFILES.items()} == {
        "compact": 15, "hybrid": 22, "code_mode": 4}
    assert surfaces.list_bytes("hybrid") < 19600
    service = ToolService(None)
    projected = {item.name.removeprefix("dmine_") for item in service.tools.values()
                 if "output_mode" in item.input_schema["properties"]}
    assert projected == {"mesh_audit", "mesh_repair", "mdb_audit", "drillhole_composite",
                         "discover", "geostat_kriging", "swath_compare", "contour_normalize"}
    for name in projected:
        entry = service.tools["dmine_" + name]
        assert entry.input_schema["properties"]["output_mode"] == {
            "enum": ["full", "summary", "diagnostic", "artifact_ref"]}
        assert "output_mode" not in entry.input_schema["required"]
        assert "if" not in entry.descriptor()["outputSchema"]
        Draft202012Validator.check_schema(tool_output(entry.name))


@pytest.mark.parametrize("version", ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05", "unknown"])
def test_negotiation_and_notifications(monkeypatch, version):
    lines = _wire(monkeypatch, ToolService(None),
                  _request("initialize", 0, **(INIT | {"protocolVersion": version})),
                  {"jsonrpc": "2.0", "method": "notifications/initialized"},
                  {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": "none"}},
                  {"jsonrpc": "2.0", "method": "unknown"}, _request("ping", "活跃"))
    assert len(lines) == 2
    init, ping = map(types.JSONRPCResponse.model_validate_json, lines)
    assert init.id == 0 and ping.id == "活跃"
    types.InitializeResult.model_validate(init.result)
    assert init.result == {"protocolVersion": version if version != "unknown" else "2025-11-25",
                           "serverInfo": {"name": "3dmine-mcp", "version": __version__},
                           "instructions": mcp_server.SERVER_INSTRUCTIONS,
                           "capabilities": {"tools": {"listChanged": False}}}
    types.EmptyResult.model_validate(ping.result)
    assert ping.result == {}


def test_fast_stdio_official_models(monkeypatch):
    catalog = Catalog(CATALOG)
    service = ToolService(SimpleNamespace(catalog=catalog))
    call = service.call

    def invoke(name, arguments):
        if name == "fail":
            raise Exception("backend failure")
        return call(name, arguments)

    monkeypatch.setattr(service, "call", invoke)
    identifier = str(uuid4())
    with closing(catalog):
        lines = _wire(monkeypatch, service, _request("tools/list", identifier),
                      _request("tools/call", 1, name="dmine_discover", arguments={"query": "普通克里金"}),
                      _request("tools/call", 2, name="dmine_discover"),
                      _request("tools/call", 3, name="fail"),
                      _request("tools/call", 4, name="dmine_discover",
                               arguments={"query": "普通克里金", "output_mode": "summary"}))
    assert len(lines) == 5 and len(lines[0]) < 19600
    listing = types.JSONRPCResponse.model_validate_json(lines[0])
    assert listing.id == identifier and listing.result == {"tools": service.describe()}
    assert len(types.ListToolsResult.model_validate(listing.result).tools) == 22
    for index, line in enumerate(lines[1:], 1):
        response = types.JSONRPCResponse.model_validate_json(line)
        assert response.id == index
        result = types.CallToolResult.model_validate(response.result)
        envelope = result.structuredContent
        assert result.isError is (index in (2, 3))
        assert len(result.content) == 1 and result.content[0].text == _json(envelope)
        if index == 1:
            assert envelope["data"]["hits"][0]["key"] == "OrdinaryKriging"
        elif index == 4:
            assert envelope["data"]["projection"] == "summary"
        else:
            assert envelope["status"] == "error"
            assert envelope["data"]["code"] == ("VALIDATION_ERROR" if index == 2 else "INTERNAL_ERROR")
            assert envelope["data"]["retryable"] is False


def test_stdio_errors_and_recovery(monkeypatch):
    cases = [(b"{", -32700), (b"\xff", -32700), (b'{"x":NaN}', -32700), ([], -32600),
             ({"id": 1, "method": "ping"}, -32600), (_request("ping", False), -32600),
             (_request(1), -32600), (_request("absent"), -32601),
             (_request("ping") | {"params": []}, -32602), (_request("tools/list", cursor=3), -32602),
             (_request("initialize", **(INIT | {"protocolVersion": []})), -32602),
             (_request("initialize", **(INIT | {"clientInfo": []})), -32602),
             (_request("tools/call", name=[]), -32602), (_request("tools/call", name="x", arguments=[]), -32602)]
    lines = _wire(monkeypatch, ToolService(None), *(req for req, _ in cases), _request("ping", 42))
    assert len(lines) == len(cases) + 1
    for line, (req, code) in zip(lines[:-1], cases, strict=True):
        response = json.loads(line)
        expected_id = req.get("id") if isinstance(req, dict) and type(req.get("id")) in (str, int) else None
        assert response["jsonrpc"] == "2.0" and response["id"] == expected_id
        assert "result" not in response and response["error"]["code"] == code
        if expected_id is not None:
            types.JSONRPCError.model_validate(response)
        else:
            types.ErrorData.model_validate(response["error"])
    assert json.loads(lines[-1]) == {"jsonrpc": "2.0", "id": 42, "result": {}}


def test_list_exception_preserves_the_stream(monkeypatch):
    def fail():
        raise RuntimeError("unavailable")

    error, pong = _wire(monkeypatch, SimpleNamespace(describe=fail), _request("tools/list"), _request("ping", 2))
    assert types.JSONRPCError.model_validate_json(error).error.code == -32603
    assert types.JSONRPCResponse.model_validate_json(pong).id == 2


def test_stdio_error_codes_and_retry_flag(monkeypatch):
    from dmine_agent.executors.py27_sandbox import Py27SandboxError
    from dmine_agent.ledger import WriteConflict

    busy = sqlite3.OperationalError("busy")
    busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
    errors = {"PY27_UNAVAILABLE": Py27SandboxError("unavailable"), "PY27_ERROR": Py27SandboxError("failed"),
              "WRITE_CONFLICT": WriteConflict("stale"), "SQLITE_ERROR": busy,
              "PERMISSION_DENIED": PermissionError("asset"), "VALIDATION_ERROR": ValidationError("invalid"),
              "IO_ERROR": OSError("read"), "RUNTIME_ERROR": RuntimeError("runtime"),
              "INTERNAL_ERROR": Exception("internal")}

    def fail(name, arguments):
        raise errors[name]

    requests = [_request("tools/call", i, name=code) for i, code in enumerate(errors)]
    lines = _wire(monkeypatch, SimpleNamespace(call=fail), *requests)
    for line, (code, exc) in zip(lines, errors.items(), strict=True):
        result = types.CallToolResult.model_validate(json.loads(line)["result"])
        assert result.isError and result.structuredContent == json.loads(result.content[0].text)
        assert result.structuredContent == {"status": "error", "data": {
            "code": code, "message": str(exc), "retryable": exc is busy}}


_VERTICES = [[0, 0, 0], [1, 0, 0], [0.0, 1.0, 0.0]]
_TRIANGLE = {"vertices": _VERTICES, "faces": [[0, 1, 2]]}
_SAMPLES = {"points": _VERTICES, "grades": [1, 2.1, 3]}
_KRIGING = _SAMPLES | {"support": [[0.3, 0.3, 0]], "neighbors": 2,
                        "variogram": {"model": "spherical", "range": 2, "nugget": 0.1, "partial_sill": 1}}
_INPUTS = {
    "mesh_audit": _TRIANGLE, "mesh_repair": _TRIANGLE,
    "geostat_variogram": _SAMPLES | {"bins": 2, "model": "exponential"},
    "geostat_kriging": _KRIGING,
    "swath_compare": {"observed_xyz": _VERTICES, "estimated_xyz": _VERTICES,
                      "observed": [1, 2, 3], "estimated": [1, 2, 3], "bins": 3},
    "contour_normalize": {"vertices": [[0, 0], [1, 0], [0, 1]], "clockwise": False},
    "drillhole_composite": {"intervals": [{"start": 0, "end": 2, "grade": None}, {"start": 2, "end": 4}],
                            "length": 1},
    "resource_audit": {"blocks": [{"grade": 1.0}], "category": "test", "evidence": {"measured": True},
                       "grade_unit": "g/t", "standard": "JORC 2012", "cutoff": 1},
}


def _changes(key, value, schema):
    yield value | {"extra": 1}
    yield {k: v for k, v in value.items() if k != schema["required"][0]}
    yield value | {"output_mode": "other"}
    for field, prop in schema["properties"].items():
        if field not in value:
            continue
        current = value[field]
        for candidate in (True, 1.0, 1.5, -1, None, "bad", {}, []):
            yield value | {field: candidate}
        if isinstance(current, list):
            yield value | {field: tuple(current)}
            yield value | {field: [current[0]] * (prop["maxItems"] + 1)}
            if isinstance(current[0], list):
                yield value | {field: [current[0][:-1], *current[1:]]}
                yield value | {field: [current[0] + [0], *current[1:]]}
                for candidate in (0, -1, True, 1.0, 1.5, None, "1", math.nan, math.inf, -math.inf):
                    args = deepcopy(value)
                    args[field][-1][-1] = candidate
                    yield args
    if key == "geostat_kriging":
        for delta in ({"extra": 1}, {"model": "linear"}, {"range": True}, {"nugget": math.nan}):
            yield value | {"variogram": value["variogram"] | delta}
    if key == "drillhole_composite":
        for row in ({"start": 0}, {"start": 0, "end": 1, "extra": True}, {"start": 0, "end": 1, "grade": False}):
            yield value | {"intervals": [row]}
    if key == "resource_audit":
        yield value | {"blocks": [{"grades": [math.inf]}]}
        yield value | {"evidence": {"grades": (1, 2)}}
    if "bins" in value:
        for bins in (0, 1, 1000, 1001):
            yield value | {"bins": bins}


@pytest.mark.parametrize("key", _INPUTS)
def test_differential_fast_input(key):
    entry = ToolService(None).tools["dmine_" + key]
    reference = Draft202012Validator(entry.input_schema)
    clean = _INPUTS[key]
    assert entry._fast_input(clean)
    entry.validate_input(clean)
    for args in _changes(key, clean, entry.input_schema):
        fast = entry._fast_input(args)
        # Non-finite values are outside JSON. Compare the schema judgment
        # first, then check the additional transport constraint independently.
        valid = reference.is_valid(args)
        assert not fast or valid
        try:
            _json(args)
        except ValueError:
            assert not fast
            with pytest.raises((ValueError, ValidationError)):
                entry.validate_input(args)
            continue
        if valid:
            entry.validate_input(args)
        else:
            with pytest.raises(ValidationError):
                entry.validate_input(args)
    assert entry._input_validator is entry._input_validator


def test_integer_floats_and_output_normalization():
    service = ToolService(None)
    entry = service.tools["dmine_mesh_repair"]
    for index in (0, 1, 2, -1, True, 1.0, 1.5, math.nan, math.inf):
        data = {"faces": [[0, 1, index]]}
        args = _TRIANGLE | data
        fast = type(index) is int and index >= 0
        assert entry._fast_input(args) is fast and entry._fast_data(data) is fast
        envelope = {"status": "ok", "data": data}
        valid = Draft202012Validator(tool_output(entry.name)).is_valid(envelope)
        if valid:
            assert entry.validated_output("ok", data) == envelope
        else:
            with pytest.raises((ValueError, ValidationError)):
                entry.validated_output("ok", data)
    clean = {"faces": [[1, 2, 3]]}
    assert entry.validated_output("ok", clean)["data"] is clean
    assert entry.validated_output("ok", {"faces": [(1, 2, 3)]})["data"] == clean
    for broken in ({}, {"faces": []}, {"faces": [[0, 1, 2, 3]]}, {"faces": [[0, 1, 2]] * 12001},
                   clean | {"retryable": 1}, clean | {"metric": {"x": [math.nan]}},
                   clean | {"metric": math.inf}):
        assert not entry._fast_data(broken)
        with pytest.raises((ValidationError, ValueError)):
            entry.validated_output("ok", broken)
    assert entry._output_validator is entry._output_validator


def test_strict_projection_and_full_schemas():
    service = ToolService(None)
    for key in surfaces._PROJECTABLE:
        name = "dmine_" + key
        validator = Draft202012Validator(tool_output(name))
        for bad in ({}, {"projection": "full"}, {"projection": "unknown", "summary": {}},
                    {"projection": "artifact_ref", "artifact_ref": {}, "summary": {}},
                    {"projection": "summary", "summary": {}, "full_sha256": "x", "full_bytes": -1},
                    {"projection": "diagnostic", "summary": {}, "full_sha256": "a" * 64, "full_bytes": 1}):
            assert not validator.is_valid({"status": "ok", "data": bad})
            with pytest.raises(ValidationError):
                service.tools[name].validated_output("ok", bad)
    entry = service.tools["dmine_mesh_repair"]
    # A projection must never hide corrupt unprojected data.
    for data in ({"faces": [[False, 1, 2]]}, {"faces": [[1, 2, 3]], "x": math.inf}):
        service.tools[entry.name] = replace(entry, run=lambda _, **kw: data)
        for mode in surfaces._OUTPUT_MODES:
            result = service.call(entry.name, _TRIANGLE | {"output_mode": mode})
            assert result["status"] == "error" and result["data"]["code"] == "VALIDATION_ERROR"
    assert not service._artifacts


@pytest.mark.parametrize("mode", ["summary", "diagnostic", "artifact_ref"])
def test_projected_fast_check_matches_draft(mode):
    service = ToolService(None)
    tool = service.tools["dmine_mesh_repair"]
    schema = Draft202012Validator(tool_output(tool.name))
    projected = service._project({"faces": [[0, 1, 2]]}, mode)
    assert tool.validated_output("ok", projected)["data"] is projected
    alternatives = [projected | {"extra": 1}, projected | {"summary": []}]
    if mode == "artifact_ref":
        for delta in ({"sha256": "z" * 64}, {"bytes": True}, {"path": ""}, {"bytes": 1.0}):
            alternatives.append(projected | {"artifact_ref": projected["artifact_ref"] | delta})
    else:
        for delta in ({"full_bytes": False}, {"full_sha256": "a" * 63}, {"full_sha256": "b" * 64 + "\n"},
                      {"full_bytes": 1.0}, {"full_bytes": -1}):
            alternatives.append(projected | delta)
    if mode == "diagnostic":
        alternatives.extend([projected | {"previews": {"faces": [0] * 6}}, projected | {"bounds": None}])
    for data in alternatives:
        assert not surfaces._PROJECTION_CHECKS[mode](data)
        envelope = {"status": "blocked", "data": data}
        if schema.is_valid(envelope):
            assert tool.validated_output("blocked", data) == envelope
        else:
            with pytest.raises(ValidationError):
                tool.validated_output("blocked", data)


def _mesh(tool):
    if tool == "dmine_mesh_repair":
        # 3,000 disjoint, outward-facing unit tetrahedra.
        vertices, faces = [], []
        for i in range(3000):
            x = 2 * i
            vertices.extend([[x, 0, 0], [x + 1, 0, 0], [x, 1, 0], [x, 0, 1]])
            a = 4 * i
            faces.extend([[a, a + 2, a + 1], [a, a + 1, a + 3],
                          [a + 1, a + 2, a + 3], [a + 2, a, a + 3]])
    else:
        # An open strip with inconsistent winding gives a large real defect report.
        vertices = [[i // 2, i % 2, 0] for i in range(12002)]
        faces = [[i, i + 1, i + 2] for i in range(12000)]
    return {"vertices": vertices, "faces": faces}


def _elapsed(fn, number, repetitions=3):
    return min(repeat(fn, number=number, repeat=repetitions)) / number


def test_12000_face_validation_speed():
    entry = ToolService(None).tools["dmine_mesh_repair"]
    args = _mesh(entry.name)
    data = {"faces": args["faces"]}
    envelope = {"status": "ok", "data": data}
    assert entry._fast_input(args) and entry._fast_data(data)
    for direction, reference, fast in [
        ("input", lambda: entry._input_validator.validate(args), lambda: entry.validate_input(args)),
        ("output", lambda: entry._output_validator.validate(envelope), lambda: entry.validated_output("ok", data)),
    ]:
        baseline = _elapsed(reference, 1, 2)
        optimized = _elapsed(fast, 10)
        speed = baseline / optimized
        print(f"{direction} validation {baseline * 1000:.3f} -> {optimized * 1000:.3f} ms, {speed:.1f}x")
        assert speed >= (13 if os.environ.get("CI") else 40)


@pytest.mark.parametrize(("name", "status", "key"), [
    ("dmine_mesh_repair", "ok", "faces"), ("dmine_mesh_audit", "blocked", "open_edges"),
])
def test_12000_face_wire_projections(monkeypatch, name, status, key):
    args = _mesh(name)
    service = ToolService(None)
    entry = service.tools[name]
    identifier = str(uuid4())
    legacy = json.loads(_json({"status": status, "data": entry.run(None, **args)}))
    modes = [None, "full", "summary", "diagnostic", "artifact_ref"]
    requests = [_request("tools/call", identifier, name=name,
                         arguments=args if mode is None else args | {"output_mode": mode}) for mode in modes]
    lines = _wire(monkeypatch, service, *requests)
    assert len(lines) == len(modes) and lines[0] == lines[1]
    outputs = {}
    for mode, line in zip(modes, lines, strict=True):
        response = types.JSONRPCResponse.model_validate_json(line)
        result = types.CallToolResult.model_validate(response.result)
        assert not result.isError and response.id == identifier
        assert result.structuredContent["status"] == status
        assert result.content[0].text == _json(result.structuredContent)
        Draft202012Validator(tool_output(name)).validate(result.structuredContent)
        outputs[mode] = result.structuredContent["data"]
    original = outputs["full"]
    assert _json(legacy["data"]) == _json(original) and "projection" not in original
    payload = json.dumps(original, ensure_ascii=False, allow_nan=False, sort_keys=True,
                         separators=(",", ":")).encode()
    digest = hashlib.sha256(payload).hexdigest()
    for mode in ("summary", "diagnostic", "artifact_ref"):
        projected = outputs[mode]
        assert projected["projection"] == mode
        assert projected["summary"][key + "_count"] == len(original[key])
        assert key not in projected["summary"]
        assert projected["summary"] == outputs["summary"]["summary"]
        if mode != "artifact_ref":
            assert (projected["full_bytes"], projected["full_sha256"]) == (len(payload), digest)
        if status == "blocked":
            assert projected["summary"]["ok"] is False and projected["summary"]["surface_area"] == 6000
    diag = outputs["diagnostic"]
    assert diag["previews"][key] == original[key][:5]
    assert diag["bounds"][key]["0"] == {"min": min(row[0] for row in original[key]),
                                       "max": max(row[0] for row in original[key])}
    handle = outputs["artifact_ref"]["artifact_ref"]
    assert handle == {"sha256": digest, "bytes": len(payload), "path": "memory://" + digest}
    assert service.get_artifact(handle["sha256"]) == payload
    assert json.loads(service.get_artifact(digest)) == original
    sizes = list(map(len, lines))
    ratios = [sizes[0] / n for n in sizes[2:]]
    print(f"{name} UUID MCP bytes {sizes[1:]}, summary/diagnostic/artifact ratios {ratios}")
    assert min(ratios) >= 100
    if name == "dmine_mesh_repair":
        assert ratios[0] >= 500 and ratios[2] >= 500


@pytest.mark.parametrize("key", ["drillhole_composite", "geostat_kriging", "swath_compare", "contour_normalize"])
def test_numerical_projections(key):
    service = ToolService(None)
    name = "dmine_" + key
    args = _INPUTS[key]
    original = service.call(name, args)
    assert original["status"] == "ok", original
    diagnostic = service.call(name, args | {"output_mode": "diagnostic"})["data"]
    assert diagnostic["projection"] == "diagnostic"
    for label, preview in diagnostic["previews"].items():
        values = original["data"]
        for field in label.split("."):
            values = values[field]
        assert preview == values[:5]
    if key == "geostat_kriging":
        kriging = original["data"]["ordinary_kriging"]
        summary = diagnostic["summary"]["ordinary_kriging"]
        assert summary["estimate"] == kriging["estimate"]
        assert summary["weights_count"] == summary["indices_count"] == len(kriging["weights"])
        assert "weights" not in summary
    if key == "swath_compare":
        assert all(diagnostic["previews"][axis] == original["data"][axis][:5] for axis in "XYZ")
    assert service.call(name, args | {"output_mode": "other"})["status"] == "error"


def test_mdb_grouped_projections(monkeypatch):
    from dmine_agent.headless import mdb_drillhole

    # Keep the transport test independent of the machine's Access ODBC driver.
    sample = [{"md": n, "grade": n / 10} for n in range(20)]
    data = {"row_counts": {"化验表": 20}, "blocked": True, "sentinel_count": 1,
            **{key: {"ZK1": sample, "ZK2": sample} for key in ("composites", "survey_stations", "traces")}}
    monkeypatch.setattr(mdb_drillhole, "audit_mdb", lambda path: data)
    service = ToolService(SimpleNamespace(path_for=lambda *args: "virtual.mdb"))
    projected = service.call("dmine_mdb_audit", {"ref": "registered", "output_mode": "diagnostic"})
    assert projected["status"] == "blocked"
    result = projected["data"]
    assert result["summary"]["row_counts"] == data["row_counts"]
    assert result["summary"]["sentinel_count"] == 1
    for key in ("composites", "survey_stations", "traces"):
        assert result["summary"][key + "_count"] == 2 and result["summary"][key + "_rows"] == 40
        assert result["previews"][key] == [{"hole": "ZK1", "row": row} for row in sample[:5]]
        assert result["bounds"][key]["md"] == {"min": 0, "max": 19}


def test_artifact_lru_byte_limit_and_session_isolation():
    with closing(Catalog(CATALOG)) as catalog:
        service = ToolService(SimpleNamespace(catalog=catalog))
        service._MAX_ARTIFACTS = 2

        def put(query):
            result = service.call("dmine_discover", {"query": query, "output_mode": "artifact_ref"})
            return result["data"]["artifact_ref"]["sha256"]

        a, b = put("zoomback"), put("普通克里金")
        total = service._artifact_bytes
        assert put("zoomback") == a and service._artifact_bytes == total
        c = put("模型")
        assert json.loads(service.get_artifact(a))["hits"]
        with pytest.raises(KeyError):
            service.get_artifact(b)
        with pytest.raises(KeyError):
            ToolService(None).get_artifact(c)
        service._MAX_ARTIFACTS = 32
        service._MAX_BYTES = total
        assert put("普通克里金") == b
        assert service._artifact_bytes <= total
        with pytest.raises(KeyError):
            service.get_artifact(c)
        service._MAX_BYTES = 1
        error = service.call("dmine_discover", {"query": "模型", "output_mode": "artifact_ref"})
        assert error["status"] == "error" and error["data"]["code"] == "VALIDATION_ERROR"


def _catalog_integrity():
    assert hashlib.sha256(CATALOG.read_bytes()).hexdigest() == CATALOG_SHA
    assert not any(Path(str(CATALOG) + ext).exists() for ext in ("-wal", "-shm", "-journal"))
    with closing(sqlite3.connect(CATALOG.as_uri() + "?mode=ro", uri=True)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)


@pytest.fixture
def catalog():
    _catalog_integrity()
    try:
        with closing(Catalog(CATALOG)) as catalog:
            yield catalog
    finally:
        _catalog_integrity()


def test_catalog_recall_and_frozen_rank(catalog):
    cases = json.loads((ROOT / "data/catalog-top5.json").read_bytes())
    suite = json.loads((ROOT / "benchmarks/suites/protocol_30.json").read_bytes())
    protocol = [case for case in suite["cases"] if case["check"] == "catalog"]
    assert (len(cases), len(protocol)) == (25, 11)
    ordered = []
    for case in cases + protocol:
        keys = [r["key"] for r in catalog.search(case["query"], 5, case.get("kind"))]
        assert set(case.get("expected", case.get("expected_keys"))) <= set(keys)
        ordered.append(keys)
    assert hashlib.sha256(json.dumps(ordered).encode()).hexdigest() == (
        "1f1f99cea37418051c85fdc97f926a07122632a448636974cf7eda2baefaa39a")
    with closing(catalog._connect()) as db:
        docs = db.execute("""SELECT kind,key,title FROM docs WHERE kind IN
                          ('command','pyd_class','python_enum','alias') ORDER BY id""").fetchall()
    counts = Counter()
    ranked = []
    for kind, key, title in docs:
        hits = [r["key"] for r in catalog.search(title.lower(), kind=kind)]
        assert key in hits, (kind, key, hits)
        if kind == "command":
            suffix = title.split("::", 1)[1].lower()
            assert key in [r["key"] for r in catalog.search(suffix, kind=kind)]
        counts[kind] += 1
        ranked.append([r["key"] for r in catalog.search(title, kind=kind)])
    assert counts == {"command": 753, "pyd_class": 96, "python_enum": 59, "alias": 37}
    assert hashlib.sha256(json.dumps(ranked).encode()).hexdigest() == (
        "9d677cb87f5e560394668d39be84676a5ec3ed793d164d8e2496c4dafd933c54")


def test_lru_isolation_and_reader_reuse(catalog):
    assert catalog._names is None
    catalog.metadata()["command"] = -1
    assert catalog.metadata()["command"] == 753
    assert catalog._names is None
    reader, = catalog._connections
    assert reader.execute("PRAGMA query_only").fetchone()[0] == 1
    statements = []
    reader.set_trace_callback(statements.append)
    title = "AppServerM0::ZoomBack"
    catalog.search("zoomback")[0]["key"] = "changed"
    catalog.document("command", title)["title"] = "changed"
    assert catalog._names is not None
    statements.clear()
    assert catalog.search("zoomback")[0]["key"] == title
    assert catalog.document("command", title)["title"] == title
    assert catalog.metadata()["command"] == 753 and not statements
    assert catalog.search("zoomback", kind="alias") == []
    assert len(catalog.search("模型", 1)) == 1 and len(catalog.search("模型", 2)) == 2
    with pytest.raises(KeyError):
        catalog.document("command", "does-not-exist")
    with pytest.raises(ValueError):
        catalog.search("zoomback", True)
    keys = [r[0] for r in reader.execute("SELECT key FROM docs WHERE kind='command' ORDER BY id LIMIT 257")]
    for key in keys[:256]:
        catalog.search(key)
    assert len(catalog._searches) == 256
    catalog.search(keys[0])
    catalog.search(keys[256])
    assert (keys[0], 5, None) in catalog._searches and (keys[1], 5, None) not in catalog._searches
    for key in keys[:128]:
        catalog.document("command", key)
    catalog.document("command", keys[0])
    catalog.document("command", keys[128])
    assert len(catalog._documents) == 128
    assert ("command", keys[0]) in catalog._documents and ("command", keys[1]) not in catalog._documents
    assert catalog._connections == {reader}
    assert not any("lower(title)=" in sql for sql in statements)
    assert not any("SELECT title,key,kind FROM docs" in sql for sql in statements)


@pytest.mark.parametrize("field", ["st_size", "st_mtime_ns"])
def test_fingerprint_releases_readers_without_touching_catalog(catalog, field):
    catalog.metadata()
    catalog.search("zoomback")
    catalog.document("command", "AppServerM0::ZoomBack")
    old, = catalog._connections
    # Simulate a previous generation. The on-disk catalog must never be touched.
    previous = dict(zip(("st_mtime_ns", "st_size"), catalog._fingerprint, strict=True))
    previous[field] -= 1
    catalog._fingerprint = tuple(previous.values())
    assert catalog.metadata()["command"] == 753
    assert not catalog._searches and not catalog._documents and catalog._names is None
    with pytest.raises(sqlite3.ProgrammingError):
        old.execute("SELECT 1")
    assert catalog.search("zoomback")[0]["key"] == "AppServerM0::ZoomBack"


def test_concurrent_readers_close_and_finalizer(catalog):
    barrier = Barrier(6)

    def reader(index):
        barrier.wait(timeout=10)
        title = "AppServerM0::ZoomBack"
        for _ in range(10):
            rows = catalog.search("模型", limit=index + 1)
            assert len(rows) == index + 1 and rows[0]["title"] != "modified"
            rows[0]["title"] = "modified"
            assert catalog.document("command", title)["key"] == title
        return catalog._local.db

    with ThreadPoolExecutor(max_workers=6) as pool:
        connections = set(pool.map(reader, range(6)))
    assert len(connections) == 6 and connections == catalog._connections
    catalog.close()
    catalog.close()
    for db in connections:
        with pytest.raises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")

    other = Catalog(CATALOG)
    other.search("zoomback")
    db, = other._connections
    weak = ref(other)
    del other
    gc.collect()
    assert weak() is None
    with pytest.raises(sqlite3.ProgrammingError):
        db.execute("SELECT 1")


def test_hot_queries_versus_warm_uncached_fts(catalog):
    queries = ("zoomback", "ordinarykriging", "模型", "矿体", "钻孔")
    expected = [catalog.search(q) for q in queries]
    db, = catalog._connections

    def uncached():
        # Same reader and spelling index. Only bypass the result LRU.
        return [catalog._search(db, q, 5, None) for q in queries]

    def hot():
        return [catalog.search(q) for q in queries]

    assert expected == uncached() == hot()
    plain = _elapsed(uncached, 20) / len(queries)
    cached = _elapsed(hot, 100) / len(queries)
    print(f"FTS5 warm {plain * 1e6:.2f} -> hot {cached * 1e6:.2f} us, {plain / cached:.1f}x")
    assert plain / cached >= 10

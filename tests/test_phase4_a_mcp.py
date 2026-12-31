"""Phase 4A service contracts and bounded stdio / ASGI request handling."""

import asyncio
from contextlib import asynccontextmanager, closing
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

import httpx
from jsonschema import Draft202012Validator, ValidationError
import numpy as np
import pytest

from dmine_agent import cli, mcp_server, surfaces
from dmine_agent.sdk import DEFAULT_CATALOG, Workspace
from dmine_agent.surfaces import ToolService, error_envelope


ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
POINTS = [[0, 0, 0], [1, 0, 0], [0.0, 1.0, 0.0]]
SAMPLES = {"points": POINTS, "grades": [1, 2.1, 3]}
FACES = [[0., 2., 1.], [0., 1., 3.], [1., 2., 3.], [2., 0., 3.]]
ADDRESS = "http://127.0.0.1:8765"
HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}


def _request(method="ping", identifier=1, **params):
    return {"jsonrpc": "2.0", "id": identifier, "method": method, "params": params}


def test_lazy_listing_and_descriptor_budget():
    script = """
import sys
from dmine_agent import mcp_server, surfaces
assert mcp_server.main() == 0
for name in ('numpy','scipy','jsonschema','pyproj','mcp','hashlib','sqlite3','dataclasses',
             'typing','dmine_agent.sdk','dmine_agent.executors.ports'):
    assert name not in sys.modules, name
"""
    payload = json.dumps(_request("tools/list", str(uuid4()))).encode() + b"\n"
    process = subprocess.run([sys.executable, "-B", "-c", script], input=payload, capture_output=True,
                             cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, timeout=15)
    assert process.returncode == 0, process.stderr
    assert len(process.stdout.rstrip()) < 20000
    assert len(json.loads(process.stdout)["result"]["tools"]) == 22
    assert surfaces.list_bytes("hybrid") < 19600
    assert {p: len(tools) for p, tools in surfaces.PROFILES.items()} == {
        "compact": 15, "hybrid": 22, "code_mode": 4}


def test_descriptor_mutations_do_not_escape():
    service = ToolService(None)
    original = service.describe()
    for _ in range(2):
        tools = service.describe()
        tools[1]["inputSchema"]["properties"]["limit"]["minimum"] = -1
        tools[1]["outputSchema"]["properties"]["data"]["properties"]["hits"]["items"].clear()
        tools[0]["outputSchema"]["required"].clear()
        assert service.describe() == original == ToolService(None).describe()
        assert service.tools["dmine_discover"].input_schema["properties"]["limit"]["minimum"] == 1


@pytest.fixture
def discovery_catalog(tmp_path):
    """Keep the real FTS reader and tenant paths executable on a vendor-free checkout."""
    if DEFAULT_CATALOG.is_file():
        return DEFAULT_CATALOG
    path = tmp_path / "discovery.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE docs (id INTEGER PRIMARY KEY, key, kind, title, body, source)")
        db.execute("CREATE VIRTUAL TABLE search USING fts5(title, body)")
        for index in (1, 2):
            db.execute("INSERT INTO docs VALUES (?, ?, 'help', '矿', 'sample', 'fixture')",
                       (index, f"item{index}"))
            db.execute("INSERT INTO search(rowid, title, body) VALUES (?, '矿', 'sample')", (index,))
    return path


@pytest.mark.parametrize(("name", "args"), [
    ("discover", {"query": "矿", "limit": 1.0}),
    ("capability", {"ttl": 1.0, "scopes": ["native.header@1"]}),
    ("crs_check", {"reference": {"horizontal_crs_epsg": 4528.0}}),
    ("mesh_repair", {"vertices": POINTS + [[0, 0, 1]], "faces": FACES}),
    ("geostat_variogram", SAMPLES | {"bins": 2.0}),
    ("geostat_kriging", SAMPLES | {"support": [[.3, .3, 0]], "neighbors": 2.0,
                                  "variogram": {"model": "spherical", "range": 2,
                                                "nugget": 0.1, "partial_sill": 1}}),
])
def test_integer_floats_reach_real_handlers(tmp_path, name, args, discovery_catalog):
    before = json.dumps(args)
    with Workspace(tmp_path, catalog=discovery_catalog) as workspace:
        service = ToolService(workspace)
        entry = service.tools["dmine_" + name]
        Draft202012Validator(entry.input_schema).validate(args)
        entry.validate_input(args)
        result = service.call(entry.name, args)
        assert result["status"] == "ok", result
        if name == "discover":
            assert len(result["data"]["hits"]) == 1
        assert json.dumps(args) == before


def test_plan_normalization_only_follows_schema():
    plan = {"schema": "3dmine-plan/v2", "expected_generation": 0.0, "capability_token": "token",
            "operation_id": "one", "nodes": [{"id": "n", "op": "native.header@1", "inputs": {"foo": 1.0}}],
            "spatial_reference": {"horizontal_crs_epsg": 4528.0, "axis_order": "E_N_Z_UP",
                                  "xy_unit": "metre", "z_unit": "metre"}}
    received = []

    def run(value):
        received.append(value)
        return {"status": "ok", "operation_id": "one", "order": ["n"], "cache_keys": {}}

    service = ToolService(SimpleNamespace(run=run))
    assert service.call("dmine_plan_run", {"plan": plan})["status"] == "ok"
    actual, = received
    assert type(actual["expected_generation"]) is type(actual["spatial_reference"]["horizontal_crs_epsg"]) is int
    assert type(actual["nodes"][0]["inputs"]["foo"]) is float
    assert type(plan["expected_generation"]) is type(plan["spatial_reference"]["horizontal_crs_epsg"]) is float
    entry = service.tools["dmine_plan_run"]
    for bad in (False, True, .5):
        args = {"plan": plan | {"expected_generation": bad}}
        assert not Draft202012Validator(entry.input_schema).is_valid(args)
        with pytest.raises(ValidationError):
            entry.validate_input(args)
        assert service.call(entry.name, args)["data"]["code"] == "VALIDATION_ERROR"
    assert len(received) == 1


def test_depth_and_nonfinite_numbers_are_blocked_before_dispatch():
    nested = {}
    for _ in range(1500):
        nested = {"list": [nested]}
    service = ToolService(None)
    name = "dmine_resource_audit"
    invoked = []
    service.tools[name] = replace(service.tools[name], run=lambda *a, **k: invoked.append(k))
    for invalid in (nested, np.float32("nan"), np.float64("inf"), -np.float32("inf")):
        assert not surfaces._plain_json(invalid)
        with pytest.raises(ValueError, match="depth|finite"):
            surfaces._require_finite(invalid)
        args = {"blocks": [{"grade": 1.0}], "category": "test", "evidence": {"raw": invalid},
                "grade_unit": "g/t", "standard": "JORC 2012", "cutoff": 1}
        result = service.call(name, args)
        assert result["data"]["code"] == "VALIDATION_ERROR"
    assert not invoked
    surfaces._require_finite([True, 0, np.float32(.125), 10**1000])


@pytest.mark.parametrize(("tool", "kind", "filename", "module", "handler", "reply"), [
    ("mdb_audit", "mdb", "data.mdb", "mdb_drillhole", "audit_mdb",
     {"row_counts": {}, "traces": {}, "composites": {}}),
    ("native_header", "native", "data.blk", "blk_parser", "audit_native",
     {"format": "native", "file_bytes": 6, "decode_scope": "header"}),
    ("block_text_stats", "block_text", "data.csv", "blk_parser", "block_text_stats",
     {"rows": 1, "statistics": {}}),
    ("dxf_audit", "dxf", "data.dxf", "crs_guard", "audit_dxf", {"encoding": "ascii", "insunits": 6, "crs": {}}),
])
def test_registered_asset_copied_and_verified(tmp_path, monkeypatch, tool, kind, filename, module, handler, reply):
    source = tmp_path / filename
    source.write_bytes(b"frozen")
    snapshots = []

    def reader(path, *args, **kwargs):
        snapshots.append(path)
        source.write_bytes(b"replacement")
        assert path != source and path.name == filename
        assert path.read_bytes() == b"frozen"
        return reply

    monkeypatch.setattr(f"dmine_agent.headless.{module}.{handler}", reader)
    with Workspace(tmp_path) as workspace:
        service = ToolService(workspace)
        ref = workspace.register(filename, kind)
        params = {"ref": ref}
        if kind == "dxf":
            params["reference"] = {"horizontal_crs_epsg": 4528}
        normal = service.call("dmine_" + tool, params)
        assert normal["status"] == "ok", normal
        assert len(snapshots) == 1 and not snapshots[0].parent.exists()
        source.write_bytes(b"frozen")
        resolve = workspace.path_for

        def replace_after_resolution(key, category):
            path = resolve(key, category)
            path.write_bytes(b"swapped")
            return path

        monkeypatch.setattr(workspace, "path_for", replace_after_resolution)
        rejected = service.call("dmine_" + tool, params)
        assert rejected["data"]["code"] == "PERMISSION_DENIED"
        assert "changed" in rejected["data"]["message"] and len(snapshots) == 1

        monkeypatch.setattr(workspace, "path_for", resolve)
        source.write_bytes(b"frozen")
        copy = shutil.copyfile

        def replace_during_copy(src, dest):
            copy(src, dest)
            replacement = tmp_path / "other"
            replacement.write_bytes(b"replaced after copy")
            replacement.replace(src)

        monkeypatch.setattr(shutil, "copyfile", replace_during_copy)
        rejected = service.call("dmine_" + tool, params)
        assert rejected["data"]["code"] == "PERMISSION_DENIED" and len(snapshots) == 1


def test_error_redaction_retryability_and_artifact_id_bound():
    busy = sqlite3.OperationalError("busy")
    busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
    assert error_envelope(busy)["data"] == {"code": "SQLITE_ERROR", "message": "busy", "retryable": True}
    fault = PermissionError("cannot open 'C:\\Users\\name\\secret.doc' or E:/private/assets\n" + "x" * 65536)
    fault.saga = {"state": "OUTCOME_UNKNOWN"}
    data = error_envelope(fault)["data"]
    assert data["code"] == "PERMISSION_DENIED" and not data["retryable"] and data["saga"] == fault.saga
    assert len(data["message"]) <= 512 and "cannot open" in data["message"]
    assert all(text not in data["message"] for text in ("C:", "E:", "secret.doc", "private"))
    logical = "work://copy/model.blk failed checks"
    assert error_envelope(ValueError(logical))["data"]["message"] == logical
    service = ToolService(None)
    for invalid in ("x" * 65536, "\0" * 64):
        with pytest.raises(KeyError) as caught:
            service.get_artifact(invalid)
        assert len(str(caught.value)) <= 128
    with pytest.raises(TypeError):
        service.get_artifact([])


def test_stdio_12_mib_drains_then_12000_faces_and_ping(monkeypatch):
    class Input(io.BytesIO):
        def readline(self, size=-1):
            assert 0 < size <= mcp_server.MAX_STDIO_LINE_BYTES + 1
            return super().readline(size)

    service = ToolService(None)
    key = "dmine_mesh_repair"
    service.tools[key] = replace(service.tools[key], run=lambda _, **kw: {"faces": kw["faces"]})
    args = {"vertices": POINTS, "faces": [[0, 1, 2]] * 12000}
    mesh = _request("tools/call", 2, name=key, arguments=args, _meta={"payload": "x" * MIB})
    payload = json.dumps(mesh).encode()
    assert MIB < len(payload) < 2 * MIB
    large = b'{"jsonrpc":"2.0","method":"ping","id":1,"params":{"x":"' + b"x" * (12 * MIB) + b'"}}'
    monkeypatch.setattr(sys, "stdin", Input(b"\n".join([large, payload, json.dumps(_request("ping", 3)).encode()])))
    output = io.StringIO()
    mcp_server.run_stdio_fast(service, output)
    refusal, accepted, pong = map(json.loads, output.getvalue().splitlines())
    assert refusal["id"] is None and "too large" in refusal["error"]["message"]
    assert accepted["id"] == 2 and not accepted["result"]["isError"]
    assert len(accepted["result"]["structuredContent"]["data"]["faces"]) == 12000
    assert pong == {"jsonrpc": "2.0", "id": 3, "result": {}}


def test_configured_stdio_limit_counts_utf8(monkeypatch):
    monkeypatch.setenv("DMINE_MAX_STDIO_BYTES", "100")
    request = json.dumps(_request(identifier="矿" * 20), ensure_ascii=False)
    assert len(request) < 100 < len(request.encode())
    monkeypatch.setattr(sys, "stdin", io.StringIO(request + "\n" + json.dumps(_request()) + "\n"))
    output = io.StringIO()
    mcp_server.run_stdio_fast(ToolService(None), output)
    failure, success = map(json.loads, output.getvalue().splitlines())
    assert "error" in failure and success["result"] == {}


@asynccontextmanager
async def _client(app):
    incoming, outgoing = asyncio.Queue(), asyncio.Queue()
    task = asyncio.create_task(app({"type": "lifespan", "asgi": {"version": "3.0"}, "state": {}},
                                   incoming.get, outgoing.put))
    await incoming.put({"type": "lifespan.startup"})
    assert (await asyncio.wait_for(outgoing.get(), 10))["type"] == "lifespan.startup.complete"
    try:
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 53000))
        async with httpx.AsyncClient(transport=transport, base_url=ADDRESS, headers=HEADERS) as client:
            yield client
    finally:
        await incoming.put({"type": "lifespan.shutdown"})
        assert (await asyncio.wait_for(outgoing.get(), 10))["type"] == "lifespan.shutdown.complete"
        await asyncio.wait_for(task, 10)


def _bearer(secret):
    return {"Authorization": "Bearer " + secret}


def test_http_bearer_content_length_and_chunk_limits(monkeypatch):
    monkeypatch.setenv("DMINE_HTTP_TOKEN", "right")
    app = mcp_server.http_app(mcp_server.make_server(ToolService(None)), 8765)

    async def chunks():
        yield b"x" * (5 * MIB)
        yield b"y" * (4 * MIB)
        pytest.fail("consumed an extra chunk after overflow")

    async def run():
        async with _client(app) as client:
            valid = _bearer("right")
            duplicate = list(valid.items()) * 2
            for headers in ({}, _bearer("wrong"), {"Authorization": "bearer right"}, duplicate):
                denied = await client.post("/mcp", headers=headers, json=_request())
                assert denied.status_code == 401 and denied.headers["www-authenticate"] == "Bearer"
            invalid = await client.post("/mcp", headers=valid | {"Origin": "https://bad.invalid"}, json=_request())
            assert invalid.status_code == 403
            response = await client.post("/mcp", headers=valid, content=b"x" * (20 * MIB))
            assert response.status_code == 413
            streamed = await client.post("/mcp", headers=valid, content=chunks())
            assert streamed.status_code == 413
            lied = await client.post("/mcp", headers=valid | {"Content-Length": "1"}, content=chunks())
            assert lied.status_code == 413
            pong = await client.post("/mcp", headers=valid, json=_request())
            assert pong.status_code == 200 and pong.json()["result"] == {}

    asyncio.run(run())


def test_http_configured_budget_and_isolated_authenticated_tenants(tmp_path, monkeypatch, discovery_catalog):
    registry = {}
    monkeypatch.setenv("DMINE_MAX_HTTP_BYTES", "1024")

    def factory(principal):
        assert principal not in registry
        service = ToolService(Workspace(tmp_path, name=principal, catalog=discovery_catalog))
        registry[principal] = service
        return service

    app = mcp_server.http_app(mcp_server.make_server(ToolService(None)), 8765,
                              auth_token={"A": "alice", "B": "bob"}, tenant_service_factory=factory)

    async def call(client, secret, name, **arguments):
        request = _request("tools/call", name="dmine_" + name, arguments=arguments)
        headers = _bearer(secret) | {"X-Tenant": "alice"}
        response = await client.post("/mcp", json=request, headers=headers)
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert not result["isError"], result
        return result["structuredContent"]["data"]

    async def run():
        async with _client(app) as client:
            denied = await client.post("/mcp", json=_request(), headers=_bearer("unregistered"))
            assert denied.status_code == 401
            large = await client.post("/mcp", content=b"x" * 1025, headers=_bearer("A"))
            assert large.status_code == 413 and not registry
            first, second = await asyncio.gather(call(client, "A", "status"), call(client, "B", "status"))
            assert (first["workspace"], second["workspace"]) == ("alice", "bob")
            artifact = await call(client, "A", "discover", query="矿", output_mode="artifact_ref")
            key = artifact["artifact_ref"]["sha256"]
            assert registry["alice"].get_artifact(key)
            with pytest.raises(KeyError):
                registry["bob"].get_artifact(key)
            assert registry["alice"].workspace is not registry["bob"].workspace
            assert registry["alice"].workspace._authority is not registry["bob"].workspace._authority

    asyncio.run(run())
    assert all(not service.workspace.catalog._connections for service in registry.values())


def test_cli_and_mcp_pass_token_without_starting_a_listener(monkeypatch):
    args = []
    monkeypatch.setattr(mcp_server, "serve_http", lambda parsed: args.append(parsed) or 0)
    assert cli.main(["serve", "--auth-token", "secret"]) == 0
    assert mcp_server.main(["--transport", "streamable-http", "--auth-token", "secret"]) == 0
    assert [entry.auth_token for entry in args] == ["secret", "secret"]

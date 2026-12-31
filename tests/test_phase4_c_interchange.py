"""Dependency, cold-import and streaming block oracles for Phase 4."""

import ast
import csv
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from dmine_agent.headless import blk_parser as blocks
from dmine_agent.interchange import _common, decode_json, digest, json_bytes


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "dmine_agent"


def _source(path):
    return ast.parse(path.read_text(encoding="utf-8-sig"))


def _dependencies(module, path):
    package = module if path.stem == "__init__" else module.rpartition(".")[0]
    for node in ast.walk(_source(path)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            yield base
            yield from (base + "." + item.name for item in node.names)


def test_interchange_has_no_static_cycle_including_local_imports():
    modules = {}
    for path in (SOURCE / "interchange").rglob("*.py"):
        name = ".".join(path.relative_to(SOURCE.parent).with_suffix("").parts).removesuffix(".__init__")
        modules[name] = path
    graph = {name: set(_dependencies(name, path)).intersection(modules) for name, path in modules.items()}
    assert "dmine_agent.interchange" not in graph["dmine_agent.interchange.formats"]
    assert "dmine_agent.interchange._common" in graph["dmine_agent.interchange.formats"]
    assert set(TopologicalSorter(graph).static_order()) == modules.keys()
    assert (decode_json, digest, json_bytes) == (_common.decode_json, _common.digest, _common.json_bytes)


def _route_sources():
    yield from (SOURCE / "interchange").rglob("*.py")
    for name in ("mesh_firewall", "spatial_bvh", "topic_audit", "modeling", "blk_parser", "crs_guard"):
        yield SOURCE / "headless" / (name + ".py")
    for name in ("_blocks", "_mesh", "_topics", "_spatial"):
        yield from (SOURCE / "headless" / name).glob("*.py")


def test_route_imports_are_used_and_geometry_consumers_use_shared_api():
    for path in _route_sources():
        tree = _source(path)
        used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
                used.update(ast.literal_eval(node.value))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for alias in node.names:
                assert (alias.asname or alias.name.partition(".")[0]) in used, (path, node.lineno, alias.name)
                if (getattr(node, "module", "") or "").endswith("mesh_firewall"):
                    assert not alias.name.startswith("_"), (path, node.lineno, alias.name)


def _child(script, data=b""):
    code = "import sys\nsys.path.insert(0, 'src')\n" + script
    child = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, input=data,
                           capture_output=True, timeout=30)
    assert child.returncode == 0, child.stderr.decode(errors="replace")
    return child.stdout


def test_pyproj_is_lazy_in_fresh_process():
    _child("""import dmine_agent.headless.crs_guard as crs
assert 'pyproj' not in sys.modules
import dmine_agent.interchange.formats
assert 'pyproj' not in sys.modules
assert crs.SpatialReference(4528).metadata()['false_easting_m'] == 40000000 + 500000
assert 'pyproj' in sys.modules""")


def test_headless_stdio_status_does_not_load_pyproj():
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                    "clientInfo": {"name": "phase4", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "dmine_status", "arguments": {}}},
    ]
    data = "".join(json.dumps(row) + "\n" for row in messages).encode()
    output = _child("""import os
os.environ['DMINE_NATIVE_RUNTIME'] = '0'
from dmine_agent.mcp_server import main
assert main(['--transport', 'stdio']) == 0
assert 'pyproj' not in sys.modules""", data)
    handshake, reply = map(json.loads, output.splitlines())
    assert handshake["id"] == 1 and "serverInfo" in handshake["result"]
    response = reply["result"]["structuredContent"]
    assert reply["id"] == 2 and response["status"] == "ok" and response["data"]["operations"]


def _stats(data, encoding=None):
    raw = data.encode() if isinstance(data, str) else data
    with patch.object(Path, "open", return_value=BytesIO(raw)):
        return blocks.block_text_stats("grid.csv", encoding=encoding)


@pytest.mark.parametrize("value", ["1e308", '"1e308"'])
@pytest.mark.parametrize("count", [2, 16384, 24000])
def test_finite_large_csv_mean_even_across_chunks(value, count):
    result = _stats("x,y,z,fe\n" + f"1,2,3,{value}\n" * count)
    column = result["statistics"]["fe"]
    assert column == dict(min=1e308, max=1e308, count=count, missing=0, mean=1e308)
    assert all(map(math.isfinite, column.values()))


def test_mixed_sign_csv_overflow_and_fixed_decimal_hook():
    raw = "x,y,z,fe\n" + ("1,2,3,1e308\n" * 2 + '1,2,3,"-1e308"\n' * 2)
    assert _stats(raw)["statistics"]["fe"]["mean"] == 0.
    with patch.object(blocks, "_fixed_decimals", wraps=blocks._fixed_decimals) as fast:
        assert _stats("x,y,z,fe\n" + "1,2,3,4.5\n" * 2000)["rows"] == 2000
        fast.assert_called_once()
    with pytest.raises(ValueError, match="could not convert") as exc:
        _stats("x,y,z,fe\n1,2,3,1e-\n")
    assert exc.value.__notes__ == ["block text value at line 2"]


@pytest.mark.parametrize("raw,label", [
    ('x,y,z,"Fe\nraw"\n1,2,3,4\n', "fe\nraw"),
    ("x,y,z,Fe\r1,2,3,4\r", "fe"),
    ('x;y;z;"Fe,ppm"\n1;2;3;4', "fe,ppm"),
    ('x\ty\tz\t"Fe,ppm"\n1\t2\t3\t4', "fe,ppm"),
    ('"Fe,\nppm";x;y;z\r\n4;1;2;3', "fe,\nppm"),
])
def test_logical_headers_and_quoted_delimiters(raw, label):
    for encoding in (None, "utf-8"):
        result = _stats(raw, encoding)
        assert result["rows"] == 1 and result["statistics"][label]["mean"] == 4
        assert result["statistics"]["x"]["min"] == 1


def test_damaged_quoted_csv_rejected():
    with pytest.raises(ValueError):
        _stats('x,y,z,"unterminated\n1,2,3,4')
    with pytest.raises(ValueError):
        _stats('x,y,z,rock\n1,2,3,"open\n')


@pytest.mark.parametrize("quoted", [False, True])
def test_common_field_budget_in_characters(quoted):
    limit = csv.field_size_limit()
    mark = '"' if quoted else ""
    for length in (89000, limit, 150000, limit + 1):
        raw = "x,y,z,rock\n1,2,3," + mark + "A" * length + mark + "\n"
        if length <= limit:
            assert _stats(raw)["rows"] == 1
        else:
            with pytest.raises(ValueError, match=rf"field limit \({limit}\).*line 2"):
                _stats(raw)
    assert csv.field_size_limit() == limit


def test_ambiguous_chinese_value_and_explicit_encoding_precedence():
    raw = "x,y,z,rock\n1,2,3,品位\n".encode("gb18030")
    assert raw.decode("utf-8").endswith("Ʒλ\n")
    assert _stats(raw)["encoding"] == "gb18030"
    assert _stats(raw, "utf-8")["encoding"] == "utf-8"
    assert _stats(raw, "gb18030")["rows"] == 1
    assert _stats("x,y,z,rock\n1,2,3,品位\n")["encoding"] == "utf-8"


_CUTS = [
    ("utf-8", "矿", 1), ("utf-8", "矿", 2), ("gb18030", "矿", 1),
    *(("gb18030", "𠀀", i) for i in (1, 2, 3)),
    ("utf-8", "\r\n", 1), ("utf-8", '""', 1), ("utf-8", ",A", 1), ("utf-8", "\nA", 1),
    ("utf-8", '","', 1), ("utf-8", '","', 2),
]


@pytest.mark.parametrize("where", ["absolute", "decoder", "line16384"])
@pytest.mark.parametrize("codec,token,split", _CUTS)
def test_all_phase3_csv_cut_points(codec, token, split, where):
    header, record = "X,Y,Z,Fe,rock\r\n", "1,2,3,1,ore\r\n"
    cut, n = {"absolute": (65536 - len(header), 0), "decoder": (65536, 0),
              "line16384": (262144, 16383)}[where]
    if token == '","':
        prefix = record * n + '1,2,3,"'
        prefix += "0" * (cut - split - len(prefix) - 1) + "4"
        suffix = 'a,b""c\r\nd"\r\n' + record
        total, missing = n + 5, 0
    else:
        prefix = record * n + "1,2,3,2," + ("" if token == "\r\n" else '"')
        prefix += "Q" * (cut - split - len(prefix))
        suffix = ("" if token == "\r\n" else 'B,矿""石\r\n新行"\r\n') + "2,3,4,-99,矿"
        total, missing = n + 2, 1
    data = (header + prefix + token + suffix).encode(codec)
    pos = len(header) + cut - split
    assert data[pos:].startswith(token.encode(codec))
    report = _stats(data)
    assert report["rows"] == n + 2
    assert report["statistics"]["fe"]["missing"] == missing
    assert report["statistics"]["fe"]["mean"] == total / (n + 2 - missing)
    if not data.isascii():
        assert report["encoding"] == codec

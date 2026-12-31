"""Phase 4 Wave 2 release gates. Local checks use the real Windows release inputs."""

import ast
import base64
from configparser import ConfigParser
import csv
from email.parser import BytesParser
from graphlib import TopologicalSorter
import hashlib
from importlib import import_module, metadata
from importlib.util import resolve_name
import io
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tomllib
from zipfile import ZipFile

from packaging.requirements import Requirement
import pytest

from scripts import dmine_doctor as doctor


ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
VERSION = PROJECT["version"]
RELEASE = ROOT / "packaging/release-manifest.json"
SBOM = ROOT / "packaging/sbom.spdx.json"
SOURCES = {p.relative_to(ROOT).as_posix(): p for p in (ROOT / "src/dmine_agent").rglob("*.py")}
BINARIES = {
    "SPDXRef-NativeBridge": "native/Module_99_AgentBridge/build/Module_99_AgentBridge.dll",
    "SPDXRef-UiaProbe": "native/DmineUiaProbe/build/DmineUiaProbe.exe",
}
ALIASES = {"manifest.json": "packaging/mcpb/manifest.json", "launch.py": "packaging/mcpb/launch.py",
           "SKILL.md": "packaging/skill/SKILL.md"}
DATA = {"LICENSE", "NOTICE.md", "data/dmine-baseline-2017.5.json", "data/reachability-ledger.json",
        "packaging/sbom.spdx.json", "native/Module_99_AgentBridge/build/commands.inc"}
CATALOG_SHA = "46faf1453fe8838297ed772500d984a98eb33186e7e305ff0c821bbf151f7218"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _record(data):
    return {"sha256": _sha(data), "size": len(data)}


def _run(*args):
    return subprocess.run([sys.executable, "-B", *args], cwd=ROOT, capture_output=True, timeout=180)


def _rules():
    return json.loads((ROOT / ".verify-checklist.json").read_bytes())["rules"]


def test_gate_paths_and_test_coverage():
    rules = _rules()
    assert len({rule["id"] for rule in rules}) == len(rules)
    assert all(1 <= rule["timeoutSec"] <= 600 for rule in rules)
    assert all(len(rule["triggers"]) == len(set(rule["triggers"])) for rule in rules)
    triggers = {path for rule in rules for path in rule["triggers"]}
    commands = " ".join(rule["command"] for rule in rules)
    tests = {p.relative_to(ROOT).as_posix() for phase in (2, 4)
             for p in (ROOT / "tests").glob(f"test_phase{phase}_*.py")}
    assert len(tests) >= 13
    assert tests <= triggers and tests <= set(commands.replace('"', '').split())
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert tests <= set(ci.split())
    assert "--deselect=tests/test_phase4_a_mcp.py" not in ci
    assert all(r".venv\Scripts\python.exe" in rule["command"] for rule in rules)
    assert "py -3.12" not in commands
    assert not any(re.search(r"-O\b.*?\bassert\b", rule["command"], re.S) for rule in rules)
    subpackages = ("_infra _mcp _catalog _sdk _camel executors/_native executors/_workflows headless/_mesh "
                   "headless/_spatial headless/_topics headless/_blocks headless/_geostat headless/_drillhole "
                   "interchange/_formats qa").split()
    assert {f"src/dmine_agent/{name}/**" for name in subpackages} <= triggers
    assert {"src/dmine_agent/shadow_launcher.py", "packaging/**", "pyproject.toml", "scripts/dmine_doctor.py",
            "benchmarks/run_dmine_bench.py", ".verify-checklist.json"} <= triggers


def test_optimized_gate_rejects_each_bad_invariant():
    command = next(r["command"] for r in _rules() if r["id"] == "dmine-p0-control-plane-and-fsm")
    code = re.search(r'-O -c "([^"]+)"', command)[1]
    good = _run("-O", "-c", code)
    assert good.returncode == 0, good.stderr
    for field, bad in (("states", 129), ("transitions", 211), ("terminal_states", 6),
                       ("invariant_violations", 1), ("eventual_settlement_under_weak_fairness", False)):
        changed = code.replace("r=verify()", f"r=verify(); r[{field!r}]={bad!r}")
        result = _run("-O", "-c", changed)
        assert result.returncode == 1 and not result.stderr, (field, result)


def test_public_facades_and_replacement_hooks():
    hooks = {"baseline": {"PROJECT"}, "camel_ir": {"compile_plan"}, "sdk": {"shutil", "audit_mdb", "audit_native"},
             "surfaces": {"PROFILES", "ToolService", "Route"}, "executors.native_workspace": {"_reserve_payload"},
             "headless.geostat_cross": {"solve"}, "headless.geostat_kernels": {"lu_factor", "lu_solve", "_cached_factor"},
             "headless.mdb_drillhole": {"read_mdb"}, "qa.qualification": {"seal", "qualify"},
             "shadow_launcher": {"prepare_native_shadow"}, "mcp_server": {"_service"}}
    for name, required in hooks.items():
        module = import_module("dmine_agent." + name)
        assert required <= set(module.__all__)
        assert len(module.__all__) == len(set(module.__all__))
        assert all(hasattr(module, symbol) for symbol in module.__all__), name


def test_release_inventory_and_spdx_checksums():
    release = json.loads(RELEASE.read_bytes())
    manifest = json.loads((ROOT / ALIASES["manifest.json"]).read_bytes())
    assert VERSION == metadata.version("3dmine-mcp") == release["version"] == manifest["version"]
    assert manifest["manifest_version"] == "0.4"
    assert "output_mode" in manifest["description"]
    rows = release["files"]
    assert len(SOURCES) >= 126
    assert rows.keys() == SOURCES.keys() | DATA | ALIASES.keys() | set(BINARIES.values())
    for name, path in SOURCES.items():
        assert rows[name] == _record(path.read_bytes()), name
    index = "".join(f"{_sha(SOURCES[key].read_bytes())}  {key}\n" for key in sorted(SOURCES))
    expected = {"SPDXRef-3dmine-agent": _sha(index.encode())}
    expected.update({key: rows[name]["sha256"] for key, name in BINARIES.items()})
    assert rows["packaging/sbom.spdx.json"] == _record(SBOM.read_bytes())
    sbom = json.loads(SBOM.read_bytes())
    packages = {p["SPDXID"]: p for p in sbom["packages"]}
    assert sbom["spdxVersion"] == "SPDX-2.3" and b"NOASSERTION" not in SBOM.read_bytes()
    for key, digest in expected.items():
        assert packages[key]["versionInfo"] == VERSION
        assert packages[key]["checksums"] == [{"algorithm": "SHA256", "checksumValue": digest}]
    for spec in PROJECT["dependencies"]:
        req = Requirement(spec)
        assert packages["SPDXRef-Py-" + req.name.lower()]["versionInfo"] in req.specifier


def test_local_sbom_and_mcpb():
    checked = _run("packaging/generate_sbom.py", "--check")
    assert checked.returncode == 0, checked.stderr
    counts = json.loads(checked.stdout)
    assert counts["unresolved_licenses"] == counts["NOASSERTION"] == 0
    records = json.loads(RELEASE.read_bytes())["files"]
    with ZipFile(ROOT / f".wave5/3dmine-mcp-{VERSION}.mcpb") as archive:
        assert len(archive.namelist()) == len(records) + 1
        assert set(archive.namelist()) == records.keys() | {RELEASE.name}
        assert archive.read(RELEASE.name) == RELEASE.read_bytes()
        for name, row in records.items():
            source = ROOT / ALIASES.get(name, name)
            assert _record(archive.read(name)) == row == _record(source.read_bytes()), name
    packages = {p["SPDXID"]: p for p in json.loads(SBOM.read_bytes())["packages"]}
    for key, name in BINARIES.items():
        assert packages[key]["checksums"][0]["checksumValue"] == _sha((ROOT / name).read_bytes())


def test_changed_binary_or_module_invalidates_release(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "packaging"))
    sbom = import_module("generate_sbom")
    builder = import_module("build_mcpb")
    monkeypatch.setattr(sbom, "ROOT", tmp_path)
    module = tmp_path / "src/dmine_agent/sample.py"
    module.parent.mkdir(parents=True)
    module.write_bytes(b"x = 1\n")
    dll = tmp_path / "bridge.dll"
    dll.write_bytes(b"original")
    monkeypatch.setattr(sbom, "NATIVE", {"SPDXRef-NativeBridge": dll})
    packages = [{"SPDXID": key, "versionInfo": VERSION,
                 "checksums": [{"algorithm": "SHA256", "checksumValue": digest}]}
                for key, digest in sbom.release_digests().items()]
    snapshot = tmp_path / "sbom.json"
    snapshot.write_text(json.dumps({"packages": packages}), encoding="utf-8")
    files = {"manifest.json": ROOT / ALIASES["manifest.json"], "packaging/sbom.spdx.json": snapshot}
    builder.check_release(files, VERSION)
    for path in (module, dll):
        old = path.read_bytes()
        path.write_bytes(old + b" ")
        with pytest.raises(ValueError, match="stale SBOM"):
            builder.check_release(files, VERSION)
        path.write_bytes(old)


def _verify_wheel_record(wheel, record):
    # Rebuild RECORD from actual uncompressed bytes, including the required blank self-entry.
    encoded = wheel.read(record)
    rows = list(csv.reader(io.StringIO(encoded.decode("utf-8"))))
    assert len(rows) == len(wheel.namelist()) == len({row[0] for row in rows})
    assert {row[0] for row in rows} == set(wheel.namelist())
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\r\n" if b"\r\n" in encoded else "\n")
    for name, _, _ in rows:
        if name == record:
            writer.writerow([name, "", ""])
        else:
            data = wheel.read(name)
            value = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            writer.writerow([name, "sha256=" + value, len(data)])
    assert _sha(encoded) == _sha(stream.getvalue().encode("utf-8"))


def test_wheel_files_record_and_dependencies():
    dist, app = f"3dmine_mcp-{VERSION}.dist-info/", "dmine_mcp_app/app/"
    files = json.loads(RELEASE.read_bytes())["files"]
    with ZipFile(ROOT / f"dist/3dmine_mcp-{VERSION}-py3-none-any.whl") as wheel:
        names = set(wheel.namelist())
        assert {name for name in names if name.startswith(app + "src/")} == {app + name for name in SOURCES}
        shipped = {*SOURCES, *BINARIES.values(), "data/dmine-baseline-2017.5.json", "data/reachability-ledger.json"}
        for key in shipped:
            assert _record(wheel.read(app + key)) == files[key], key
        for key in ("LICENSE", "NOTICE.md"):
            assert _record(wheel.read(dist + "licenses/" + key)) == files[key]
        assert BytesParser().parsebytes(wheel.read(dist + "WHEEL"))["Tag"] == "py3-none-any"
        entry_points = ConfigParser()
        entry_points.read_string(wheel.read(dist + "entry_points.txt").decode())
        assert dict(entry_points["console_scripts"]) == PROJECT["scripts"]
        _verify_wheel_record(wheel, dist + "RECORD")
        info = BytesParser().parsebytes(wheel.read(dist + "METADATA"))
        assert info["Name"] == PROJECT["name"] and info["Version"] == VERSION
        deps = {Requirement(item) for item in info.get_all("Requires-Dist") if not Requirement(item).marker}
        assert deps == {Requirement(item) for item in PROJECT["dependencies"]}


def test_local_doctor():
    original = doctor.QUALIFICATION.read_bytes() if doctor.QUALIFICATION.is_file() else None
    catalog = ROOT / ".wave1/catalog.sqlite"
    assert _sha(catalog.read_bytes()) == CATALOG_SHA
    result = _run("scripts/dmine_doctor.py", "--samples")
    assert result.returncode == 0 and not result.stderr, result.stderr
    report = json.loads(result.stdout)
    assert report["ok"] is report["offline_healthy"] is True
    assert report["status_tier"] == "offline_healthy" and report["live_vendor_qualification"] is False
    offline = {"HEADLESS_CORE", "MCP_STDIO", "CATALOG", "NATIVE_BINARY_INTEGRITY"}
    layers = report["layers"]
    assert all(layers[name]["ok"] for name in offline)
    assert {"INSTALLATION", "PY27_STANDALONE", "IQ_OQ_PQ"} <= layers.keys()
    assert layers["MCP_STDIO"]["hybrid_rpc_bytes"] < 20000
    assert report["samples"]["ok"] and report["samples"]["mdb"]["expected_block"]
    assert report["samples"]["mdb"]["blocked"] is True
    if not doctor.PY27.is_file():
        result = _run("scripts/dmine_doctor.py", "--iq-oq-pq")
        assert result.returncode == 1 and not result.stderr, result.stderr
        report = json.loads(result.stdout)
        assert not report["ok"] and report["offline_healthy"]
        assert not report["layers"]["PY27_STANDALONE"]["ok"]
        assert "py27" in report["qualification"]["IQ"]["errors"]
        assert not report["qualification_write"]["written"] and report["qualification_write"]["reason"]
        assert (doctor.QUALIFICATION.read_bytes() if doctor.QUALIFICATION.is_file() else None) == original
    assert _sha(catalog.read_bytes()) == CATALOG_SHA
    assert set(catalog.parent.glob(catalog.name + "*")) == {catalog}


def test_doctor_preserves_evidence_and_honors_explicit_override(tmp_path, monkeypatch, capsys):
    target = tmp_path / "qualification.json"
    original = b'{"ok":true}'
    target.write_bytes(original)
    monkeypatch.setattr(doctor, "QUALIFICATION", target)
    monkeypatch.setattr(doctor, "PY27", tmp_path / "python.exe")
    for name in ("catalog_check", "verify_install", "prepare_shadow", "audit_samples", "_native_integrity"):
        monkeypatch.setattr(doctor, name, lambda *args: {"ok": True})

    def missing(*args, **kwargs):
        raise FileNotFoundError("standalone runtime absent")

    monkeypatch.setattr(doctor, "qualify", missing)
    assert doctor.main(["--iq-oq-pq"]) == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["qualification"]["error_type"] == "FileNotFoundError"
    assert failed["offline_healthy"] and not failed["qualification_write"]["written"]
    assert target.read_bytes() == original
    assert doctor.main(["--iq-oq-pq", "--write-qualification"]) == 1
    forced = json.loads(capsys.readouterr().out)
    assert forced["qualification_write"] == {"written": True, "forced": True}
    assert json.loads(target.read_bytes()) == failed["qualification"]


def test_catalog_error_closes_reader(monkeypatch, tmp_path):
    closed = []

    class Fault:
        def metadata(self):
            raise sqlite3.DatabaseError("bad catalog")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(doctor, "Catalog", lambda path: Fault())
    result = doctor._check(doctor.catalog_check, tmp_path, tmp_path)
    assert not result["ok"] and result["error"] == "bad catalog"
    assert closed == [True]


def test_expected_block_is_specific_to_zk6():
    row = {"start": 148.26, "end": 140.9, "reason": "invalid From-To interval"}
    issues = {"invalid_intervals": [row]}
    mdb = {"blocked": True, "empty_collars": False, "survey_issues": {}, "orphan_surveys": [],
           "orphan_intervals": {}, "interval_findings": {"化验表": {"ZK6": issues}}}
    assert doctor._expected_demo_block(mdb)
    for fault in ({"blocked": False}, {"orphan_surveys": ["X"]}, {"orphan_intervals": {"岩性表": ["X"]}}):
        assert not doctor._expected_demo_block(mdb | fault)
    issues["invalid_intervals"].append(row)
    assert not doctor._expected_demo_block(mdb)


def _strict_cc(function):
    score = 1
    for node in ast.walk(function):
        if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler,
                             ast.With, ast.AsyncWith, ast.Assert, ast.match_case)):
            score += 1
        elif isinstance(node, ast.BoolOp):
            score += len(node.values) - 1
        elif isinstance(node, ast.comprehension):
            score += 1 + len(node.ifs)
    return score


def _dependencies(tree, package, deferred):
    stack = [tree]
    while stack:
        node = stack.pop()
        if not deferred and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            if node.module:
                yield base
            yield from (base + "." + alias.name for alias in node.names)
        stack.extend(ast.iter_child_nodes(node))


def test_repository_complexity_and_import_graph():
    modules = {}
    for directory in ("src", "tests", "scripts", "packaging", "benchmarks"):
        for path in (ROOT / directory).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            if directory == "src":
                name = ".".join(path.relative_to(ROOT / "src").with_suffix("").parts).removesuffix(".__init__")
                package = name if path.stem == "__init__" else name.rpartition(".")[0]
                modules[name] = tree, package
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    limit = 35 if directory == "src" else 45
                    if path.name == "test_wave2_native.py":
                        limit = 30
                    assert _strict_cc(node) <= limit, (path, node.lineno, _strict_cc(node))
                if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("mesh_firewall"):
                    assert not any(a.name.startswith("_") for a in node.names), (path, node.lineno)
    assert len(modules) == len(SOURCES)
    for deferred in (False, True):
        graph = {name: set(_dependencies(tree, package, deferred)) & modules.keys()
                 for name, (tree, package) in modules.items()}
        assert set(TopologicalSorter(graph).static_order()) == modules.keys()

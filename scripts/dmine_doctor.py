"""Verify the local installation, read-only sample inputs and IQ/OQ/PQ evidence."""

import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from dmine_agent.baseline import BASELINE, INSTALL, load_baseline, sha256, verify_install
from dmine_agent.cas import atomic_write
from dmine_agent.catalog_fts import Catalog, EXPECTED
from dmine_agent.headless.blk_parser import audit_native
from dmine_agent.headless.mdb_drillhole import audit_mdb
from dmine_agent.mcp_server import _compact, _stdio_request
from dmine_agent.protocol_fsm import verify
from dmine_agent.qa.qualification import BRIDGE, PROBE, PY27, QUALIFICATION, REPORT, open_sealed, qualify
from dmine_agent.shadow_launcher import prepare_shadow
from dmine_agent.surfaces import PROFILES, ToolService, list_bytes

DEMO = "demo/金属矿山示例"
SAMPLE_NAMES = ("00_数据库.mdb", "02_块体模型.blk", "07_矿体.3dm", "08_矿体线.3ds")


def catalog_check(path, cases):
    catalog = Catalog(path)
    try:
        return _catalog_evidence(catalog, path, cases)
    finally:
        catalog.close()


def _catalog_evidence(catalog, path, cases):
    metadata = catalog.metadata()
    evidence = []
    for case in json.loads(cases.read_bytes()):
        actual = [row["key"] for row in catalog.search(case["query"], 5, case.get("kind"))]
        expected = set(case["expected"])
        evidence.append({"query": case["query"], "ok": expected.issubset(actual), "top5": actual})
    if len(evidence) < 20:
        raise ValueError("catalog acceptance requires at least 20 queries")
    hits = sum(row["ok"] for row in evidence)
    clean = not any(path.with_name(path.name + suffix).exists() for suffix in ("-wal", "-shm", "-journal"))
    return {"ok": (metadata["journal_mode"] == "delete" and clean and hits / len(evidence) >= .98
                   and all(metadata[key] == value for key, value in EXPECTED.items()) and metadata["pyd_class"] >= 80),
            "metadata": metadata, "top5_hits": hits, "query_count": len(evidence),
            "recall": hits / len(evidence), "queries": evidence}


def _expected_demo_block(mdb):
    # The frozen example must still reject the reversed assay. Gaps alone are informational.
    blockers = {(table, hole, field): value
                for table, holes in mdb["interval_findings"].items()
                for hole, row in holes.items() for field, value in row.items()
                if field != "gaps" and value}
    expected = {("化验表", "ZK6", "invalid_intervals"): [
        {"start": 148.26, "end": 140.9, "reason": "invalid From-To interval"}]}
    return (mdb["blocked"] is True and blockers == expected and not mdb["empty_collars"]
            and not mdb["orphan_surveys"] and not mdb["orphan_intervals"] and not mdb["survey_issues"])


def audit_samples(root, manifest):
    expected = load_baseline(manifest)
    fingerprints = {}
    for name in SAMPLE_NAMES:
        sample = root / name
        fingerprint = sha256(sample)
        if fingerprint != expected[f"{DEMO}/{name}"][2]:
            raise ValueError(f"sample copy fingerprint differs: {name}")
        fingerprints[name] = fingerprint
    db_path = root / SAMPLE_NAMES[0]
    mdb = audit_mdb(db_path)
    if sha256(db_path) != fingerprints[SAMPLE_NAMES[0]]:
        raise ValueError("original MDB sample copy changed")
    counts = mdb["row_counts"]
    required = {"定位表": 43, "测斜表": 45, "化验表": 646, "岩性表": 123, "组合样表": 1550}
    natives = {name: audit_native(root / name) for name in SAMPLE_NAMES[1:]}
    intervals = {table: {issue: sum(len(row.get(issue, [])) for row in holes.values())
                         for issue in ("gaps", "overlaps", "out_of_bounds", "invalid_intervals")}
                 for table, holes in mdb["interval_findings"].items()}
    invalid = {table: {hole: row["invalid_intervals"] for hole, row in holes.items()
                       if row.get("invalid_intervals")} for table, holes in mdb["interval_findings"].items()}
    expected_block = _expected_demo_block(mdb)
    passed = (expected_block and all(counts.get(key) == value for key, value in required.items()) and len(mdb["traces"]) == 43 and
              bool(mdb["composites"]) and
              all(value["overlaps"] == value["out_of_bounds"] == 0 for value in intervals.values()))
    return {"ok": passed, "sha256": fingerprints, "native": natives,
            "mdb": {"blocked": mdb["blocked"], "expected_block": expected_block,
                    "orphan_surveys": mdb["orphan_surveys"], "orphan_intervals": mdb["orphan_intervals"],
                    "row_counts": counts, "traces": len(mdb["traces"]),
                    "holes_with_composites": len(mdb["composites"]),
                    "composite_bins": sum(map(len, mdb["composites"].values())),
                    "sentinel_count": mdb["sentinel_count"], "zero_count": mdb["zero_count"],
                    "null_count": mdb["null_count"], "interval_issues": intervals, "invalid_records": invalid}}


def _check(action, *args, **kwargs):
    try:
        return action(*args, **kwargs)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": str(exc), "error_type": type(exc).__name__}


def _native_integrity():
    sbom = json.loads((PROJECT / "packaging/sbom.spdx.json").read_bytes())
    packages = {item["SPDXID"]: item for item in sbom["packages"]}
    binaries = {}
    for key, path in (("SPDXRef-NativeBridge", BRIDGE), ("SPDXRef-UiaProbe", PROBE)):
        actual = sha256(path)
        expected = packages[key]["checksums"]
        binaries[path.name] = {"sha256": actual, "ok": expected == [
            {"algorithm": "SHA256", "checksumValue": actual}]}
    return {"ok": all(row["ok"] for row in binaries.values()), "binaries": binaries}


def _history(native):
    document = open_sealed(json.loads(QUALIFICATION.read_bytes()))
    if document["schema"] != "dmine-iq-oq-pq/v1":
        raise ValueError("unexpected qualification schema")
    previous = None
    passed = document["ok"] is True
    for stage in ("IQ", "OQ", "PQ"):
        entry = open_sealed(document[stage])
        if entry["stage"] != stage or entry.get("previous_sha256") != previous:
            raise ValueError(f"invalid {stage} evidence chain")
        passed = passed and entry["ok"] is True
        previous = document[stage]["sha256"]
    hashes = document["IQ"]["native_sha256"]
    matches = {name: row["sha256"] == hashes.get(name) for name, row in native.get("binaries", {}).items()}
    return {"ok": passed, "utc": document["utc"], "version": document["version"],
            "native_matches": matches, "evidence": "historical"}


def _surface_check(profiles):
    request = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
    result = _stdio_request(ToolService(None, "hybrid"), request)
    size = len(_compact(result).encode("utf-8"))
    counts = {name: profile["count"] for name, profile in profiles.items()}
    ok = (counts == {"compact": 15, "hybrid": 22, "code_mode": 4}
          and len(result["result"]["tools"]) == 22 and profiles["hybrid"]["list_bytes"] < 20000
          and size < 20000)
    return {"ok": ok, "hybrid_rpc_bytes": size, "limit_exclusive": 20000}


def _qualify(report, args):
    result = _check(qualify, report["installation"], report["shadow"], report["samples"],
                    report["catalog"] | {"path": args.catalog},
                    baseline=args.baseline, report_path=args.bench_report)
    report["qualification"] = result
    for topic in ("modeling", "blasting"):
        evidence = result.get("PQ", {}).get(topic + "_report")
        if evidence is not None:
            report[topic] = evidence
    if result["ok"] is not True and not args.write_qualification:
        report["qualification_write"] = {
            "written": False, "reason": "Qualification failed. Existing evidence preserved. "
                                       "Use --write-qualification to replace it explicitly."}
        return
    encoded = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    try:
        atomic_write(QUALIFICATION, encoded)
    except OSError as exc:
        report["qualification_write"] = {"written": False, "error": str(exc)}
    else:
        report["qualification_write"] = {"written": True, "forced": not result["ok"]}


def _layers(report, native, history):
    protocol = report["protocol"]
    core_ok = (protocol.get("states") == 130 and protocol.get("transitions") == 212
               and protocol.get("terminal_states") == 7 and protocol.get("invariant_violations") == 0
               and protocol.get("eventual_settlement_under_weak_fairness") is True)
    offline = {"HEADLESS_CORE": {"ok": core_ok}, "MCP_STDIO": _check(_surface_check, report["profiles"]),
               "CATALOG": {"ok": report["catalog"]["ok"]}, "NATIVE_BINARY_INTEGRITY": native}
    py27 = {"ok": PY27.is_file(), "path": str(PY27)}
    if not py27["ok"]:
        py27["reason"] = "Standalone Python 2.7 is missing. Live qualification requires this interpreter."
    current = report.get("qualification", {})
    live = {"INSTALLATION": {"ok": report["installation"]["ok"]}, "PY27_STANDALONE": py27,
            "IQ_OQ_PQ": {"ok": current.get("ok") is True, "requested": "qualification" in report,
                         "historical": history}}
    report["layers"] = offline | live
    report["offline_healthy"] = all(row["ok"] for row in offline.values())
    report["live_vendor_qualification"] = all(row["ok"] for row in live.values())
    if not report["offline_healthy"]:
        report["status_tier"] = "offline_unhealthy"
    elif report["live_vendor_qualification"]:
        report["status_tier"] = "live_vendor_qualified"
    else:
        report["status_tier"] = "offline_healthy"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", type=Path, default=INSTALL)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--catalog", type=Path, default=PROJECT / ".wave1/catalog.sqlite")
    parser.add_argument("--cases", type=Path, default=PROJECT / "data/catalog-top5.json")
    parser.add_argument("--sample-root", type=Path, default=PROJECT / ".wave1/demo")
    parser.add_argument("--samples", action="store_true", help="run the four copied demo files through L0")
    parser.add_argument("--prepare-shadow", action="store_true", help="build or verify the protected binary mirror")
    parser.add_argument("--iq-oq-pq", action="store_true", help="qualify the installation and verify the frozen benchmark")
    parser.add_argument("--bench-report", type=Path, default=REPORT)
    parser.add_argument("--write-qualification", action="store_true",
                        help="run IQ/OQ/PQ and explicitly replace prior evidence even on failure")
    args = parser.parse_args(argv)
    requested = args.iq_oq_pq or args.write_qualification
    report = {"protocol": _check(verify),
              "profiles": {profile: {"count": len(tools), "list_bytes": list_bytes(profile)}
                           for profile, tools in PROFILES.items()},
              "catalog": _check(catalog_check, args.catalog, args.cases),
              "installation": _check(verify_install, args.install, args.baseline)}
    native = _check(_native_integrity)
    history = _check(_history, native)
    if args.samples or requested:
        report["samples"] = _check(audit_samples, args.sample_root, args.baseline)
    if args.prepare_shadow or requested:
        report["shadow"] = _check(lambda: prepare_shadow(args.install, args.baseline) | {"ok": True})
    if requested:
        _qualify(report, args)
    _layers(report, native, history)
    report["ok"] = (report["offline_healthy"] and report["installation"]["ok"]
                    and all(report[key]["ok"] for key in ("samples", "shadow") if key in report)
                    and (not requested or report["live_vendor_qualification"])
                    and "error" not in report.get("qualification_write", {}))
    print(json.dumps(report, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

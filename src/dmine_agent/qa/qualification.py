"""Deterministic report hashes and IQ/OQ/PQ readback for a local installation."""

from importlib import metadata
import platform
from pathlib import Path
import sys

from .. import __version__
from ..baseline import BASELINE, PROJECT, WAVE5, load_baseline, sha256
from ..interchange import decode_json, digest, json_bytes
from ._qualification.acceptance import artifact, check_blasting, check_model
from ._qualification.iq_oq_pq import installation_stage, native_inventory, operation_stage, performance_stage
from ._qualification.sealing import open_sealed, seal, statistics, utc_now, wilson

__all__ = [
    "BLASTING_REPORT", "BRIDGE", "CASE_COUNT", "MODELING_REPORT", "PROBE", "PY27", "QUALIFICATION",
    "REPORT", "TRACKS", "VISUAL_EVIDENCE", "blasting_acceptance", "digest", "environment", "json_bytes",
    "model_acceptance", "open_sealed", "qualify", "seal", "statistics", "suites", "utc_now", "wilson",
]


REPORT = PROJECT / ".wave5/dmine-bench-v1-report.json"
QUALIFICATION = PROJECT / ".wave5/dmine-iq-oq-pq.json"
VISUAL_EVIDENCE = REPORT.parent / "bench-evidence"
MODELING_REPORT = WAVE5 / "wave5-modeling-report.json"
BLASTING_REPORT = WAVE5 / "wave5b-blasting-report.json"
BRIDGE = PROJECT / "native/Module_99_AgentBridge/build/Module_99_AgentBridge.dll"
PROBE = PROJECT / "native/DmineUiaProbe/build/DmineUiaProbe.exe"
PY27 = PROJECT / ".shadow-runtime/py27/python.exe"
TRACKS = {"protocol": 30, "engineering": 60, "adversarial": 30, "wave4": 7, "wave5_modeling": 4,
          "wave5b_blasting_cad": 3}
CASE_COUNT = sum(TRACKS.values())


def suites():
    records = {}
    for track, count in TRACKS.items():
        leaf = {"wave5_modeling": "wave5_modeling.json",
                "wave5b_blasting_cad": "wave5b_blasting_cad.json"}.get(track, f"{track}_{count}.json")
        path = PROJECT / "benchmarks/suites" / leaf
        suite = decode_json(path.read_bytes())
        if (suite["schema"], suite["track"], len(suite["cases"])) != ("3dmine-bench/v1", track, count):
            raise ValueError(f"invalid suite {track}")
        records[track] = suite["cases"]
    all_cases = [case for cases in records.values() for case in cases]
    if len({case["id"] for case in all_cases}) != CASE_COUNT:
        raise ValueError("benchmark case IDs must be unique")
    return records


def _modeling_artifact(record, folder):
    return artifact(PROJECT, record, folder, "modeling")


def model_acceptance(report_path=MODELING_REPORT):
    """Read and cross-check the private-desktop acceptance report and its delivered files."""
    report = open_sealed(decode_json(report_path.read_bytes()))
    tests = suites()["wave5_modeling"]
    if (report["schema"] != "dmine-wave5-modeling/v1" or report["bridge_sha256"] != sha256(BRIDGE) or
            set(report["cases"]) != {case["topic"] for case in tests}):
        raise ValueError("missing current Wave 5 modeling evidence")
    baseline = load_baseline()
    for case in tests:
        check_model(case, report["cases"][case["topic"]], baseline, WAVE5, _modeling_artifact)
    return report


def _blasting_artifact(record, folder):
    return artifact(PROJECT, record, folder, "blasting")


def blasting_acceptance(report_path=BLASTING_REPORT):
    """Read and cross-check the sign-off-gated blasting report and its delivered files."""
    report = open_sealed(decode_json(report_path.read_bytes()))
    tests = [case for case in suites()["wave5b_blasting_cad"] if "variant" in case]
    if (report["schema"] != "dmine-wave5b-blasting/v1" or report["bridge_sha256"] != sha256(BRIDGE) or
            set(report["cases"]) != {case["variant"] for case in tests}):
        raise ValueError("missing current Wave 5B blasting evidence")
    baseline = load_baseline()
    for case in tests:
        check_blasting(case, report["cases"][case["variant"]], baseline, WAVE5, _blasting_artifact)
    return report


def environment(*, baseline=BASELINE, catalog=None, samples=()):
    catalog = PROJECT / ".wave1/catalog.sqlite" if catalog is None else catalog
    tracked = sorted((PROJECT / "src/dmine_agent").rglob("*.py"))
    tracked.extend(sorted((PROJECT / "benchmarks").rglob("*.py")))
    tracked.extend(sorted((PROJECT / "benchmarks/suites").glob("*.json")))
    tracked.extend(PROJECT / "scripts" / name for name in
                   ("run_wave4_topics.py", "run_wave2_topics.py", "stage_wave2_topics.py", "run_wave5_modeling.py",
                    "run_wave5b_blasting_cad.py"))
    evidence = {"host": platform.platform(), "python": platform.python_version(),
                "python_executable_sha256": sha256(Path(getattr(sys, "_base_executable", sys.executable))),
                "versions": {name: metadata.version(name) for name in ("mcp", "numpy", "scipy", "shapely", "pyproj", "Pillow")},
                "baseline_sha256": sha256(baseline), "catalog_sha256": sha256(catalog),
                "native": {path.name: sha256(path) for path in (BRIDGE, PROBE, PY27)},
                "source": {path.relative_to(PROJECT).as_posix(): sha256(path) for path in tracked},
                "samples": {path.name: sha256(path) for path in samples}}
    return seal(evidence)


def qualify(installation, shadow, samples, catalog, *, baseline, report_path=REPORT):
    native = native_inventory(BRIDGE, PROBE, PY27)
    iq = installation_stage(installation, shadow, catalog, baseline, native)
    errors = {}
    try:
        oq, report = operation_stage(iq, report_path, baseline, catalog, PROJECT, suites, TRACKS,
                                     CASE_COUNT, environment)
        pq = performance_stage(oq, report, samples, PROJECT, VISUAL_EVIDENCE, MODELING_REPORT,
                               BLASTING_REPORT, model_acceptance, blasting_acceptance)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        errors["bench"] = str(exc)
        oq = seal({"stage": "OQ", "ok": False, "previous_sha256": iq["sha256"], "errors": errors})
        pq = seal({"stage": "PQ", "ok": False, "previous_sha256": oq["sha256"]})
    return seal({"schema": "dmine-iq-oq-pq/v1", "utc": utc_now(), "version": __version__,
                 "ok": all(stage["ok"] for stage in (iq, oq, pq)), "IQ": iq, "OQ": oq, "PQ": pq})

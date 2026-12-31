"""Verify each link in the IQ/OQ/PQ evidence chain before sealing it."""

from ... import __version__
from ...baseline import sha256
from ...interchange import decode_json
from .sealing import open_sealed, seal, statistics


def native_inventory(bridge, probe, py27):
    hashes, errors = {}, {}
    for label, path in (("bridge", bridge), ("probe", probe), ("py27", py27)):
        try:
            hashes[path.name] = sha256(path)
        except OSError as exc:
            errors[label] = f"{label.upper()} unavailable ({path.name}): {exc}"
    return hashes, errors


def installation_stage(installation, shadow, catalog, baseline, native):
    hashes, errors = native
    iq = {"stage": "IQ", "ok": bool(installation["ok"] and shadow["ok"] and catalog["ok"] and not errors),
          "installation": installation, "baseline_sha256": sha256(baseline),
          "catalog": catalog["metadata"], "shadow_protection": {
              key: shadow.get(key) for key in ("files", "file_write_denied", "directory_create_denied")},
          "native_sha256": hashes}
    if errors:
        iq.update(py27_available="py27" not in errors, errors=errors)
    return seal(iq)


def operation_stage(iq, report_path, baseline, catalog, project, suites, tracks, case_count, environment):
    persisted = decode_json(report_path.read_bytes())
    report = open_sealed(persisted)
    open_sealed(report["environment"])
    results = report["results"]
    expected = [(track, case["id"], case["surface"]) for track, rows in suites().items() for case in rows]
    if [(row["track"], row["id"], row["surface"]) for row in results] != expected:
        raise ValueError("benchmark case receipts do not match the frozen suites")
    summary = {track: statistics([r for r in results if r["track"] == track]) for track in tracks}
    summary["total"] = statistics(results)
    if report["summary"] != summary or summary["total"]["passed"] != case_count or report["version"] != __version__:
        raise ValueError("benchmark statistics, version, or passing coverage differ")
    run_environment = report["environment"]
    sample_paths = [project / name for name in report["sample_paths"]]
    if (not sample_paths or any(not path.resolve().is_relative_to(project) for path in sample_paths) or
            not report["seconds"] <= 180 or
            run_environment != environment(baseline=baseline, catalog=catalog["path"], samples=sample_paths)):
        raise ValueError("benchmark runtime, timing or input fingerprints differ")
    native_surfaces = {(row["track"], row["surface"]) for row in results if row["ok"]}
    if not {("engineering", "visualmine"), ("engineering", "py27"), ("engineering", "uia-msaa"),
            ("adversarial", "visualmine")} <= native_surfaces:
        raise ValueError("native benchmark coverage is incomplete")
    bench_digest = sha256(report_path)
    oq = seal({"stage": "OQ", "ok": True, "previous_sha256": iq["sha256"], "bench_sha256": bench_digest,
               "bench_seal": persisted["sha256"], "environment_sha256": run_environment["sha256"],
               "summary": summary})
    return oq, report


def _check_artifacts(visual, topics, project, visual_root):
    if set(topics) != {"pit", "schedule"}:
        raise ValueError("native topic benchmark receipts are incomplete")
    for artifacts, root in ((visual, visual_root), (topics, visual_root / "topics")):
        for item in artifacts.values():
            path = project / item["path"]
            if not path.resolve().is_relative_to(root) or sha256(path) != item["sha256"]:
                raise ValueError("benchmark artifact fingerprint differs")


def performance_stage(oq, report, samples, project, visual_root, modeling_path, blasting_path,
                      model_acceptance, blasting_acceptance):
    bench_digest = oq["bench_sha256"]
    run_environment = report["environment"]
    performance = report["performance"]
    visual = report["visual_artifacts"]
    topics = report["topic_artifacts"]
    modeling = report["modeling_report"]
    _check_artifacts(visual, topics, project, visual_root)
    if project / modeling["path"] != modeling_path or sha256(modeling_path) != modeling["sha256"]:
        raise ValueError("Wave 5 modeling report fingerprint differs")
    model_acceptance()
    blasting = report["blasting_report"]
    if project / blasting["path"] != blasting_path or sha256(blasting_path) != blasting["sha256"]:
        raise ValueError("Wave 5B blasting report fingerprint differs")
    blasting_acceptance()
    samples_verified = all(run_environment["samples"].get(key) == value for key, value in samples["sha256"].items())
    ok = (samples["ok"] and samples_verified and performance["solid_count"] == 2
          and 0 <= performance["max_volume_relative_residual"] <= .005
          and performance["block_residual"] == 0 and performance["same_input_desktop"]
          and bool(visual) and performance["shutdown_verified"])
    pq = seal({"stage": "PQ", "ok": bool(ok), "previous_sha256": oq["sha256"], "bench_sha256": bench_digest,
               "samples_sha256": samples["sha256"], "elapsed_seconds": report["seconds"], "performance": performance,
               "visual_artifacts": visual, "topic_artifacts": topics, "modeling_report": modeling,
               "blasting_report": blasting})
    return pq

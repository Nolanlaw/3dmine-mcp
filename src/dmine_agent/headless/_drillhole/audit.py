"""Audit the relationships between collar, survey, logging and assay tables."""

from collections import defaultdict
from dataclasses import asdict

from .compositing import composite
from .intervals import Interval, _finite, _grade, _validate_interval, interval_issues
from .trajectory import Station, minimum_curvature


def _collars(tables):
    collars = {row["工程号"]: row for row in tables["定位表"]["rows"]}
    if len(collars) != len(tables["定位表"]["rows"]):
        raise ValueError("duplicate collar identifier")
    return collars


def _surveys(tables, collars):
    surveys = defaultdict(list)
    survey_issues = {}
    orphan_surveys = set()
    for row in tables["测斜表"]["rows"]:
        hole = row["工程号"]
        if hole not in collars:
            orphan_surveys.add(str(hole))
        values = row.get("深度"), row.get("方位角"), row.get("倾角")
        if not all(map(_finite, values)):
            survey_issues[hole] = "survey depth, azimuth and dip must be finite numbers"
            continue
        surveys[hole].append(Station(*values))
    return surveys, survey_issues, sorted(orphan_surveys)


def _traces(collars, surveys, survey_issues):
    traces = {}
    for hole, row in collars.items():
        if hole in survey_issues:
            continue
        if hole not in surveys:
            survey_issues[hole] = "missing_survey"
            continue
        collar = tuple(row.get(k) for k in ("开孔坐标E", "开孔坐标N", "开孔坐标R"))
        end = row.get("最大孔深")
        if not all(map(_finite, collar)) or not _finite(end) or end <= 0:
            survey_issues[hole] = "invalid collar coordinates or maximum depth"
            continue
        try:
            traces[hole] = minimum_curvature(collar, surveys[hole], end_depth=end)
        except ValueError as exc:
            survey_issues[hole] = str(exc)
    return traces


def _inspect_hole(series, collar):
    end = collar.get("最大孔深") if collar is not None else None
    if not _finite(end) or end < 0:
        end = None
    valid, invalid = [], []
    for row in series:
        try:
            _validate_interval(row, clip_start=True)
            _grade(row)
        except ValueError as exc:
            invalid.append({"start": row.start, "end": row.end, "reason": str(exc)})
        else:
            valid.append(row)
    problems = interval_issues(valid, start=0, end=end, tolerance=1e-7 if series else 0)
    if collar is None:
        problems["missing_collar"] = True
    if invalid:
        problems["invalid_intervals"] = invalid
    return problems, valid


def _by_hole(rows, name, grade_field):
    by_hole = defaultdict(list)
    for row in rows:
        value = row.get(grade_field) if name != "岩性表" else None
        by_hole[row["工程号"]].append(Interval(row.get("从"), row.get("至"), value))
    return by_hole


def _audit_intervals(tables, collars, traces, grade_field, length):
    findings, composites, orphan_intervals, unassayed = {}, {}, {}, {}
    no_grade_field = {row["工程号"] for row in tables["化验表"]["rows"] if grade_field not in row}
    blocked = False
    for name in ("化验表", "岩性表", "组合样表"):
        by_hole = _by_hole(tables[name]["rows"], name, grade_field)
        findings[name] = {}
        orphans = sorted(str(hole) for hole in by_hole if hole not in collars)
        if orphans:
            orphan_intervals[name] = orphans
        for hole in dict.fromkeys((*by_hole, *collars)):
            series = by_hole.get(hole, ())
            problems, valid = _inspect_hole(series, collars.get(hole))
            if name == "化验表" and not series:
                # Assay gaps historically count holes with at least one assay.
                # Keep never-assayed holes visible without inventing composites.
                unassayed[hole] = problems
                continue
            if name == "化验表" and hole in no_grade_field:
                problems["missing_grade_field"] = grade_field
            findings[name][hole] = problems
            if any(value for key, value in problems.items() if key != "gaps"):
                blocked = True
            elif name == "化验表" and hole in traces:
                composites[hole] = composite(valid, length)
    return findings, composites, orphan_intervals, unassayed, blocked


def audit_mdb(tables, *, grade_field, length):
    """Compute findings from a single read of the database."""
    collars = _collars(tables)
    surveys, survey_issues, orphan_surveys = _surveys(tables, collars)
    traces = _traces(collars, surveys, survey_issues)
    findings, composites, orphan_intervals, unassayed, blocked = _audit_intervals(
        tables, collars, traces, grade_field, length)
    blocked = blocked or not collars or bool(survey_issues) or bool(orphan_surveys)
    assay = [row.get(grade_field) for row in tables["化验表"]["rows"]]
    return {
        "row_counts": {name: len(table["rows"]) for name, table in tables.items()},
        "empty_collars": not collars, "orphan_surveys": orphan_surveys,
        "orphan_intervals": orphan_intervals, "blocked": blocked,
        "survey_stations": {hole: [asdict(s) for s in rows] for hole, rows in surveys.items()},
        "traces": traces, "survey_issues": survey_issues, "interval_findings": findings,
        "sentinel_count": assay.count(-99), "zero_count": assay.count(0), "null_count": assay.count(None),
        "composites": composites, "unassayed_holes": unassayed,
    }

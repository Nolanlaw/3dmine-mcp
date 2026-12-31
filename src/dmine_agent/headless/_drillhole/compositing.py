"""Downhole and bench compositing with independent coverage and grade accounting."""

from collections import defaultdict
from dataclasses import replace
import math

from .intervals import _finite, _grade, _intervals
from .spans import _composite_spans, _domain_runs
from .trajectory import interpolate_md, minimum_curvature
from .weights import _mean_grade, _physical_weight, _scaled_total, _weight


def _check_spans(mode, length, bench_height, bench_origin, collar, stations, residual_policy):
    if mode not in {"downhole", "bench"} or residual_policy not in {"keep", "merge", "discard", "distribute"}:
        raise ValueError("invalid composite mode or residual policy")
    if mode == "bench":
        if not _finite(bench_height) or bench_height <= 0 or not _finite(bench_origin):
            raise ValueError("finite bench origin and positive bench height required")
        if collar is None or stations is None or residual_policy in {"merge", "distribute"}:
            raise ValueError("bench compositing requires collar, stations and keep or discard policy")
    elif not _finite(length) or length <= 0:
        raise ValueError("positive finite composite length required")
    if (collar is None) != (stations is None):
        raise ValueError("collar and stations must be supplied together")


def _check_assays(top_cut, min_composite_length, tolerance, weight_mode, below_dl_policy):
    if top_cut is not None and (not _finite(top_cut) or top_cut < 0):
        raise ValueError("nonnegative finite top cut required")
    if min_composite_length is not None and (not _finite(min_composite_length) or min_composite_length <= 0):
        raise ValueError("positive finite minimum composite length required")
    if not _finite(tolerance) or tolerance < 0:
        raise ValueError("nonnegative finite overlap tolerance required")
    if weight_mode not in {"length", "mass"} or below_dl_policy not in {"half_dl", "zero", "dl", "missing", "error"}:
        raise ValueError("invalid composite weight mode or below detection limit policy")


def _clip(source, lower, upper, tolerance, sentinel, allow_negative, below_dl_policy, weight_mode, source_index):
    rows, assays, indices = [], [], []
    previous = 0.0
    for row in source:
        if row.start < previous - tolerance:
            raise ValueError("overlapping From-To intervals prevent compositing")
        a, b = max(lower, previous, row.start), min(upper, row.end)
        previous = max(previous, row.end)
        if a >= b:
            continue
        assay = _grade(row, sentinel=sentinel, allow_negative=allow_negative, below_dl_policy=below_dl_policy)
        if weight_mode == "mass" and assay[0] is not None and (not _finite(row.sg) or row.sg <= 0):
            raise ValueError("mass weighting requires positive finite SG for every sampled grade")
        rows.append(replace(row, start=a, end=b))
        assays.append(assay)
        if source_index is not None:
            indices.append(source_index[id(row)])
    return rows, assays, indices


def _lengths(width, sampled, missing):
    """Close a one-ulp rounding gap after integrating disjoint contributions."""
    gap = max(0.0, width - (sampled + missing))
    if sampled + missing + gap != width:
        covered = width - gap
        if sampled >= missing:
            sampled = covered - missing
            missing = covered - sampled
        else:
            missing = covered - sampled
            sampled = covered - missing
    return sampled, missing, gap


def _integrate(a, b, rows, assays, indices, left, weight_mode, top_cut, report_weight):
    """Integrate each clipped interval exactly once, including missing lengths."""
    widths, weights, values, missing = [], [], [], []
    raw_values, capped, contributors = [], [], []
    status_lengths = defaultdict(float)
    limits = set()
    for j in range(left, len(rows)):
        row = rows[j]
        if row.start >= b:
            break
        start, end = max(a, row.start), min(b, row.end)
        width = end - start
        value, status, limit = assays[j]
        raw_value = value
        status_lengths[status] += width
        if limit is not None:
            limits.add(limit)
        if value is None:
            missing.append(width)
        else:
            widths.append(width)
            weights.append(_weight(width, row.sg if weight_mode == "mass" else 1.0))
            raw_values.append(value)
            if top_cut is not None and value > top_cut:
                capped.append(width)
                value = top_cut
            values.append(value)
        if indices:
            contributors.append({"source_index": indices[j], "start": start, "end": end, "length": width,
                                 "weight": 0.0 if value is None else _physical_weight(weights[-1]),
                                 "grade": value, "raw_grade": raw_value, "status": status})
    known, absent, gap = _lengths(b - a, math.fsum(widths), math.fsum(missing))
    total = _scaled_total(weights)
    record = {"start": a, "end": b, "grade": _mean_grade(values, weights, total),
              "sampled_length": known, "missing_grade_length": absent, "gap_length": gap,
              "weight_mode": weight_mode, "status_lengths": dict(status_lengths),
              "below_dl_length": status_lengths.get("BELOW_DETECTION_LIMIT", 0.0),
              "detection_limits": sorted(limits)}
    if top_cut is not None:
        record.update(capped_length=math.fsum(capped), raw_grade=_mean_grade(raw_values, weights, total))
    if report_weight:
        record["weight_sum"] = _physical_weight(total) if weights else 0.0
    if indices is not None:
        record["contributors"] = contributors
    return record


def _spatial_attributes(record, trace, bench, bench_origin, bench_height):
    a, b = record["start"], record["end"]
    start, middle, end = interpolate_md(trace, [a, a * .5 + b * .5, b])
    record.update(start_enr=start["enr"], mid_enr=middle["enr"], end_enr=end["enr"])
    if bench is not None:
        bottom = bench_origin + bench * bench_height
        top = bench_origin + (bench + 1) * bench_height
        if not math.isfinite(bottom) or not math.isfinite(top):
            raise ValueError("bench elevations exceed the finite range")
        record.update(bench_index=bench, bench_bottom=bottom, bench_top=top)


def composite(intervals, length=None, *, start=None, end=None, sentinel=-99.0, tolerance=1e-7,
              allow_negative=False, below_dl_policy="half_dl", weight_mode="length",
              respect_domains=False, top_cut=None, min_composite_length=None, residual_policy="keep",
              mode="downhole", bench_height=None, bench_origin=0.0, collar=None, stations=None,
              include_contributors=False) -> list[dict]:
    """Composite by recovered length or mass at constant cross section.

    Each lithology change and each respected domain restarts accumulation.
    Keep/distribute flag short recovered lengths, merge joins a short tail
    or undersampled bin to its predecessor, and discard drops such bins.
    Distribute uses equal spans no longer than the requested length.
    Bench mode uses level crossings only and preserves the bench boundaries.
    """
    _check_spans(mode, length, bench_height, bench_origin, collar, stations, residual_policy)
    _check_assays(top_cut, min_composite_length, tolerance, weight_mode, below_dl_policy)
    source_index = None
    if include_contributors:
        intervals = list(intervals)
        source_index = {id(row): i for i, row in enumerate(intervals)}
    source = _intervals(intervals)
    if not source:
        return []
    lower = source[0].start if start is None else float(start)
    upper = max(row.end for row in source) if end is None else float(end)
    if not (math.isfinite(lower) and math.isfinite(upper) and 0 <= lower < upper):
        raise ValueError("invalid composite domain")

    trace = None
    if stations is not None:
        stations = list(stations)
        trace = minimum_curvature(collar, stations, end_depth=max(upper, max((s.md for s in stations), default=0)))
    rows, assays, indices = _clip(source, lower, upper, tolerance, sentinel, allow_negative,
                                  below_dl_policy, weight_mode, source_index)
    report_weight = include_contributors or top_cut is not None or mode == "bench"
    result, left = [], 0
    runs = _domain_runs(rows, lower, upper, respect_domains)
    spans = _composite_spans(runs, length, residual_policy, min_composite_length, rows, assays, trace,
                             bench_height if mode == "bench" else None, bench_origin)
    for a, b, domain, lithology, bench in spans:
        while left < len(rows) and rows[left].end <= a:
            left += 1
        record = _integrate(a, b, rows, assays, indices if include_contributors else None,
                            left, weight_mode, top_cut, report_weight)
        record.update(domain=domain, below_dl_policy=below_dl_policy)
        if lithology is not None:
            record["lithology"] = lithology
        if min_composite_length is not None:
            record["meets_min_length"] = record["sampled_length"] >= min_composite_length
        if trace is not None:
            _spatial_attributes(record, trace, bench, bench_origin, bench_height)
        result.append(record)
    return result

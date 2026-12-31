"""Interval validation, coverage and detection-limit policy."""

from dataclasses import KW_ONLY, dataclass
import math
from numbers import Real


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    grade: float | str | None = None
    _: KW_ONLY
    sg: float | None = None
    domain: str | None = None
    status: str | None = None
    lithology: str | None = None


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _validate_interval(row, *, clip_start=False):
    if not (_finite(row.start) and _finite(row.end) and row.start < row.end and (clip_start or row.start >= 0)):
        raise ValueError("invalid From-To interval")
    if row.grade is not None and not isinstance(row.grade, str) and not _finite(row.grade):
        raise ValueError("non-finite grade")


def _intervals(intervals, *, clip_start=False):
    rows = list(intervals)
    for row in rows:
        _validate_interval(row, clip_start=clip_start)
    return sorted(rows, key=lambda row: (row.start, row.end))


def _grade(row, *, sentinel=-99.0, allow_negative=False, below_dl_policy="half_dl"):
    """Return the usable grade, original observation status and numeric limit."""
    value = row.grade
    if value is None or value == sentinel or row.status == "MISSING":
        status, value = "MISSING", None
    elif isinstance(value, str) or row.status == "BELOW_DETECTION_LIMIT":
        if isinstance(value, str):
            token = value.strip()
            if not token.startswith("<"):
                raise ValueError("expected a numeric grade or '<' and a detection limit")
            try:
                value = float(token[1:])
            except ValueError as exc:
                raise ValueError("below detection limit requires an explicit numeric limit") from exc
        if not _finite(value) or value <= 0:
            raise ValueError("positive finite detection limit required")
        if row.status not in (None, "BELOW_DETECTION_LIMIT"):
            raise ValueError("conflicting below detection limit status")
        if below_dl_policy == "error":
            raise ValueError("below detection limit observation rejected by policy")
        substitute = {"half_dl": value * .5, "zero": 0.0, "dl": value, "missing": None}
        return substitute[below_dl_policy], "BELOW_DETECTION_LIMIT", value
    else:
        if value < 0 and not allow_negative:
            raise ValueError("undeclared negative grade in From-To interval")
        status = "TRUE_ZERO" if value == 0 else "OBSERVED"
    if row.status is not None and row.status != status:
        raise ValueError("grade and declared status disagree")
    return value, status, None


def interval_issues(intervals, *, start=None, end=None, tolerance=1e-7) -> dict:
    if (not _finite(tolerance) or tolerance < 0
            or any(not _finite(v) or v < 0 for v in (start, end) if v is not None)
            or (start is not None and end is not None and start > end)):
        raise ValueError("invalid interval audit domain or tolerance")
    rows = _intervals(intervals, clip_start=start is not None)
    covered_to = start
    gaps, overlaps, out_of_bounds = [], [], []
    for row in rows:
        a = max(start, row.start) if start is not None else row.start
        b = min(end, row.end) if end is not None else row.end
        if a != row.start or b != row.end:
            out_of_bounds.append((row.start, row.end))
        if b <= a:
            continue
        if covered_to is None:
            covered_to = a
        if a > covered_to + tolerance:
            gaps.append((covered_to, a))
        if a < covered_to - tolerance:
            overlaps.append((a, min(covered_to, b)))
        covered_to = max(covered_to, b)
    if end is not None and covered_to is not None and end > covered_to + tolerance:
        gaps.append((covered_to, end))
    return {"gaps": gaps, "overlaps": overlaps, "out_of_bounds": out_of_bounds}

"""Native schedules, ventilation, pit reports and alignment strings."""

from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal
import math
from pathlib import Path
import re

from scipy.spatial import cKDTree


def _entities(path, entity):
    lines = Path(path).read_text(encoding="gb18030").splitlines()
    if len(lines) < 4 or lines[1] != "file_version=3DMine_2009":
        raise ValueError("unsupported topic string-file version")
    offset = lines.index("end_of_model_file") + 1
    if offset == len(lines):
        raise ValueError("topic contains no entities")
    while offset < len(lines):
        header = re.fullmatch(r"(\w+),([0-9]+),", lines[offset])
        if header is None or header[1] != entity:
            raise ValueError(f"unsupported entity header at line {offset + 1}")
        end = offset + 1 + int(header[2])
        if end > len(lines) or end <= offset + 1:
            raise ValueError(f"truncated entity at line {offset + 1}")
        yield lines[offset + 1:end]
        offset = end


def _points(lines):
    points = [tuple(map(float, line.rstrip(",").split(","))) for line in lines]
    if any(len(p) != 3 or not all(map(math.isfinite, p)) for p in points):
        raise ValueError("expected finite XYZ triplets")
    return points


def audit_ventilation(path, *, snap_m=0.0):
    """Check stored flow balances from signed branch flows and native XYZ endpoints."""
    if not math.isfinite(snap_m) or snap_m < 0:
        raise ValueError("endpoint tolerance must be finite and nonnegative")
    branches = []
    for rec in _entities(path, "DbVentBranch"):
        role, count = int(rec[1]), int(rec[2])
        if count < 2 or len(rec) - count not in {13, 26, 28}:
            raise ValueError("unsupported ventilation branch layout")
        points = _points(rec[3:3 + count])
        flow = Decimal(rec[count + 11])  # precedes pressure and any fan or regulator fields
        if not flow.is_finite():
            raise ValueError("nonfinite branch flow")
        branches.append((points[0], points[-1], role, flow))
    nodes = sorted({point for a, b, _, _ in branches for point in (a, b)})
    parent = list(range(len(nodes)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    pairs = cKDTree(nodes).query_pairs(snap_m) if snap_m else set()
    for i, j in sorted(pairs):
        parent[root(j)] = root(i)
    groups = defaultdict(list)
    resolved = {}
    for i, point in enumerate(nodes):
        representative = root(i)
        groups[representative].append(point)
        resolved[point] = representative
    if any(math.dist(a, b) > snap_m for members in groups.values()
           for i, a in enumerate(members) for b in members[i + 1:]):
        raise ValueError("ambiguous chained endpoint match")

    flux = defaultdict(list)
    for a, b, role, flow in branches:
        i, j = resolved[a], resolved[b]
        if i == j:
            raise ValueError("a branch collapses under the endpoint tolerance")
        flux[i].append((role, -flow))
        flux[j].append((role, flow))
    interior, external = [], []
    dangling = 0
    for incident in flux.values():
        balance = sum(q for _, q in incident)
        if len(incident) == 1 and incident[0][0] in {1, 2}:
            external.append(balance)
        else:
            interior.append(balance)
            dangling += len(incident) == 1
    return {"branch_count": len(branches), "node_count": len(groups),
            "boundary_nodes": len(external), "unmarked_terminal_nodes": dangling,
            "nonzero_flow_branches": sum(flow != 0 for _, _, _, flow in branches),
            "endpoint_tolerance_m": snap_m,
            "merged_endpoint_groups": sum(len(g) > 1 for g in groups.values()),
            "max_internal_residual_m3_s": float(max(map(abs, interior), default=0)),
            "net_boundary_flow_m3_s": float(sum(external))}


def audit_schedule(path):
    lengths = []
    segments = 0
    for rec in _entities(path, "DbUgSchedularBranch"):
        count = int(rec[6])
        if count < 2 or len(rec) != count + 13:
            raise ValueError("unsupported schedule branch layout")
        points = _points(rec[7:7 + count])
        lengths.append(math.fsum(math.dist(a, b) for a, b in zip(points, points[1:])))
        segments += count - 1
    return {"branch_count": len(lengths), "segment_count": segments,
            "total_alignment_length_m": math.fsum(lengths)}


def audit_schedule_periods(path, report_path):
    """Read native report totals and reconcile monthly quantities with the saved branches."""
    lines = Path(report_path).read_text(encoding="gb18030").splitlines()
    if "掘进计划报告" not in lines:
        raise ValueError("not a native development schedule report")
    fields = dict(re.split(r"[:=]", line, maxsplit=1) for line in lines if ":" in line or "=" in line)
    try:
        begin, end = (date(*map(int, fields[key].split("-"))) for key in ("开始日期", "结束日期"))
        horizon = int(fields["工程总时间"].removesuffix("天"))
        peak = int(fields["最大活动数"].removesuffix("个"))
        count = int(fields["掘进分枝数目"].removesuffix("个"))
        native_length = float(fields["总长度"].removesuffix("米"))
        native_volume = float(fields["总掘进体积"].removesuffix("立方米"))
    except KeyError as exc:
        raise ValueError(f"missing development schedule field {exc}") from exc
    if (not 0 < horizon <= 36525 or (end - begin).days != horizon or
            not all(math.isfinite(x) and x > 0 for x in (native_length, native_volume))):
        raise ValueError("invalid development schedule totals")

    branches, profiles = [], set()
    for row in _entities(path, "DbUgSchedularBranch"):
        vertices = int(row[6])
        if vertices < 2 or len(row) != vertices + 13:
            raise ValueError("unsupported schedule branch layout")
        points = _points(row[7:7 + vertices])
        length = math.fsum(math.dist(a, b) for a, b in zip(points, points[1:]))
        offset, advance = int(row[1]), float(row[7 + vertices])
        if offset < 0 or not 0 < advance < math.inf or not 0 < length < math.inf:
            raise ValueError("invalid development branch timing")
        branches.append((offset, advance, length))
        profiles.add(tuple(row[2:6]))

    total = math.fsum(length for _, _, length in branches)
    bounds = [(offset, offset + math.ceil(length / advance)) for offset, advance, length in branches]
    events = Counter()
    for start, stop in bounds:
        events[start] += 1
        events[stop] -= 1
    active = actual_peak = 0
    for day in sorted(events):
        active += events[day]
        actual_peak = max(actual_peak, active)
    if (len(branches) != count or len(profiles) != 1 or not bounds or abs(total - native_length) > .01
            or max(b for _, b in bounds) != horizon or actual_peak != peak):
        raise ValueError("saved branches do not reconcile with the uniform-profile native report")
    section_area = native_volume / total
    periods = []
    start = begin
    while start < end:
        next_month = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
        stop = min(next_month, end)
        lo, hi = (start - begin).days, (stop - begin).days
        amount = math.fsum(min(length, max(0, (hi - offset) * rate)) -
                           min(length, max(0, (lo - offset) * rate)) for offset, rate, length in branches)
        periods.append({"from": start.isoformat(), "until": stop.isoformat(),
                        "length_m": amount, "allocated_volume_m3": amount * section_area})
        start = stop
    return {"start_date": begin.isoformat(), "finish_date": end.isoformat(), "duration_days": horizon,
            "peak_active_branches": peak, "branch_count": count, "native_length_m": native_length,
            "native_volume_m3": native_volume, "months": periods}


def audit_pit_report(path):
    """Check the native optimisation table and its reported mass balances."""
    text = Path(path).read_text(encoding="gb18030")
    if not text.startswith("3DMine境界优化报告"):
        raise ValueError("not a native pit optimisation report")
    scenarios = []
    for line in text.splitlines():
        cols = [part.strip() for part in line.split("\t")]
        if len(cols) != 8 or not cols[0].startswith(("优化境界", "嵌套坑_")):
            continue
        floor, volume, ore, rock, total, strip, value = map(float, cols[1:])
        if (not all(map(math.isfinite, (floor, volume, ore, rock, total, strip, value)))
                or min(volume, ore, rock) < 0 or abs(ore + rock - total) > .021):
            raise ValueError("native report mass balance or numeric fields are invalid")
        scenarios.append({"name": cols[0], "floor_m": floor, "volume_m3": volume, "ore_tonnes": ore,
                          "rock_tonnes": rock, "total_tonnes": total, "strip_ratio": strip, "value": value})
    if len(scenarios) < 2 or scenarios[0]["name"] != "优化境界":
        raise ValueError("native report has no result and scenarios")
    return {"optimum": scenarios[0], "scenario_count": len(scenarios) - 1, "scenarios": scenarios}


def read_alignment_strings(path):
    lines = Path(path).read_text(encoding="gb18030").splitlines()
    if len(lines) < 4 or lines[1] != "file_version=3DMine_2009":
        raise ValueError("unsupported native alignment file")
    start = lines.index("0,0,0,0,0,0,0,0,") + 1
    polylines, points = [], []
    for line in lines[start:]:
        if not line.strip() or line == "end_of_model_file":
            break
        row = line.split(",")
        if row[0] == "0":
            if not points:
                raise ValueError("native alignment terminator has no preceding vertices")
            polylines.append({"vertices": points, "closed": len(points) > 2 and points[0] == points[-1]})
            points = []
        else:
            if not row[0].isdigit() or len(row) < 4:
                raise ValueError("invalid native alignment record")
            points.extend(_points([",".join(row[1:4])]))
    if points or not polylines:
        raise ValueError("native alignment has missing polyline terminators")
    return polylines


def audit_block_volume(report):
    """Sum cell volumes independently from native cell dimensions and counts."""
    if report["schema"] != "dmine-block-report/v1":
        raise ValueError("unsupported native block report")
    result = {}
    for key in ("full_model", "inside_solid"):
        record = report[key]
        if record is None:
            continue
        dimensions = record["size_counts"]
        if any(any(not math.isfinite(d) or d <= 0 for d in row[:3])
               or type(row[3]) is not int or row[3] < 1 for row in dimensions):
            raise ValueError("invalid native cell dimensions")
        count = sum(n for _, _, _, n in dimensions)
        native = record["volume_m3"]
        if count != record["block_count"] or not math.isfinite(native) or native <= 0:
            raise ValueError("block histogram disagrees with native report")
        independent = math.fsum(x * y * z * n for x, y, z, n in dimensions)
        result[key] = {"block_count": count, "native_volume_m3": native, "l0_volume_m3": independent,
                       "relative_residual": abs(independent - native) / native}
    return result

"""Minimum curvature surveys, measured-depth interpolation and bench crossings."""

from bisect import bisect_right
from dataclasses import dataclass
import math
from numbers import Real

from .intervals import _finite


@dataclass(frozen=True)
class Station:
    md: float
    azimuth: float
    dip: float


def _direction(station: Station) -> tuple:
    if not (math.isfinite(station.md) and station.md >= 0 and
            0 <= station.azimuth <= 360 and -90 <= station.dip <= 90):
        raise ValueError("invalid survey station")
    az, dip = (math.radians(math.remainder(angle, 360.0)) for angle in (station.azimuth, station.dip))
    return math.cos(dip) * math.sin(az), math.cos(dip) * math.cos(az), math.sin(dip)


class _Trace(list):
    """Keep endpoint tangents without adding fields to the serialized records."""


def _ratio(angle):
    return 1 + angle**2 / 12 if angle < 1e-6 else 2 * math.tan(angle / 2) / angle


def minimum_curvature(collar, stations, *, end_depth=None) -> list[dict]:
    """SPE-84246 in E/N/R. Azimuth is clockwise from north, dip negative down."""
    position = tuple(map(float, collar))
    if len(position) != 3 or any(not math.isfinite(value) for value in position):
        raise ValueError("finite 3D collar required")
    surveys = sorted(stations, key=lambda s: s.md)
    if not surveys:
        raise ValueError("measured survey required")
    first = surveys[0]
    if first.md > 0:
        surveys.insert(0, Station(0, first.azimuth, first.dip))
    if end_depth is not None:
        if not math.isfinite(end_depth) or end_depth < surveys[-1].md:
            raise ValueError("end depth precedes last survey")
        if end_depth > surveys[-1].md:
            last = surveys[-1]
            surveys.append(Station(end_depth, last.azimuth, last.dip))
    directions = [_direction(station) for station in surveys]
    trace = _Trace([{"md": surveys[0].md, "enr": position, "dogleg_deg": 0.0, "dls_deg_per_30m": 0.0}])
    trace.surveys = tuple(surveys)
    trace.depths = tuple(s.md for s in surveys)
    trace.directions = tuple(directions)
    for i in range(1, len(surveys)):
        length = surveys[i].md - surveys[i - 1].md
        if length <= 0:
            raise ValueError("duplicate measured depth")
        a, b = directions[i - 1:i + 1]
        # Stable for both near-zero doglegs and near-antipodal tangents.
        dogleg = 2 * math.atan2(math.dist(a, b), math.hypot(*(x + y for x, y in zip(a, b))))
        if math.pi - dogleg < 1e-10:
            raise ValueError("antipodal surveys do not define a unique curvature plane")
        ratio = _ratio(dogleg)
        position = tuple(p + (x + y) * .5 * ratio * length for p, x, y in zip(position, a, b))
        severity = math.degrees(dogleg) * 30 / length
        if not all(map(math.isfinite, (*position, severity))):
            raise ValueError("survey position or dogleg severity exceeds the finite range")
        trace.append({"md": surveys[i].md, "enr": position, "dogleg_deg": math.degrees(dogleg),
                      "dls_deg_per_30m": severity})
    return trace


def _at_depth(trace, md):
    if not _finite(md) or not trace.depths[0] <= md <= trace.depths[-1]:
        raise ValueError("measured depth outside survey trace")
    i = bisect_right(trace.depths, md) - 1
    station = trace.surveys[i]
    position, a = trace[i]["enr"], trace.directions[i]
    length = md - station.md
    if length == 0:
        tangent, azimuth, dip = a, station.azimuth, station.dip
    else:
        b = trace.directions[i + 1]
        theta = math.radians(trace[i + 1]["dogleg_deg"])
        angle = theta * (length / (trace.depths[i + 1] - station.md))
        if theta == 0:
            tangent = a
        else:
            # SLERP in the dogleg plane. A midpoint basis avoids cancellation
            # of large weights for bends exceeding a right angle.
            if theta > math.pi / 2:
                plus = tuple(x + y for x, y in zip(a, b))
                minus = tuple(y - x for x, y in zip(a, b))
                c = math.cos(angle - theta / 2) / math.hypot(*plus)
                s = math.sin(angle - theta / 2) / math.hypot(*minus)
                tangent = tuple(c * x + s * y for x, y in zip(plus, minus))
            else:
                c = math.sin(theta - angle) / math.sin(theta)
                s = math.sin(angle) / math.sin(theta)
                tangent = tuple(c * x + s * y for x, y in zip(a, b))
            norm = math.hypot(*tangent)
            tangent = tuple(x / norm for x in tangent)
        scale = length * (_ratio(angle) / 2)
        position = tuple(p + (x + y) * scale for p, x, y in zip(position, a, tangent))
        if not all(map(math.isfinite, position)):
            raise ValueError("interpolated survey position exceeds the finite range")
        east, north, up = tangent
        horizontal = math.hypot(east, north)
        azimuth = (math.degrees(math.atan2(east, north)) % 360 if horizontal > 1e-14 else station.azimuth)
        if azimuth == 360:
            azimuth = 0.0
        dip = math.degrees(math.atan2(up, horizontal))
    return {"md": md, "enr": position, "tangent": tangent, "azimuth_deg": azimuth, "dip_deg": dip}


def interpolate_md(collar, stations=None, depths=None, *, end_depth=None) -> list[dict]:
    """Interpolate one or many MDs, preserving request order and returning a list.

    Accepts either (collar, stations, depths) or (minimum_curvature(...), depths).
    The latter requires the live trace since serialized positions alone do
    not determine the plane of a single bend.
    """
    if isinstance(collar, _Trace):
        trace = collar
        if depths is None:
            depths = stations
        elif stations is not None:
            raise ValueError("supply depths once for a precomputed trace")
        if end_depth is not None:
            trace = minimum_curvature(trace[0]["enr"], trace.surveys, end_depth=end_depth)
    else:
        if stations is None:
            raise ValueError("survey stations required")
        trace = minimum_curvature(collar, stations, end_depth=end_depth)
    if depths is None:
        raise ValueError("measured depths required")
    requested = [depths] if isinstance(depths, Real) else depths
    return [_at_depth(trace, md) for md in requested]


def _bench_spans(trace, lower, upper, height, origin):
    """Split at level crossings, including two crossings in a single dogleg."""
    from scipy.optimize import brentq

    def elevation(md):
        return _at_depth(trace, md)["enr"][2]

    def vertical(md):
        return _at_depth(trace, md)["tangent"][2]

    # A dogleg is shorter than pi and its vertical tangent can have at
    # most one interior zero. Split there before bracketing level roots.
    knots = [lower, *(md for md in trace.depths if lower < md < upper), upper]
    cuts = [lower]
    for start, end in zip(knots, knots[1:]):
        monotone = [start, end]
        first, last = vertical(start), vertical(end)
        if first < 0 < last or last < 0 < first:
            monotone.insert(1, brentq(vertical, start, end, xtol=1e-13))
        for a, b in zip(monotone, monotone[1:]):
            z_min, z_max = sorted((elevation(a), elevation(b)))
            low, high = (z_min - origin) / height, (z_max - origin) / height
            if not math.isfinite(high - low) or high - low + len(cuts) > 1_000_001:
                raise ValueError("composite domain requires more than one million bins")
            roots = []
            for level in range(math.floor(low) + 1, math.ceil(high)):
                z = origin + level * height
                if z_min < z < z_max:
                    root = brentq(lambda md: elevation(md) - z, a, b, xtol=1e-13)
                    if a < root < b:
                        roots.append(root)
            cuts.extend(sorted(roots))
            cuts.append(b)
    # A station inside a bench or a tangency is not a bench boundary.
    previous, left = None, lower
    for a, b in zip(cuts, cuts[1:]):
        bench = math.floor((elevation(a * .5 + b * .5) - origin) / height)
        if previous is not None and bench != previous:
            yield left, a, previous
            left = a
        previous = bench
    yield left, upper, previous

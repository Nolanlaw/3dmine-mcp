"""Contiguous lithology runs and measured-depth or bench bin boundaries."""

import math

from .trajectory import _bench_spans


def _domain_runs(rows, lower, upper, respect_domains):
    """Yield contiguous runs, retaining unlogged spans as gaps."""
    lithology = any(row.lithology is not None for row in rows)
    if not lithology and not (respect_domains and any(row.domain is not None for row in rows)):
        yield lower, upper, None, None
        return
    a = b = lower
    key = (None, None)
    for row in rows:
        current = (row.domain if respect_domains else None, row.lithology)
        if row.start > b or current != key:
            if b > a:
                yield a, b, *key
            if row.start > b:
                yield b, row.start, None, None
            a = row.start
        b = row.end
        key = current
    if b > a:
        yield a, b, *key
    if upper > b:
        yield b, upper, None, None


def _downhole_spans(lower, upper, length, distribute):
    ratio = (upper - lower) / length
    if not math.isfinite(ratio) or ratio > 1_000_000:
        raise ValueError("composite domain requires more than one million bins")
    count = max(1, math.ceil(ratio - 1e-10))
    step = (upper - lower) / count if distribute else length
    for i in range(count):
        a = lower + i * step
        b = upper if i == count - 1 else lower + (i + 1) * step
        if a >= b:
            raise ValueError("composite length below depth precision")
        yield a, b, None


def _composite_spans(runs, length, policy, minimum, rows, assays, trace, bench_height, bench_origin):
    """Merge boundaries before integration so grades are never averaged twice."""
    total = left = 0
    for lower, upper, domain, lithology in runs:
        pending = None
        spans = (_downhole_spans(lower, upper, length, policy == "distribute") if bench_height is None
                 else _bench_spans(trace, lower, upper, bench_height, bench_origin))
        for a, b, bench in spans:
            total += 1
            if total > 1_000_000:
                raise ValueError("composite domain requires more than one million bins")
            short = bench is None and b == upper and (b - a) / length < 1 - 1e-10
            if minimum is not None and policy in {"merge", "discard"}:
                while left < len(rows) and rows[left].end <= a:
                    left += 1
                recovered = []
                for j in range(left, len(rows)):
                    if rows[j].start >= b:
                        break
                    if assays[j][0] is not None:
                        recovered.append(min(rows[j].end, b) - max(rows[j].start, a))
                short = short or math.fsum(recovered) < minimum
            if short and policy == "discard":
                continue
            if short and policy == "merge" and pending is not None:
                a = pending[0]
            elif pending is not None:
                yield pending
            pending = a, b, domain, lithology, bench
        if pending is not None:
            yield pending

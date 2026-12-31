"""Keep weights as binary mantissa/exponent pairs until a physical total is needed."""

import math


def _weight(length, sg):
    # Neither product nor reciprocal needs to be representable as a float.
    a, i = math.frexp(length)
    b, j = math.frexp(sg)
    return a * b, i + j


def _scaled_total(weights):
    if not weights:
        return 0.0, 0
    exponent = max(e for _, e in weights)
    total = math.fsum(math.ldexp(m, e - exponent) for m, e in weights)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("positive finite composite weight required")
    return total, exponent


def _physical_weight(weight):
    try:
        result = math.ldexp(*weight)
    except OverflowError as exc:
        raise ValueError("composite weight exceeds the float64 range") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError("physical composite weight cannot be represented as a positive finite float")
    return result


def _mean_grade(values, weights, total):
    if not values:
        return None
    low, high = min(values), max(values)
    if low == high:
        return float(low)
    # Scale the numerator independently: a tiny weight can multiply a huge grade.
    products = []
    for value, (m, exponent) in zip(values, weights, strict=True):
        if value:
            fraction, shift = math.frexp(value)
            products.append((m * fraction, exponent + shift))
    scale = max(e for _, e in products)
    numerator = math.fsum(math.ldexp(m, e - scale) for m, e in products)
    try:
        result = math.ldexp(numerator / total[0], scale - total[1])
    except OverflowError as exc:
        raise ValueError("composite grade overflow") from exc
    if not math.isfinite(result):
        raise ValueError("nonfinite composite grade")
    return min(high, max(low, result))

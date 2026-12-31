"""Canonical exchange bytes, digests, field contracts and common assay rules."""

import hashlib
import json
from math import isfinite

_GRADE_LIMITS = {"percent": 100.0, "fraction": 1.0, "g/t": 1_000_000.0}
_ASSAY_UNITS = {"grade": _GRADE_LIMITS.keys(), "bulk_density": {"t/m3", "kg/m3", "g/cm3"}}


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def decode_json(raw):
    return json.loads(raw.decode("utf-8", errors="strict"), object_pairs_hook=_unique)


def _require_keys(value, keys):
    if type(value) is not dict or value.keys() != set(keys):
        raise ValueError(f"expected fields {', '.join(keys)}")


def _number(value):
    return type(value) in {int, float} and isfinite(value)


def _validate_assays(values, units):
    """Apply the same single-component mass limits to geometry and both tables."""
    if type(values) is not dict:
        raise ValueError("assays must be an object")
    for name, value in values.items():
        spec = units.get(name)
        if not isinstance(spec, dict) or not _number(value):
            raise ValueError("an assay lacks unit provenance or a finite value")
        role, unit = spec.get("role"), spec.get("unit")
        if unit not in _ASSAY_UNITS.get(role, ()):
            raise ValueError("invalid assay unit")
        if role == "grade" and not 0 <= value <= _GRADE_LIMITS[unit]:
            raise ValueError(f"{name} grade outside physical bounds for {unit}")
        if role == "bulk_density" and value <= 0:
            raise ValueError(f"{name} bulk density must be positive")

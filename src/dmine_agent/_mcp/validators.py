"""Fast paths prove a subset of Draft 2020-12. Failures defer to Draft."""

from math import isfinite
import re
import sys

from .schemas import (BOOL, INT, NUM, OBJ, _DIGEST, _FAST_INT_BITS, _OUTPUT_MODES, _SIZE,
                      _projection_schema, array)

_MAX_DEPTH = 128


def _integer(value):
    return type(value) is int and value.bit_length() <= _FAST_INT_BITS


def _number(value):
    return (type(value) is float and isfinite(value)) or _integer(value)


def _plain_json(value):
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > _MAX_DEPTH:
            return False
        if item is None or type(item) in (str, bool):
            continue
        if type(item) is dict:
            for key, child in item.items():
                if type(key) is not str:
                    return False
                stack.append((child, depth + 1))
        elif type(item) is list:
            stack.extend((child, depth + 1) for child in item)
        elif not _number(item):
            return False
    return True


def _require_finite(value):
    from numbers import Real

    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > _MAX_DEPTH:
            raise ValueError("JSON nesting exceeds the depth limit")
        if isinstance(item, (dict, list, tuple)):
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, depth + 1) for child in children)
        elif isinstance(item, Real) and not isinstance(item, (bool, int)) and not isfinite(item):
            raise ValueError("JSON numbers must be finite")


def normalize_integers(schema, value):
    """Follow only declared schema edges. Free-form objects and numbers stay untouched."""
    kind = schema.get("type")
    if kind == "integer" and type(value) is float and isfinite(value) and value.is_integer():
        return int(value)
    if kind == "object" and "properties" in schema:
        fields = schema["properties"]
        return {key: normalize_integers(fields[key], item) if key in fields else item
                for key, item in value.items()}
    if kind == "array" and "items" in schema:
        child = schema["items"]
        if child.get("type") in ("integer", "object", "array"):
            return [normalize_integers(child, item) for item in value]
    return value


def _numeric_rows(rows, width, indices):
    # Avoid a validator call and a generator allocation per coordinate.
    for row in rows:
        if type(row) is not list or len(row) != width:
            return False
        if indices:
            for v in row:
                if type(v) is not int or v < 0 or v.bit_length() > _FAST_INT_BITS:
                    return False
        else:
            for v in row:
                if type(v) is float:
                    if not isfinite(v):
                        return False
                elif type(v) is not int or v.bit_length() > _FAST_INT_BITS:
                    return False
    return True


def _fallback(_):
    return False


def _array_check(schema):
    lo, hi = schema.get("minItems", 0), schema.get("maxItems", sys.maxsize)
    item = schema["items"]
    if item == array({"type": "integer", "minimum": 0}, exact=3):
        return lambda v: type(v) is list and lo <= len(v) <= hi and _numeric_rows(v, 3, True)
    if item in (array(NUM, exact=2), array(NUM, exact=3)):
        width = item["minItems"]
        return lambda v: type(v) is list and lo <= len(v) <= hi and _numeric_rows(v, width, False)
    check = _compile_check(item)
    return lambda v: type(v) is list and lo <= len(v) <= hi and all(map(check, v))


def _compile_check(schema):
    """Prove a subset of Draft 2020-12 for plain JSON. False always means use Draft."""
    if schema == {}:
        return _plain_json
    if schema == _DIGEST:
        pattern = re.compile(schema["pattern"])
        return lambda v: type(v) is str and pattern.fullmatch(v) is not None
    if schema == _SIZE:
        return lambda v: _integer(v) and v >= 0
    if schema == NUM:
        return _number
    if schema == INT:
        return _integer
    if schema == BOOL:
        return lambda v: type(v) is bool
    if schema == OBJ:
        return lambda v: type(v) is dict and _plain_json(v)
    if schema == {"type": ["number", "null"]}:
        return lambda v: v is None or _number(v)
    keys = schema.keys()
    kind = schema.get("type")
    if keys == {"enum"}:
        return lambda v: type(v) is str and v in schema["enum"]
    if keys == {"const"}:
        return lambda v: type(v) is str and v == schema["const"]
    if kind == "string" and keys <= {"type", "minLength", "maxLength"}:
        lo, hi = schema.get("minLength", 0), schema.get("maxLength", sys.maxsize)
        return lambda v: type(v) is str and lo <= len(v) <= hi
    if kind == "integer" and keys == {"type", "minimum", "maximum"}:
        return lambda v: _integer(v) and schema["minimum"] <= v <= schema["maximum"]
    if kind == "number" and keys == {"type", "exclusiveMinimum"}:
        return lambda v: _number(v) and v > schema["exclusiveMinimum"]
    if kind == "array" and "items" in schema and keys <= {"type", "items", "minItems", "maxItems"}:
        return _array_check(schema)
    if kind == "object" and keys <= {"type", "properties", "required", "additionalProperties"}:
        return _object_check(schema)
    return _fallback


def _object_check(schema):
    checks = {k: _compile_check(s) for k, s in schema.get("properties", {}).items()}
    required = frozenset(schema.get("required", ()))
    additional = schema.get("additionalProperties", True)
    if isinstance(additional, dict):
        extra = _compile_check(additional)
    else:
        extra = _plain_json if additional else _fallback

    def check_object(value):
        return (type(value) is dict and required.issubset(value)
                and all(type(k) is str and checks.get(k, extra)(v) for k, v in value.items()))

    return check_object


_PROJECTION_CHECKS = {mode: _compile_check(_projection_schema(mode)) for mode in _OUTPUT_MODES[1:]}

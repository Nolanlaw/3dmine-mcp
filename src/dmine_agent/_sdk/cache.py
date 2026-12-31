"""Value snapshots and a byte-limited LRU committed only after plan verification."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
import json
import math
import re
import sys
from types import MemberDescriptorType

_NONFINITE = "non-finite numeric value is not permitted"


def _children(value):
    """Traverse retained references without materializing a second object array."""
    if isinstance(value, Mapping):
        yield from chain.from_iterable(value.items())
    elif isinstance(value, (list, tuple, set, frozenset)):
        yield from value
    else:
        np = sys.modules.get("numpy")
        if np is not None and isinstance(value, (np.ndarray, np.void)):
            if value.dtype.names:
                for name in value.dtype.names:
                    yield value[name]
            elif value.dtype.hasobject:
                yield from value.flat
    if hasattr(value, "__dict__"):
        yield vars(value)
    if hasattr(type(value), "__slots__"):
        for cls in type(value).__mro__:
            for name, slot in vars(cls).items():
                if isinstance(slot, MemberDescriptorType) and hasattr(value, name):
                    yield getattr(value, name)


def _check_number(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(_NONFINITE)
    if isinstance(value, complex) and not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise ValueError(_NONFINITE)
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in "fc":
        if not np.isfinite(value).all():
            raise ValueError(_NONFINITE)


def _json_tree(value):
    """Check every number, including values behind non-JSON types, without recursion.

    Also classify lossless JSON trees. Shared containers use deepcopy to preserve
    aliases and cycles. A non-JSON branch must never short-circuit validation.
    """
    stack, seen = [value], set()
    plain = True
    while stack:
        item = stack.pop()
        kind = type(item)
        if kind in (str, bool, type(None)):
            continue
        if kind is int:
            if item.bit_length() > 2048:  # May exceed the interpreter's decimal digit limit.
                plain = False
            continue
        if kind is float:
            if not math.isfinite(item):
                raise ValueError(_NONFINITE)
            continue
        if id(item) in seen:
            plain = False
            continue
        seen.add(id(item))
        if kind is list:
            stack.extend(item)
        elif kind is dict:
            if not all(type(key) is str for key in item):
                plain = False
                stack.extend(item)
            stack.extend(item.values())
        else:
            plain = False
            _check_number(item)
            stack.extend(_children(item))
    return plain


def _object_size(value, seen, budget=None):
    """Measure shared Python objects once. Stop as soon as admission is impossible."""
    size = 0
    stack = [iter((value,))]
    while stack:
        try:
            item = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        if id(item) in seen:
            continue
        seen.add(id(item))
        size += sys.getsizeof(item)
        if budget is not None and size > budget:
            return size
        stack.append(_children(item))
    return size


@dataclass(frozen=True)
class _CopiedValue:
    value: object
    size: int


class _WideIntegerJSON(bytes):
    """Select the arbitrary-precision decoder without scanning for long numbers on each hit."""


_LARGE_JSON = 64 * 1024


def _cache_snapshot(value, *, budget=None):
    if _json_tree(value):
        encoded = json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) >= _LARGE_JSON and re.search(rb"[0-9]{19}", encoded):
            return _WideIntegerJSON(encoded)
        return encoded
    copied = deepcopy(value)
    return _CopiedValue(copied, _object_size(copied, set(), budget))


def _cache_size(entry):
    return len(entry) if isinstance(entry, bytes) else entry.size


def _cache_restore(entry):
    if not isinstance(entry, bytes):
        return deepcopy(entry.value)
    if type(entry) is bytes and len(entry) >= _LARGE_JSON:
        try:
            import orjson
            return orjson.loads(entry)
        except (ImportError, ValueError):
            pass
    return json.loads(entry)


class PlanCache:
    def cache_stats(self) -> dict:
        with self._cache_lock:
            return {"entries": len(self._cache), "bytes": self._cache_bytes,
                    "max_entries": self._cache_max_entries, "max_bytes": self._cache_max_bytes,
                    "hits": self._cache_hits, "misses": self._cache_misses, "evictions": self._cache_evictions}

    def _commit_cache(self, pending, accessed):
        if not pending or not self._cache_max_entries:
            return
        with self._cache_lock:
            # Replay last accesses in plan order, including hits after a staged miss.
            for key in accessed:
                if key in pending:
                    entry = pending[key]
                    size = _cache_size(entry)
                    if size > self._cache_max_bytes:
                        continue
                    if key in self._cache:
                        self._cache_bytes -= _cache_size(self._cache[key])
                    self._cache[key] = entry
                    self._cache_bytes += size
                if key in self._cache:
                    self._cache.move_to_end(key)
            while len(self._cache) > self._cache_max_entries or self._cache_bytes > self._cache_max_bytes:
                _, evicted = self._cache.popitem(last=False)
                self._cache_bytes -= _cache_size(evicted)
                self._cache_evictions += 1

"""Canonical projections and in-memory artifacts scoped to one service."""

from itertools import chain, islice
import json
import re


def _bounds(rows):
    """Numeric extrema over all records, keeping vector columns separate."""
    ranges = {}
    for row in rows:
        if isinstance(row, dict):
            values = row.items()
        elif isinstance(row, list):
            values = enumerate(row)
        else:
            values = (("value", row),)
        for field, value in values:
            if type(value) not in (int, float):
                continue
            key = str(field)
            if key not in ranges:
                ranges[key] = {"min": value, "max": value}
            else:
                span = ranges[key]
                span["min"] = min(span["min"], value)
                span["max"] = max(span["max"], value)
    return ranges


def _summarize(data, previews=None, bounds=None, prefix=""):
    summary = {}
    for key, value in data.items():
        label = prefix + key
        if isinstance(value, list):
            summary[key + "_count"] = len(value)
            if key == "centroid" and len(value) == 3:
                summary[key] = value
            if previews is not None:
                previews[label] = value[:5]
                bounds[label] = _bounds(value)
        elif isinstance(value, dict) and key in ("ordinary_kriging", "issues"):
            summary[key] = _summarize(value, previews, bounds, label + ".")
        elif isinstance(value, dict) and key != "row_counts":
            # MDB collections are keyed by hole. Never include a full hole's
            # trace or composite series just to preview the first five records.
            summary[key + "_count"] = len(value)
            if key in ("traces", "composites", "survey_stations"):
                summary[key + "_rows"] = sum(map(len, value.values()))
                if previews is not None:
                    rows = ({"hole": hole, "row": row} for hole, series in value.items() for row in series)
                    previews[label] = list(islice(rows, 5))
                    bounds[label] = _bounds(chain.from_iterable(value.values()))
        else:
            summary[key] = value
    return summary


class Projections:
    _MAX_ARTIFACTS = 32
    _MAX_BYTES = 64 * 1024 * 1024

    def __init__(self):
        from collections import OrderedDict
        from threading import Lock

        self._artifacts = OrderedDict()
        self._artifact_bytes = 0
        self._artifact_lock = Lock()

    def get_artifact(self, sha256):
        """Read immutable canonical UTF-8 data bytes by digest until eviction or service exit."""
        if not isinstance(sha256, str):
            hash(sha256)  # Unhashable IDs retain their TypeError.
            raise KeyError("invalid artifact ID")
        if not re.fullmatch("[0-9a-f]{64}", sha256):
            raise KeyError("invalid artifact ID")
        with self._artifact_lock:
            self._artifacts.move_to_end(sha256)
            return self._artifacts[sha256]

    def _store(self, digest, payload):
        if len(payload) > self._MAX_BYTES:
            raise ValueError("artifact exceeds the in-memory byte budget")
        with self._artifact_lock:
            if digest in self._artifacts:
                self._artifacts.move_to_end(digest)
                return
            while (len(self._artifacts) >= self._MAX_ARTIFACTS
                   or self._artifact_bytes + len(payload) > self._MAX_BYTES):
                self._artifact_bytes -= len(self._artifacts.popitem(last=False)[1])
            self._artifacts[digest] = payload
            self._artifact_bytes += len(payload)

    def _project(self, data, mode):
        import hashlib

        payload = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        if mode == "artifact_ref":
            self._store(digest, payload)
            return {"projection": mode, "summary": _summarize(data),
                    "artifact_ref": {"sha256": digest, "bytes": len(payload), "path": "memory://" + digest}}
        result = {"projection": mode, "full_bytes": len(payload), "full_sha256": digest}
        if mode == "diagnostic":
            result.update(previews={}, bounds={})
        result["summary"] = _summarize(data, result.get("previews"), result.get("bounds"))
        return result

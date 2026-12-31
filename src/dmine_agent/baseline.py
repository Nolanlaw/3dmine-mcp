"""Read and verify the frozen 3DMine 2017.5 installation inventory."""

import json
from pathlib import Path, PurePosixPath
import re

from ._infra.files import OPAQUE_LICENSES, installation_digest, is_link, sha256
from ._infra.paths import (
    BASELINE, INSTALL, LEGACY_SHADOW_CACHE, PROJECT, PY27_HOME, SHADOW_CACHE, WAVE5,
)

__all__ = [
    "BASELINE", "INSTALL", "LEGACY_SHADOW_CACHE", "OPAQUE_LICENSES", "PROJECT", "PY27_HOME",
    "SHADOW_CACHE", "WAVE5", "installation_digest", "inventory", "is_link", "load_baseline",
    "sha256", "verify_install",
]


def load_baseline(path: Path = BASELINE) -> dict:
    manifest = json.loads(path.read_bytes())
    if manifest.get("schema") != "3dmine-install-baseline/v1":
        raise ValueError("unsupported installation baseline")
    entries = manifest["entries"]
    for name, entry in entries.items():
        relative = PurePosixPath(name)
        if (relative.is_absolute() or relative.as_posix() != name or
                ".." in relative.parts or any(c in name for c in "\\:") or name == "."):
            raise ValueError(f"unsafe baseline path: {name}")
        if entry != ["dir"] and not (
            len(entry) == 3 and entry[0] == "file" and type(entry[1]) is int and
            entry[1] >= 0 and re.fullmatch(r"[a-f0-9]{64}", entry[2])
        ):
            raise ValueError(f"invalid baseline entry: {name}")
    return entries


def inventory(root: Path, *, opaque_digest=None) -> dict:
    if is_link(root) or not root.is_dir():
        raise ValueError("installation root must be a physical directory")
    entries = {}
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            name = path.relative_to(root).as_posix()
            if is_link(path):
                raise ValueError(f"unexpected reparse point in installation: {name}")
            if path.is_dir():
                entries[name] = ["dir"]
                pending.append(path)
            elif path.is_file():
                digest = opaque_digest(path, name) if opaque_digest is not None else sha256(path)
                entries[name] = ["file", path.stat().st_size, digest]
            else:
                raise ValueError(f"unexpected installation entry: {name}")
    return entries


def verify_install(root: Path = INSTALL, baseline: Path = BASELINE) -> dict:
    expected = load_baseline(baseline)
    actual = inventory(root, opaque_digest=installation_digest)
    missing = sorted(expected.keys() - actual.keys())
    added = sorted(actual.keys() - expected.keys())
    changed = sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
    return {"ok": not (missing or added or changed), "entries": len(actual),
            "files": sum(v[0] == "file" for v in actual.values()),
            "missing": missing, "added": added, "changed": changed}

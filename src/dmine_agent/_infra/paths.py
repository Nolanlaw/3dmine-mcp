"""Project and installation locations shared by the public entry points."""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
WAVE5 = PROJECT / ".wave5"
SHADOW_CACHE = WAVE5 / "runtime"
LEGACY_SHADOW_CACHE = PROJECT / ".shadow-runtime"
PY27_HOME = LEGACY_SHADOW_CACHE / "py27"


def find_install():
    """Use DMINE_INSTALL, otherwise look in the usual folders on local drives."""
    if configured := os.environ.get("DMINE_INSTALL"):
        return Path(configured)
    for drive in "CDEFGH":
        for folder in ("3DMine", "Program Files/3DMine", "Program Files (x86)/3DMine"):
            candidate = Path(f"{drive}:/{folder}")
            if (candidate / "bin/nt_x64/mine.pyd").is_file():
                return candidate
    return Path("C:/3DMine")


INSTALL = find_install()
BASELINE = PROJECT / "data/dmine-baseline-2017.5.json"

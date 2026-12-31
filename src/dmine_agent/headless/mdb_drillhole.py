"""Access ODBC readback, surveyed drillhole traces and interval compositing."""

from pathlib import Path

from ._drillhole import audit
from ._drillhole.compositing import composite
from ._drillhole.intervals import Interval, interval_issues
from ._drillhole.odbc import BRIDGE, read_mdb
from ._drillhole.trajectory import Station, interpolate_md, minimum_curvature

__all__ = [
    "BRIDGE", "Interval", "Station", "audit_mdb", "composite", "interpolate_md", "interval_issues",
    "minimum_curvature", "read_mdb",
]


def audit_mdb(path: Path, *, grade_field="TFe", length=2.0) -> dict:
    """Resolve the active reader once, then audit the resulting table snapshot."""
    return audit.audit_mdb(read_mdb(path), grade_field=grade_field, length=length)

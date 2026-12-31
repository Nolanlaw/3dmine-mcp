"""Read-only operations and policy decisions over the underlying audit reports."""

from math import isfinite
from pathlib import Path

from ..executors.ports import Dispatch, Route


# Keep the two replaceable reader entry points without importing the data stack at startup.
def audit_mdb(path: Path, *, grade_field="TFe", length=2.0):
    from ..headless.mdb_drillhole import audit_mdb as read

    return read(path, grade_field=grade_field, length=length)


def audit_native(path: Path):
    from ..headless.blk_parser import audit_native as read

    return read(path)


def _mdb_blocked(report, checks):
    if not report.get("row_counts", {}).get("定位表"):
        return True
    defects = ("survey_issues", "orphan_surveys", "orphan_intervals", "empty_collars",
               "missing_collar", "invalid_intervals", "out_of_bounds", "missing_grade_field")
    if any(report.get(name) for name in defects):
        return True
    overlap = False
    for holes in (report.get("interval_findings") or {}).values():
        for issues in holes.values():
            if any(value for key, value in issues.items() if key not in {"gaps", "overlaps"}):
                return True
            overlap |= bool(issues.get("overlaps"))
    # An opaque upstream refusal cannot be attributed to an overlap.
    if not overlap:
        return bool(report.get("blocked"))
    return checks.get("forbid_overlap", True)


def _mesh_allowed(report, checks):
    if report["ok"]:
        return True
    manifold = checks.get("require_2_manifold", True)
    forbid = checks.get("forbid_self_intersection", True)
    if manifold and forbid:
        return False
    # A valid open surface need not have a volume. Its triangles still need
    # finite area, even when both topology checks were explicitly disabled.
    area = report["surface_area"]
    if area is None or not isfinite(area) or area <= 0:
        return False
    if report["zero_area_faces"] or (forbid and report["self_intersections"]):
        return False
    if manifold:
        return (bool(report["self_intersections"]) and report["watertight"] and report["orientable"] and
                not report["winding_edges"] and not report["reversed_shells"])
    return True


def _firewall(mesh, checks):
    from ..headless.mesh_firewall import audit_mesh, repair_winding

    report = audit_mesh(mesh["vertices"], mesh["faces"])
    if (not report["ok"] and checks.get("auto_fix_winding", False)
            and report["watertight"] and not report["self_intersections"]):
        mesh = {**mesh, "faces": repair_winding(mesh["vertices"], mesh["faces"]).tolist()}
        report = audit_mesh(mesh["vertices"], mesh["faces"])
    if _mesh_allowed(report, checks):
        return {"audit": report, "clean_solid": mesh}
    return {"audit": report, "blocked": True}


class _HeadlessExecutor:
    route = Route.L0
    read_mdb = staticmethod(audit_mdb)
    read_native = staticmethod(audit_native)

    def execute(self, request: Dispatch):
        args, checks = request.inputs, request.checks
        if request.route != self.route:
            raise PermissionError("headless executor received a non-headless route")
        if request.operation == "drillhole.mdb_audit@1":
            if checks.get("min_curvature", True) is False or checks.get("sentinel", -99) != -99:
                raise ValueError("MDB convention requires minimum curvature and the -99 sentinel")
            result = self.read_mdb(args["mdb_ref"], grade_field=args.get("grade_field", "TFe"),
                                   length=args.get("length", 2.0))
            return {"audit": result, "blocked": _mdb_blocked(result, checks)}
        if request.operation == "native.header@1":
            return {"header": self.read_native(args["file_ref"])}
        if request.operation == "solid.firewall_check@1":
            return _firewall(args["solid_ref"], checks)
        if request.operation == "mesh.volume@1":
            from ..headless.mesh_firewall import audit_mesh

            mesh = args["mesh_ref"]
            report = audit_mesh(mesh["vertices"], mesh["faces"])
            return {"volume_m3": report["signed_volume"]} if report["ok"] else {"audit": report, "blocked": True}
        raise ValueError("unregistered headless operation")

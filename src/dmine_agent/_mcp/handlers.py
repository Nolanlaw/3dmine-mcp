"""Lazily import each tool's backend only when it runs."""

from contextlib import contextmanager


def _status(workspace):
    from ..executors.ports import Route

    operations = workspace.operations
    return {"workspace": workspace.name, "generation": workspace.generation,
            "py27_available": bool(getattr(workspace._executors.get(Route.L2), "available", False)),
            "tier": max(spec.route for spec in operations.values()).value, "operations": list(operations)}


def _workspace_assets(workspace):
    if hasattr(workspace, "refresh"):
        workspace.refresh()
    folder = str(getattr(workspace, "root", ""))
    return {"assets": workspace.assets(), "folder": folder}


def _capability(workspace, scopes=None, ttl=300):
    result = workspace.capability(scopes, ttl=ttl)
    return {"token": result.token, "generation": result.generation, "expires_at": result.expires_at,
            "workspace": result.workspace, "scopes": sorted(result.scopes)}


def _crs(_, reference, coordinate=None, compare=None):
    from ..headless.crs_guard import SpatialReference, assert_same_crs, check_point

    declared = SpatialReference(**reference)
    if compare is not None:
        assert_same_crs(declared, SpatialReference(**compare))
    result = declared.metadata()
    if coordinate is not None:
        result["coordinate"] = check_point(coordinate, declared)
    return result


def _variogram(_, points, grades, bins=12, max_lag=None, model=None):
    from ..headless.geostat_cross import experimental_variogram, fit_variogram

    pairs = experimental_variogram(points, grades, bins=bins, max_lag=max_lag)
    return {"lags": pairs, "fit": fit_variogram(pairs, model) if model else None}


def _kriging(_, points, grades, support, variogram, neighbors=None):
    from ..headless.geostat_cross import Variogram, idw, ordinary_kriging

    return {"ordinary_kriging": ordinary_kriging(points, grades, support, Variogram(**variogram), neighbors=neighbors),
            "pointwise_idw": idw(points, grades, support, neighbors=neighbors)}


def _composite(_, intervals, length):
    from ..headless.mdb_drillhole import Interval, composite, interval_issues

    rows = [Interval(**row) for row in intervals]
    issues = interval_issues(rows)
    return {"status": "blocked" if issues["overlaps"] else "computed", "issues": issues,
            "composites": [] if issues["overlaps"] else composite(rows, length)}


@contextmanager
def _asset_snapshot(workspace, ref, kind):
    import os
    from pathlib import Path
    import shutil
    from tempfile import TemporaryDirectory

    from .._infra.files import is_link, sha256

    source = workspace.path_for(ref, kind)
    with TemporaryDirectory(prefix="dmine-asset-") as directory:
        path = Path(source)
        snapshot = Path(directory) / path.name
        # Legacy virtual readers may supply an opaque label without an asset
        # registry. Never give a disk reader the original path in this case.
        if isinstance(source, str) and not hasattr(workspace, "assets") and not path.exists():
            yield snapshot
            return
        def registered_digest():
            return next((a["sha256"] for a in workspace.assets()
                         if a["ref"] == ref and a["kind"] == kind), None)

        if not hasattr(workspace, "assets") or is_link(path) or not path.is_file():
            raise PermissionError("unregistered or changed workspace asset")
        expected = registered_digest()
        if not expected:
            raise PermissionError("missing workspace asset registration")
        try:
            before = path.lstat()
            shutil.copyfile(path, snapshot)
            actual = sha256(snapshot)
            after = path.lstat()
        except FileNotFoundError as exc:
            raise PermissionError("workspace asset changed during snapshot") from exc
        if (actual != expected or registered_digest() != expected or is_link(path) or is_link(snapshot)
                or not os.path.samestat(before, after)
                or (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size)):
            raise PermissionError("workspace asset changed during snapshot (SHA-256)")
        yield snapshot


def _mdb_audit(workspace, ref, **kw):
    from ..headless.mdb_drillhole import audit_mdb

    with _asset_snapshot(workspace, ref, "mdb") as snapshot:
        return audit_mdb(snapshot, **kw)


def _native_header(workspace, ref):
    from ..headless.blk_parser import audit_native

    with _asset_snapshot(workspace, ref, "native") as snapshot:
        return audit_native(snapshot)


def _mesh_audit(_, **kw):
    from ..headless.mesh_firewall import audit_mesh

    return audit_mesh(**kw)


def _mesh_repair(_, **kw):
    from ..headless.mesh_firewall import repair_winding

    return {"faces": repair_winding(**kw).tolist()}


def _resource_audit(_, **kw):
    from ..headless.geostat_cross import resource_audit

    return resource_audit(**kw)


def _block_text_stats(workspace, ref, **kw):
    from ..headless.blk_parser import block_text_stats

    with _asset_snapshot(workspace, ref, "block_text") as snapshot:
        return block_text_stats(snapshot, **kw)


def _contour_normalize(_, **kw):
    from ..headless.mesh_firewall import normalize_contour

    return {"vertices": normalize_contour(**kw).tolist()}


def _swath_compare(_, **kw):
    from ..headless.geostat_cross import swath_compare

    return swath_compare(**kw)


def _dxf_audit(workspace, ref, reference):
    from ..headless.crs_guard import SpatialReference, audit_dxf

    with _asset_snapshot(workspace, ref, "dxf") as snapshot:
        return audit_dxf(snapshot, SpatialReference(**reference))


def _protocol_verify(_):
    from ..protocol_fsm import verify

    return verify()

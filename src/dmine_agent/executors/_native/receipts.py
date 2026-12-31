"""Validate artifacts against dispatch reservations and publish durable receipts."""

import hashlib
import json
from math import isfinite
from pathlib import Path
from struct import unpack_from

from ...baseline import sha256
from ...cas import bind_file, verify_artifact
from ...ledger import WriteConflict
from .. import _native
from ..native_pipe_client import Action

_ARTIFACT_SUFFIX = {Action.CAPTURE: ".bmp", Action.SOLID_GEOMETRY: ".json", Action.INVENTORY: ".json",
                    Action.DIRECT_RESERVES: ".json"}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def encode(value):
    return _json(value)


def _capture_receipt(path):
    if not path.is_file() or _native.is_link(path):
        return None
    content = path.read_bytes()
    if len(content) < 54 or content[:2] != b"BM":
        raise ValueError("native viewport output is not a BMP")
    length, offset, width, height = unpack_from("<I4xI4xii", content, 2)
    planes, depth, compression = unpack_from("<HHI", content, 26)
    if (length != len(content) or offset != 54 or not 16 <= width <= 4096 or not 16 <= -height <= 4096 or
            (planes, depth, compression) != (1, 32, 0) or offset + width * -height * 4 != length):
        raise ValueError("native viewport BMP has inconsistent dimensions or pixel storage")
    return {"path": str(path), "format": "bmp", "width": width, "height": -height,
            "sha256": hashlib.sha256(content).hexdigest()}


def _geometry_receipt(path):
    if not path.is_file() or _native.is_link(path):
        return None
    content = path.read_bytes()
    report = json.loads(content)
    solids = report.get("solids")
    if report.get("schema") != "dmine-solid-geometry/v1" or not isinstance(solids, list) or not solids:
        raise ValueError("invalid native solid geometry report")
    volumes = [solid["native_volume_m3"] for solid in solids]
    if any(not isfinite(volume) or volume <= 0 for volume in volumes):
        raise ValueError("native geometry report has invalid volumes")
    return {"path": str(path), "format": "dmine-solid-geometry/v1", "volumes_m3": volumes,
            "sha256": hashlib.sha256(content).hexdigest()}


def _inventory_receipt(path):
    if not path.is_file() or _native.is_link(path):
        return None
    content = path.read_bytes()
    report = json.loads(content)
    if report["schema"] != "dmine-active-entities/v1" or not isinstance(report["entities"], list):
        raise ValueError("invalid active entity inventory")
    return {**report, "path": str(path), "sha256": hashlib.sha256(content).hexdigest()}


def _export_receipt(path):
    metadata = path.with_name(path.name + ".json")
    if not path.is_file() or _native.is_link(path) or not metadata.is_file() or _native.is_link(metadata):
        return None
    report = json.loads(metadata.read_bytes())
    if (report["schema"] != "dmine-active-export/v1" or type(report["bytes"]) is not int
            or report["bytes"] != path.stat().st_size or not report["bytes"]):
        raise ValueError("native export readback differs from its receipt")
    return {**report, "path": str(path), "filename": path.name, "format": path.suffix[1:], "sha256": sha256(path)}


def _reserve_receipt(path):
    if not path.is_file() or _native.is_link(path):
        return None
    content = path.read_bytes()
    report = json.loads(content)
    if report.get("schema") != "dmine-reserves/v1" or not all(
            type(report.get(key)) in (int, float) and isfinite(report[key]) and report[key] >= 0
            for key in ("volume_m3", "ore_tonnes", "other_tonnes", "grade_percent", "metal_tonnes")):
        raise ValueError("invalid native reserves report")
    ore, grade, metal = report["ore_tonnes"], report["grade_percent"], report["metal_tonnes"]
    expected = ore * grade * .01
    if (grade > 100 or metal > ore + 1e-9 or not isfinite(expected)
            or abs(metal - expected) > max(1e-6, 1e-4 * abs(expected))):
        raise ValueError("invalid grade or metal mass balance in native reserves report")
    return {**report, "path": str(path), "sha256": hashlib.sha256(content).hexdigest()}


_READ_ARTIFACT = {Action.CAPTURE: _capture_receipt, Action.SOLID_GEOMETRY: _geometry_receipt,
                  Action.SAVE_ACTIVE: _export_receipt, Action.INVENTORY: _inventory_receipt,
                  Action.DIRECT_RESERVES: _reserve_receipt}


def _export_pair(path):
    return path, path.with_name(path.name + ".json")


def _artifact_paths(work, payload, token):
    action = payload["action"]
    if action not in _READ_ARTIFACT:
        return None, None
    suffix = _ARTIFACT_SUFFIX.get(action, Path(payload["file"]).suffix)
    staged = work / (("bound-" if payload.get("block_model_sha256") else "") + token + suffix)
    target = work / payload["file"] if action == Action.SAVE_ACTIVE else staged
    if target.parent != work or staged.parent != work or _native.is_link(work):
        raise ValueError("native output escapes the workspace")
    return staged, target


def _dispatch_artifact(slot, row, payload):
    """Read only a fresh, reserved token path, even after a lost reply."""
    dispatch = slot.ledger.native_dispatch(row)
    if not dispatch or not row["effect_uncertain"]:
        raise WriteConflict("no evidence of an owned native dispatch")
    staged, target = _artifact_paths(slot.work, payload, dispatch["token"])
    if (not staged or (str(staged), str(target)) != (dispatch["staged_path"], dispatch["expected_path"])):
        raise WriteConflict("native artifact differs from dispatch reservation")
    action = payload["action"]
    artifact = _READ_ARTIFACT[action](staged)
    if artifact is None:
        raise ValueError("missing native dispatch artifact")
    if action == Action.SAVE_ACTIVE:
        for source, destination in zip(_export_pair(staged), _export_pair(target)):
            bind_file(source, destination)
        artifact.update(path=str(target), filename=target.name)
    elif action == Action.DIRECT_RESERVES:
        verify_artifact(staged.with_suffix(".res"), payload["input_sha256"])
        if model := payload.get("block_model_sha256"):
            proof = staged.with_name(staged.name + ".verified")
            if _native.is_link(proof) or json.loads(proof.read_bytes()) != {"block_model_sha256": model}:
                raise ValueError("active block model differs from registered block_model_ref")
            artifact["block_model_sha256"] = model
    return artifact


def _commit(slot, row, result):
    dispatch = slot.ledger.native_dispatch(row)
    result["provenance"] = dispatch | {"output_sha256": result.get("artifact", {}).get("sha256")}
    slot.ledger.record_native_receipt(row["operation_id"], encode(result))
    # Until this point both names must survive a crash. The durable receipt
    # now authenticates the final names without consulting the staging files.
    if dispatch["staged_path"] != dispatch["expected_path"]:
        staged, target = Path(dispatch["staged_path"]), Path(dispatch["expected_path"])
        for source, final in zip(_export_pair(staged), _export_pair(target)):
            if not _native.is_link(source) and not _native.is_link(final) and source.samefile(final):
                source.unlink()
    slot.ledger.publish_native(row["operation_id"])


def _failed_dispatch(slot, operation_id, state):
    row = slot.ledger.status(operation_id)
    if not row["effect_uncertain"]:
        row = slot.ledger.reconcile(operation_id)
        return {"blocked": True, "code": row["state"], "operation_id": operation_id, "state": row["state"]}
    slot.ledger.mark_unknown(operation_id)
    slot.stop()
    return {"blocked": True, "code": "OUTCOME_UNKNOWN", "operation_id": operation_id,
            "state": "OUTCOME_UNKNOWN", "ui_state": state, "live_ui_state": False}


def replay_or_pending(slot, operation_id, payload):
    """A retry must prove identical inputs before observing the original outcome."""
    try:
        old = slot.ledger.status(operation_id)
    except KeyError:
        return slot.ledger.pending()
    row, _ = slot.ledger.reserve(operation_id, old["expected"], payload)
    return row

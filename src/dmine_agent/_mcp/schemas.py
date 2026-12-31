"""JSON Schema declarations shared by discovery and runtime validation."""

# Capability discovery is independent of the workspace and its executors.
# The registry test checks names and order against sdk.OPERATIONS.
_OPERATION_NAMES = (
    "workflow.dtm_contour@1", "workflow.section_plot@1", "workflow.tunnel_solid@1",
    "workflow.pit_bench_road@1", "drillhole.mdb_audit@1", "solid.firewall_check@1",
    "native.header@1", "mesh.volume@1", "bridge.inspect@1", "bridge.open@1",
    "bridge.zoom_back@1", "bridge.fit_world@1", "bridge.command@1", "native.blasting_cad@1",
    "workflow.blasting_cad@1", "bridge.export@1", "bridge.inventory@1", "bridge.block_reserves@1",
    "bridge.capture@1", "bridge.solid_geometry@1", "bridge.observe_outcome@1", "py27.probe@1",
    "py27.point3d@1", "py27.exec@1", "uia.snapshot@1", "ui.observe@1", "ui.act@1",
)
_PROJECTABLE = frozenset({"mesh_audit", "mesh_repair", "mdb_audit", "drillhole_composite",
                          "discover", "geostat_kriging", "swath_compare", "contour_normalize"})
_OUTPUT_MODES = ("full", "summary", "diagnostic", "artifact_ref")

STR, INT, NUM, OBJ = ({"type": name} for name in ("string", "integer", "number", "object"))
BOOL = {"type": "boolean"}


def array(items, *, exact=None, minimum=None, maximum=None):
    schema = {"type": "array", "items": items}
    if exact is not None:
        return schema | {"minItems": exact, "maxItems": exact}
    if minimum is not None:
        schema["minItems"] = minimum
    if maximum is not None:
        schema["maxItems"] = maximum
    return schema


def bounded(lower, upper):
    return INT | {"minimum": lower, "maximum": upper}


def object_schema(properties, required):
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


SPATIAL_KEYS = {"horizontal_crs_epsg": INT, "axis_order": STR, "xy_unit": STR, "z_unit": STR}
SPATIAL = object_schema(SPATIAL_KEYS, ["horizontal_crs_epsg"])
NODE = object_schema({"id": STR, "op": STR, "route": STR, "inputs": OBJ, "checks": OBJ,
                      "depends_on": array(STR)}, ["id", "op"])
PLAN = object_schema({"schema": {"const": "3dmine-plan/v2"}, "operation_id": STR,
                      "expected_generation": INT, "capability_token": STR,
                      "spatial_reference": object_schema(SPATIAL_KEYS, list(SPATIAL_KEYS)),
                      "nodes": array(NODE, minimum=1, maximum=256)},
                     ["schema", "operation_id", "expected_generation", "capability_token", "nodes"])
MODEL = object_schema({"model": {"enum": ["spherical", "exponential"]}, "nugget": NUM,
                       "partial_sill": NUM, "range": NUM}, ["model", "nugget", "partial_sill", "range"])
INTERVAL = object_schema({"start": NUM, "end": NUM, "grade": {"type": ["number", "null"]}}, ["start", "end"])
XYZ = array(NUM, exact=3)
POINTS = array(XYZ, minimum=1, maximum=2500)
GRADES = array(NUM, minimum=1, maximum=2500)
VERTICES = array(XYZ, minimum=3, maximum=20000)
FACES = array(array(INT | {"minimum": 0}, exact=3), minimum=1, maximum=12000)
OUTPUT = {"type": "object", "properties": {"status": {"enum": ["ok", "blocked", "error"]}, "data": OBJ},
          "required": ["status", "data"], "additionalProperties": False}
PLAN_RESULT = {"status": STR, "operation_id": STR, "order": array(STR), "cache_keys": OBJ}
RESULTS = {
    "status": {"workspace": STR, "generation": INT, "tier": STR, "py27_available": BOOL},
    "discover": {"hits": array(OBJ)},
    "catalog_info": {"journal_mode": STR, "command": INT, "alias": INT, "xml_comment": INT},
    "catalog_document": {"key": STR, "title": STR, "body": STR, "source_kind": STR},
    "workspace_assets": {"assets": array(OBJ), "folder": STR},
    "capability": {"token": STR, "generation": INT, "scopes": array(STR)},
    "plan_compile": PLAN_RESULT,
    "plan_run": PLAN_RESULT,
    "code_mode": PLAN_RESULT,
    "mdb_audit": {"row_counts": OBJ, "traces": OBJ, "composites": OBJ},
    "native_header": {"format": STR, "file_bytes": INT, "decode_scope": STR},
    "mesh_audit": {"ok": BOOL, "watertight": BOOL, "self_intersections": array(array(INT, exact=2))},
    "crs_check": {"horizontal_crs_epsg": INT},
    "geostat_variogram": {"lags": array(OBJ)},
    "geostat_kriging": {"ordinary_kriging": OBJ, "pointwise_idw": array(NUM)},
    "resource_audit": {"status": STR, "sg_volume_coverage": NUM, "missing_evidence": array(STR)},
    "block_text_stats": {"rows": INT, "statistics": OBJ},
    "contour_normalize": {"vertices": array(array(NUM, exact=2))},
    "drillhole_composite": {"issues": OBJ, "composites": array(OBJ)},
    "swath_compare": {axis: array(OBJ) for axis in "XYZ"},
    "dxf_audit": {"encoding": STR, "insunits": INT, "crs": OBJ},
    "mesh_repair": {"faces": FACES},
    "protocol_verify": {"states": INT, "transitions": INT, "invariant_violations": INT},
}


_ERROR_FIELDS = {"message": STR, "code": STR, "retryable": BOOL}
_DIGEST = STR | {"pattern": "^[a-f0-9]{64}$", "maxLength": 64}
_SIZE = INT | {"minimum": 0}
# Stay below even the minimum configurable decimal digit limit. Larger
# integers still get the original JSON conversion and Draft checks.
_FAST_INT_BITS = 1024


def _projection_schema(mode):
    fields = {"projection": {"const": mode}, "summary": OBJ}
    if mode == "artifact_ref":
        ref = {"sha256": _DIGEST, "bytes": _SIZE, "path": STR | {"minLength": 1}}
        fields["artifact_ref"] = object_schema(ref, list(ref))
    else:
        fields.update(full_bytes=_SIZE, full_sha256=_DIGEST)
        if mode == "diagnostic":
            fields.update(previews=OBJ | {"additionalProperties": array({}, maximum=5)}, bounds=OBJ)
    return object_schema(fields, list(fields))


def tool_output(name, *, descriptor=False):
    key = name.removeprefix("dmine_")
    expected = RESULTS[key]
    fields = expected | _ERROR_FIELDS
    schema = OUTPUT | {"properties": OUTPUT["properties"] | {"data": OBJ | {"properties": fields}}}
    # Keep conditional required fields on the server instead of repeating
    # the same branch tree in every tools/list entry.
    if descriptor:
        return schema
    success = {"required": list(expected)}
    if key in _PROJECTABLE:
        success = {"if": {"required": ["projection"]},
                   "then": {"oneOf": [_projection_schema(mode) for mode in _OUTPUT_MODES[1:]]},
                   "else": success}
    return schema | {
        "if": {"properties": {"status": {"const": "error"}}},
        "then": {"properties": {"data": {"required": ["code", "message", "retryable"]}}},
        "else": {"properties": {"data": success}},
    }




REF = STR | {"minLength": 1, "maxLength": 240}
STANDARD = {"enum": ["GB/T 17766-2020", "JORC 2012"]}

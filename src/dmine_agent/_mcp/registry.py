"""Static discovery records. No runtime validators or executors are loaded here."""

from collections import namedtuple

from .handlers import (
    _block_text_stats, _capability, _composite, _contour_normalize, _crs, _dxf_audit,
    _kriging, _mdb_audit, _mesh_audit, _mesh_repair, _native_header, _protocol_verify,
    _resource_audit, _status, _swath_compare, _variogram, _workspace_assets,
)
from .schemas import (
    FACES, GRADES, INTERVAL, MODEL, NUM, OBJ, PLAN, POINTS, REF, SPATIAL, STANDARD, STR,
    VERTICES, XYZ, _OPERATION_NAMES, _OUTPUT_MODES, _PROJECTABLE, array, bounded,
    object_schema, tool_output,
)


def descriptor(entry):
    from copy import deepcopy

    return {"name": entry.name, "description": entry.description,
            "inputSchema": deepcopy(entry.input_schema),
            "outputSchema": deepcopy(tool_output(entry.name, descriptor=True))}


Spec = namedtuple("Spec", "name description input_schema run")


def tool(name, description, properties, required, handler):
    if name in _PROJECTABLE:
        properties = properties | {"output_mode": {"enum": list(_OUTPUT_MODES)}}
    return Spec("dmine_" + name, description, object_schema(properties, required), handler)


COMPACT = (
    tool("status", "Workspace and routes.", {}, [], _status),
    tool("discover", "Search the local catalog.", {
        "query": STR | {"minLength": 1, "maxLength": 250}, "limit": bounded(1, 50),
        "kind": {"enum": ["command", "xml_comment", "alias", "pyd_class", "python_enum", "help"]},
    }, ["query"], lambda w, **kw: {"hits": w.catalog.search(**kw)}),
    tool("catalog_info", "Catalog counts and mode.", {}, [],
         lambda w: w.catalog.metadata()),
    tool("catalog_document", "Read a catalog entry.", {"kind": STR, "key": STR},
         ["kind", "key"], lambda w, **kw: w.catalog.document(**kw)),
    tool("workspace_assets", "Asset refs and hashes.", {}, [], _workspace_assets),
    tool("capability", "Issue a scoped token.", {
        "scopes": array({"enum": list(_OPERATION_NAMES)}, minimum=1, maximum=len(_OPERATION_NAMES)),
        "ttl": bounded(1, 3600),
    }, [], _capability),
    tool("plan_compile", "Check plan and inputs.", {"plan": PLAN}, ["plan"],
         lambda w, plan: w.compile(plan).receipt()),
    tool("plan_run", "Run a scoped plan.", {"plan": PLAN}, ["plan"],
         lambda w, plan: w.run(plan)),
    tool("mdb_audit", "Audit MDB drillholes.", {
        "ref": REF, "grade_field": STR, "length": NUM | {"exclusiveMinimum": 0},
    }, ["ref"], _mdb_audit),
    tool("native_header", "Read BLK/3DM/3DS header.", {"ref": REF}, ["ref"],
         _native_header),
    tool("mesh_audit", "Check mesh and volume.", {
        "vertices": VERTICES, "faces": FACES}, ["vertices", "faces"], _mesh_audit),
    tool("crs_check", "Validate CGCS2000 CRS.", {
        "reference": SPATIAL, "coordinate": XYZ, "compare": SPATIAL}, ["reference"], _crs),
    tool("geostat_variogram", "Compute or fit variogram.", {
        "points": POINTS, "grades": GRADES, "bins": bounded(1, 1000), "max_lag": NUM,
        "model": {"enum": ["spherical", "exponential"]},
    }, ["points", "grades"], _variogram),
    tool("geostat_kriging", "Ordinary kriging, QKNA, IDW.", {
        "points": POINTS, "grades": GRADES, "support": array(XYZ, minimum=1, maximum=1000),
        "variogram": MODEL, "neighbors": bounded(1, 2500),
    }, ["points", "grades", "support", "variogram"], _kriging),
    tool("resource_audit", "Check SG and resource evidence.", {
        "blocks": array(OBJ, minimum=1, maximum=20000), "standard": STANDARD, "category": STR,
        "evidence": OBJ, "grade_unit": {"enum": ["percent", "fraction", "g/t"]}, "cutoff": NUM,
    }, ["blocks", "standard", "category", "evidence"], _resource_audit),
)
HYBRID = COMPACT + (
    tool("block_text_stats", "Summarize XYZ block text.", {
        "ref": REF, "encoding": {"enum": ["utf-8", "utf-8-sig", "gb18030", "cp936"]}},
         ["ref"], _block_text_stats),
    tool("contour_normalize", "Orient a closed contour.", {
        "vertices": array(array(NUM, exact=2), minimum=3, maximum=12000), "clockwise": {"type": "boolean"},
    }, ["vertices"], _contour_normalize),
    tool("drillhole_composite", "Composite by recovered length.", {
        "intervals": array(INTERVAL, minimum=1, maximum=20000), "length": NUM,
    }, ["intervals", "length"], _composite),
    tool("swath_compare", "Compare XYZ swaths.", {
        "observed_xyz": POINTS, "observed": GRADES, "estimated_xyz": POINTS, "estimated": GRADES,
        "bins": bounded(1, 1000),
    }, ["observed_xyz", "observed", "estimated_xyz", "estimated"], _swath_compare),
    tool("dxf_audit", "Check DXF encoding and units.", {
        "ref": REF, "reference": SPATIAL,
    }, ["ref", "reference"], _dxf_audit),
    tool("mesh_repair", "Repair closed mesh winding.", {
        "vertices": VERTICES, "faces": FACES,
    }, ["vertices", "faces"], _mesh_repair),
    tool("protocol_verify", "Verify protocol invariants.", {}, [], _protocol_verify),
)
CODE_MODE = (COMPACT[0], COMPACT[1], COMPACT[5], tool(
    "code_mode", "Run a scoped 3dmine-plan/v2.",
    {"program": PLAN}, ["program"], lambda w, program: w.run(program),
))
PROFILES = {"compact": COMPACT, "hybrid": HYBRID, "code_mode": CODE_MODE}

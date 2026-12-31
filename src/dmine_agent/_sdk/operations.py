"""Closed operation registry and static workspace conventions."""

import re

from ..baseline import PROJECT
from ..camel_ir import BLASTING_CAD, MODELING_INPUTS, InputPort, Operation
from ..executors.ports import Route

_UI_REVISION = InputPort("revision", output_kind="ui_state")

OPERATIONS = {
    **{operation: Operation(Route.L1, {"file_ref": InputPort("drawing", data=True)},
                            {"receipt": "native_modeling_receipt"}) for operation in MODELING_INPUTS},
    "drillhole.mdb_audit@1": Operation(Route.L0, {
        "mdb_ref": InputPort("mdb", data=True), "grade_field": InputPort("field", required=False),
        "length": InputPort("positive", required=False),
    }, {"audit": "drillhole_audit"}, {"min_curvature": "boolean", "forbid_overlap": "boolean", "sentinel": "number"},
                                     cacheable=True),
    "solid.firewall_check@1": Operation(Route.L0, {"solid_ref": InputPort("mesh", data=True)},
                                       {"audit": "mesh_audit", "clean_solid": "mesh"},
                                       {"require_2_manifold": "boolean", "forbid_self_intersection": "boolean",
                                        "auto_fix_winding": "boolean"}, cacheable=True),
    "native.header@1": Operation(Route.L0, {"file_ref": InputPort("native", data=True)}, {"header": "native_header"},
                                 cacheable=True),
    "mesh.volume@1": Operation(Route.L0, {"mesh_ref": InputPort("mesh", data=True)}, {"volume_m3": "number"},
                              requires_crs=True, cacheable=True),
    "bridge.inspect@1": Operation(Route.L1, {}, {"ui_state": "ui_state"}),
    "bridge.open@1": Operation(Route.L1, {"file_ref": InputPort("drawing", data=True),
                                         "ui_tree_revision": _UI_REVISION}, {"ui_state": "ui_state"},
                                changes_session=True),
    "bridge.zoom_back@1": Operation(Route.L1, {"ui_tree_revision": _UI_REVISION}, {"ui_state": "ui_state"},
                                     changes_session=True),
    "bridge.fit_world@1": Operation(Route.L1, {"ui_tree_revision": _UI_REVISION}, {"ui_state": "ui_state"},
                                     changes_session=True),
    "bridge.command@1": Operation(Route.L1, {"ui_tree_revision": _UI_REVISION, "command": InputPort("command_name"),
                                             "profile": InputPort("control_text", required=False),
                                             "modal": InputPort("control_text", required=False)},
                                   {"ui_state": "ui_state", "command": "native_command_receipt"}, changes_session=True),
    "native.blasting_cad@1": Operation(Route.L1, {"ui_tree_revision": _UI_REVISION,
                                                  "command": InputPort("command_name"),
                                                  "draft_for_human_signoff": InputPort("boolean"),
                                                  "profile": InputPort("control_text", required=False),
                                                  "modal": InputPort("control_text", required=False)},
                                       {"ui_state": "ui_state", "command": "native_command_receipt",
                                        "engineering_signoff": "engineering_signoff"}, changes_session=True),
    **{operation: Operation(Route.L1, dict(ports), {"receipt": "native_blasting_receipt"})
       for operation, ports in BLASTING_CAD.items()},
    "bridge.export@1": Operation(Route.L1, {"ui_tree_revision": _UI_REVISION, "filename": InputPort("export_name")},
                                  {"ui_state": "ui_state", "artifact": "native_export"},
                                  optional_outputs=frozenset({"ui_state"})),
    "bridge.inventory@1": Operation(Route.L1, {"ui_tree_revision": _UI_REVISION},
                                     {"ui_state": "ui_state", "artifact": "native_entity_inventory"},
                                     optional_outputs=frozenset({"ui_state"})),
    "bridge.block_reserves@1": Operation(Route.L1, {"ui_tree_revision": _UI_REVISION,
                                        "solid_ref": InputPort("mesh", data=True),
                                        "grade_unit": InputPort("grade_unit", required=False),
                                        "block_model_ref": InputPort("drawing", data=True, required=False),
                                        **{name: InputPort("control_text") for name in
                                           ("density_field", "category_field", "ore_label", "grade_field")}},
                                       {"ui_state": "ui_state", "artifact": "native_block_reserves"},
                                       requires_crs=True, optional_outputs=frozenset({"ui_state"})),
    "bridge.capture@1": Operation(Route.L1, {"ui_tree_revision": _UI_REVISION},
                                {"ui_state": "ui_state", "artifact": "viewport_artifact"},
                                optional_outputs=frozenset({"ui_state"})),
    "bridge.solid_geometry@1": Operation(Route.L1, {"ui_tree_revision": _UI_REVISION},
                                        {"ui_state": "ui_state", "artifact": "native_solid_report"},
                                        optional_outputs=frozenset({"ui_state"})),
    "bridge.observe_outcome@1": Operation(Route.L1, {"dispatch_id": InputPort("dispatch_id")}, {}),
    "py27.probe@1": Operation(Route.L2, {}, {"runtime": "py27_runtime"}),
    "py27.point3d@1": Operation(Route.L2, {axis: InputPort("number") for axis in "xyz"}, {"point": "point3d"}),
    "py27.exec@1": Operation(Route.L2, {"procedure": InputPort("py27_procedure"),
                                       "ui_tree_revision": InputPort("revision", output_kind="ui_state", required=False)},
                             {"result": "py27_result", "ui_state": "ui_state"}, optional_outputs=frozenset({"ui_state"})),
    "uia.snapshot@1": Operation(Route.L3, {}, {"ui_state": "ui_state", "tree": "ui_tree"}),
    "ui.observe@1": Operation(Route.L3, {}, {"ui_state": "ui_state", "tree": "ui_tree"}),
    "ui.act@1": Operation(Route.L3, {"ui_tree_revision": _UI_REVISION, "action": InputPort("ui_action"),
                                    "parameter_ref": InputPort("parameters", data=True, required=False)},
                          {"ui_state": "ui_state", "action": "ui_action_receipt"}, changes_session=True),
}

DEFAULT_DIRECTORY = PROJECT / ".wave1/demo"
DEFAULT_CATALOG = PROJECT / ".wave1/catalog.sqlite"
NATIVE_BRIDGE = PROJECT / "native/Module_99_AgentBridge/build/Module_99_AgentBridge.dll"
NATIVE_PROBE = PROJECT / "native/DmineUiaProbe/build/DmineUiaProbe.exe"
# Any name Windows allows. 3DMine itself reads "drawing" files, and its commands take plain names only.
ASSET_NAME = re.compile(r'[^<>:"/\\|?*\x00-\x1f]{0,149}[^<>:"/\\|?*\x00-\x1f. ]')
DRAWING_NAME = re.compile(r"[\w.-]{1,150}")
SUFFIXES = {"mdb": {".mdb"}, "native": {".blk", ".3dm", ".3ds"},
            "mesh": {".json"}, "block_text": {".txt", ".csv", ".tsv"}, "dxf": {".dxf"},
            "parameters": {".opt"},
            "drawing": {".3dm", ".3ds", ".dxf", ".blk"}}

"""Validate capability scope, bind ports, and compile the DAG in dependency order."""

from copy import deepcopy
import hashlib
import math
import re
from types import MappingProxyType

from .contracts import (IDENTIFIER, OUTPUT, CompiledNode, CompiledPlan, SpatialReference,
                        _freeze_value, _json, require_percent_grade)
from .ui import valid_ui_action


_TEXT_PATTERNS = {
    "command_name": re.compile(r"[A-Za-z0-9_:]{1,63}"),
    "export_name": re.compile(r"[A-Za-z0-9_-]{1,48}\.(?:3dm|3ds|blk|dxf)"),
    "field": re.compile(r"\w{1,64}"),
}


def _object(value, allowed, label):
    if type(value) is not dict or not value.keys() <= set(allowed):
        raise ValueError(f"unexpected fields or type in {label}")
    return value


def _identifier(value):
    return type(value) is str and bool(IDENTIFIER.fullmatch(value))


def _scalar(kind, value):
    if kind == "number":
        return (type(value) is int and value.bit_length() <= 1024 or
                type(value) is float and math.isfinite(value))
    if kind == "positive":
        return _scalar("number", value) and value > 0
    if kind == "boolean":
        return type(value) is bool
    if kind == "revision":
        return type(value) is int and 0 < value <= 2**53 - 1
    if kind == "ui_action":
        return valid_ui_action(value)
    if kind == "py27_procedure":
        from ..executors.py27_sandbox import validate_procedure

        return validate_procedure(value)
    if kind in _TEXT_PATTERNS:
        return type(value) is str and bool(_TEXT_PATTERNS[kind].fullmatch(value))
    if kind == "control_text":
        return type(value) is str and 0 < len(value) <= 256 and "\0" not in value
    if kind == "grade_unit":
        return type(value) is str and value in {"percent", "fraction", "g/t"}
    if kind == "dispatch_id":
        return isinstance(value, str) and len(value) <= 193 and "/" in value and all(
            _identifier(part) for part in value.split("/", 1))
    raise ValueError(f"unknown control port type {kind}")


def _definitions(provided, operations, handle):
    if type(provided) is not list or not 1 <= len(provided) <= 256:
        raise ValueError("a nonempty DAG of at most 256 nodes is required")
    definitions = {}
    for node in provided:
        _object(node, ("id", "op", "route", "inputs", "checks", "depends_on"), "node")
        name, op = node.get("id"), node.get("op")
        if not _identifier(name) or name in definitions:
            raise ValueError("invalid or duplicate node identifier")
        if not isinstance(op, str) or op not in operations or op not in handle.scopes:
            raise PermissionError("operation absent from capability or closed registry")
        spec = operations[op]
        if "route" in node and node["route"] != spec.route.value:
            raise PermissionError("operation route disagrees with closed registry")
        definitions[name] = (node, spec)
    return definitions


def _check_operation(name, node, inputs, checks, spec, elicitation):
    if node["op"] == "py27.exec@1" and "procedure" in inputs:
        if inputs["procedure"]["operation"] == "document":
            if "ui_tree_revision" not in inputs:
                elicitation.append({"node": name, "field": "ui_tree_revision", "expected": "revision"})
        elif "ui_tree_revision" in inputs:
            raise ValueError("standalone Py2.7 procedures do not accept a UI revision")
    if node["op"] == "bridge.block_reserves@1" and "grade_field" in inputs:
        require_percent_grade(inputs)
    for key, value in checks.items():
        if not _scalar(spec.checks[key], value):
            raise ValueError(f"wrong check type for {name}.{key}")


def _evidence(name, field_name, port, value, deps, definitions, compiled, assets, bindings):
    ref = OUTPUT.fullmatch(value) if type(value) is str and (port.data or port.output_kind) else None
    if ref is not None:
        upstream, output = ref.groups()
        if upstream not in deps or definitions[upstream][1].outputs.get(output) != (port.output_kind or port.kind):
            raise ValueError(f"incompatible or undeclared output reference in {name}.{field_name}")
        producer = compiled[upstream]
        if (producer.op == "py27.exec@1" and output == "ui_state" and "procedure" in producer.inputs
                and producer.inputs["procedure"]["operation"] != "document"):
            raise ValueError("standalone Py2.7 procedures do not produce UI state")
        evidence = ["output", upstream, output, producer.cache_key]
    elif port.data:
        if type(value) is not str:
            raise ValueError(f"{name}.{field_name} requires a data reference")
        binding = assets.get(value)
        if binding is None or binding.kind != port.kind:
            raise PermissionError(f"unregistered or incompatible data binding in {name}.{field_name}")
        bindings[value] = binding
        evidence = ["asset", value, binding.digest]
    else:
        if not _scalar(port.kind, value):
            raise ValueError(f"wrong control type for {name}.{field_name}")
        evidence = ["literal", value]
    return evidence


def _bind_inputs(name, spec, inputs, deps, definitions, compiled, assets, bindings, elicitation):
    ordered_inputs = []
    for field_name, port in spec.inputs.items():
        if field_name not in inputs:
            if port.required:
                elicitation.append({"node": name, "field": field_name, "expected": port.kind})
            continue
        value = inputs[field_name]
        evidence = _evidence(name, field_name, port, value, deps, definitions, compiled, assets, bindings)
        ordered_inputs.append((field_name, evidence))
    return ordered_inputs


def compile_plan(plan, *, workspace, generation, authority, operations, assets) -> CompiledPlan:
    plan = deepcopy(plan)
    _object(plan, ("schema", "operation_id", "expected_generation", "capability_token",
                   "nodes", "spatial_reference"), "plan")
    if plan.get("schema") != "3dmine-plan/v2" or not _identifier(plan.get("operation_id")):
        raise ValueError("3dmine-plan/v2 and a valid operation_id are required")
    if type(plan.get("expected_generation")) is not int or plan["expected_generation"] != generation:
        raise PermissionError("stale workspace generation")
    handle = authority.verify(plan.get("capability_token"), workspace, generation)
    spatial = plan.get("spatial_reference")
    reference = None
    if spatial is not None:
        # Reject metadata fields which are not part of the typed sidecar.
        signature = {"horizontal_crs_epsg", "axis_order", "xy_unit", "z_unit"}
        _object(spatial, signature, "spatial_reference")
        if spatial.keys() != signature:
            raise ValueError("partial spatial reference")
        reference = SpatialReference(**spatial)
    definitions = _definitions(plan.get("nodes"), operations, handle)
    compiled = {}
    bindings = {}
    elicitation = []
    stack = set()

    def visit(name):
        if name in stack:
            raise ValueError("cycle in plan DAG")
        if name in compiled:
            return compiled[name]
        if name not in definitions:
            raise ValueError(f"unknown dependency {name}")
        stack.add(name)
        node, spec = definitions[name]
        deps = node.get("depends_on", [])
        if type(deps) is not list or not all(map(_identifier, deps)) or len(set(deps)) != len(deps):
            raise ValueError("dependencies must be a unique ordered identifier list")
        dependency_hashes = [(dep, visit(dep).cache_key) for dep in deps]
        inputs = _object(node.get("inputs", {}), spec.inputs, f"inputs of {name}")
        checks = _object(node.get("checks", {}), spec.checks, f"checks of {name}")
        if spec.requires_crs:
            if reference is None:
                elicitation.append({"node": name, "field": "spatial_reference", "expected": "projected CGCS2000"})
            elif reference.xy_unit != "metre":
                raise ValueError(f"{name} requires projected CGCS2000 coordinates in metres")
        ordered_inputs = _bind_inputs(name, spec, inputs, deps, definitions, compiled, assets, bindings, elicitation)
        _check_operation(name, node, inputs, checks, spec, elicitation)
        cacheable = spec.cacheable and all(compiled[dep].cacheable for dep in deps)
        key = hashlib.sha256(_json(["dmine-cache/v1", workspace, node["op"], spec.route,
                                    spatial if spec.requires_crs else None,
                                    dependency_hashes, ordered_inputs, checks])).hexdigest()
        compiled[name] = CompiledNode(name, node["op"], spec.route, _freeze_value(inputs),
                                      tuple(deps), _freeze_value(checks), key, cacheable)
        stack.remove(name)
        return compiled[name]

    for name in definitions:
        visit(name)
    return CompiledPlan(plan["operation_id"], generation, tuple(compiled.values()), _freeze_value(elicitation),
                        reference, MappingProxyType(bindings))

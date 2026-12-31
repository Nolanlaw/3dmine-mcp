"""Capability-scoped plan builder and client, independent of executor backends."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..camel_ir import SpatialReference
from .operations import OPERATIONS


@dataclass
class MinePlan:
    operation_id: str
    token: str
    generation: int
    spatial_reference: SpatialReference | None = None
    nodes: list[dict] = field(default_factory=list)

    def add(self, name, operation, *, inputs=None, depends_on=(), checks=None):
        self.nodes.append({"id": name, "op": operation, "route": OPERATIONS[operation].route.value,
                           "inputs": inputs or {}, "depends_on": list(depends_on), "checks": checks or {}})
        return self

    def as_dict(self):
        data = {"schema": "3dmine-plan/v2", "operation_id": self.operation_id, "capability_token": self.token,
                "expected_generation": self.generation, "nodes": self.nodes}
        if self.spatial_reference is not None:
            data["spatial_reference"] = asdict(self.spatial_reference)
        return data


class MineClient:
    # Bound by the SDK package once the workspace implementation is defined.
    workspace_type: type

    def __init__(self, workspace=None):
        self.workspace = workspace if workspace is not None else self.workspace_type.demo()

    def discover(self, query, limit=5, kind=None):
        return self.workspace.catalog.search(query, limit, kind)

    def plan(self, operation_id, scopes=None, *, spatial_reference=None):
        handle = self.workspace.capability(scopes)
        return MinePlan(operation_id, handle.token, handle.generation, spatial_reference)

    def compile(self, plan: MinePlan):
        return self.workspace.compile(plan.as_dict()).receipt()

    def run(self, plan: MinePlan, *, traceparent=None):
        return self.workspace.run(plan.as_dict(), traceparent=traceparent)

"""Static control/data separation and scoped, server-issued capabilities."""

import base64
from dataclasses import dataclass, field
import hmac
import json
import re
import secrets
import time
from types import MappingProxyType
from typing import Mapping

from ..executors.ports import Route
from ..headless.crs_guard import SpatialReference

IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,95}")
OUTPUT = re.compile(r"@([A-Za-z][A-Za-z0-9_-]{0,95})\.([A-Za-z][A-Za-z0-9_-]{0,95})")
DIGEST = re.compile(r"[a-f0-9]{64}")
MODELING_INPUTS = MappingProxyType({
    "workflow.dtm_contour@1": ".3ds",
    "workflow.section_plot@1": ".3dm",
    "workflow.tunnel_solid@1": ".3ds",
    "workflow.pit_bench_road@1": ".3ds",
})


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _freeze_value(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_value(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    return value


def thaw_value(value):
    """Give each executor its own ordinary JSON containers."""
    if isinstance(value, Mapping):
        return {key: thaw_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_value(item) for item in value]
    return value


def require_percent_grade(inputs):
    if (inputs.get("grade_unit", "percent") != "percent" or
            re.search(r"(?:g\s*/\s*t|ppm|ppb|fraction|克/吨)\s*[\])）]?$", inputs["grade_field"], re.I)):
        raise ValueError("native reserves require a percent grade field (fixed /100 conversion)")


def _encode(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _decode(value):
    return base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)


@dataclass(frozen=True)
class CapabilityHandle:
    token: str
    workspace: str
    generation: int
    scopes: frozenset[str]
    expires_at: int


class CapabilityAuthority:
    def __init__(self, scopes, *, clock=time.time):
        self._secret = secrets.token_bytes(32)
        self._scopes = frozenset(scopes)
        self._clock = clock

    def issue(self, workspace, generation, scopes, *, ttl=300) -> CapabilityHandle:
        scopes = frozenset(scopes)
        if not (scopes and scopes <= self._scopes and type(ttl) is int and 1 <= ttl <= 3600):
            raise PermissionError("unknown scope or invalid capability lifetime")
        if not IDENTIFIER.fullmatch(workspace) or type(generation) is not int or generation < 0:
            raise ValueError("invalid workspace binding or generation")
        expires = int(self._clock()) + ttl
        data = _json({"workspace": workspace, "generation": generation, "scopes": sorted(scopes),
                      "expires": expires, "nonce": secrets.token_hex(12)})
        tag = hmac.digest(self._secret, data, "sha256")
        return CapabilityHandle(_encode(data) + "." + _encode(tag), workspace, generation, scopes, expires)

    def verify(self, token, workspace, generation) -> CapabilityHandle:
        try:
            if not isinstance(token, str) or not 1 <= len(token) <= 8000:
                raise ValueError
            payload, signature = token.split(".")
            data, tag = _decode(payload), _decode(signature)
            if payload != _encode(data) or signature != _encode(tag) or not hmac.compare_digest(
                tag, hmac.digest(self._secret, data, "sha256")
            ):
                raise ValueError
            claims = json.loads(data)
        except (UnicodeError, ValueError) as exc:
            raise PermissionError("capability was not issued by this authority") from exc
        if claims["workspace"] != workspace or claims["generation"] != generation:
            raise PermissionError("capability workspace or generation mismatch")
        if self._clock() >= claims["expires"]:
            raise PermissionError("capability expired")
        return CapabilityHandle(token, workspace, generation, frozenset(claims["scopes"]), claims["expires"])


@dataclass(frozen=True)
class DataBinding:
    kind: str
    digest: str

    def __post_init__(self):
        if not DIGEST.fullmatch(self.digest):
            raise ValueError("data binding requires a SHA-256 digest")


@dataclass(frozen=True)
class InputPort:
    kind: str
    data: bool = False
    required: bool = True
    output_kind: str | None = None


# Sign-off-gated blasting CAD drafts. The workflow opens the staged official
# demo copies, dispatches real restricted commands through native.blasting_cad@1
# and records a licensed-engineer draft stamp on every receipt.
BLASTING_CAD = MappingProxyType({
    "workflow.blasting_cad@1": MappingProxyType({
        "variant": InputPort("control_text"),
        "design_ref": InputPort("drawing", data=True),
        "unit_ref": InputPort("drawing", data=True, required=False),
        "plan_ref": InputPort("drawing", data=True, required=False),
        "tunnel_ref": InputPort("drawing", data=True, required=False),
        "orebody_ref": InputPort("drawing", data=True, required=False),
        "pit_ref": InputPort("drawing", data=True, required=False),
    }),
})


@dataclass(frozen=True)
class Operation:
    route: Route
    inputs: Mapping[str, InputPort]
    outputs: Mapping[str, str]
    checks: Mapping[str, str] = field(default_factory=dict)
    requires_crs: bool = False
    cacheable: bool = False
    changes_session: bool = False
    optional_outputs: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CompiledNode:
    id: str
    op: str
    route: Route
    inputs: Mapping[str, object]
    depends_on: tuple[str, ...]
    checks: Mapping[str, object]
    cache_key: str
    cacheable: bool


@dataclass(frozen=True)
class DataText:
    """An external text observation with provenance. It is never a control value."""

    source: str
    text: str


@dataclass(frozen=True)
class CompiledPlan:
    operation_id: str
    expected_generation: int
    nodes: tuple[CompiledNode, ...]
    elicitation: tuple[Mapping[str, str], ...]
    spatial_reference: SpatialReference | None = None
    bindings: Mapping[str, DataBinding] = field(default_factory=lambda: MappingProxyType({}))

    def receipt(self):
        return {"status": "blocked" if self.elicitation else "ready", "operation_id": self.operation_id,
                "expected_generation": self.expected_generation, "elicitation": thaw_value(self.elicitation),
                "order": [n.id for n in self.nodes], "cache_keys": {n.id: n.cache_key for n in self.nodes},
                "lowering": {n.id: n.route.value for n in self.nodes}}

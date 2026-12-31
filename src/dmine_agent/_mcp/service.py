"""Service scoped to a single workspace and authentication principal."""

from functools import cached_property
import json

from .errors import error_envelope
from .projection import Projections


class ToolService(Projections):
    def __init__(self, workspace, profile="hybrid", *, workspace_factory=None):
        if workspace_factory is None:
            self.workspace = workspace
        else:
            self._workspace_factory = workspace_factory
        super().__init__()
        self._profile = profile

    @cached_property
    def tools(self):
        from .tools import PROFILES

        return {entry.name: entry for entry in PROFILES[self._profile]}

    @cached_property
    def workspace(self):
        return self._workspace_factory()

    def describe(self):
        if "tools" in self.__dict__:
            return [entry.descriptor() for entry in self.tools.values()]
        from .registry import PROFILES, descriptor

        return [descriptor(spec) for spec in PROFILES[self._profile]]

    def call(self, name, arguments):
        from .validators import normalize_integers

        try:
            entry = self.tools.get(name)
            if entry is None:
                raise ValueError("tool is outside the selected profile")
            entry.validate_input(arguments)
            arguments = normalize_integers(entry.input_schema, arguments)
            mode = arguments.pop("output_mode", "full")
            result = entry.run(self.workspace, **arguments)
            status = "blocked" if (result.get("status") == "blocked" or result.get("blocked")
                                   or result.get("ok") is False) else "ok"
            envelope = entry.validated_output(status, result)
            if mode != "full":
                envelope = entry.validated_output(status, self._project(envelope["data"], mode))
        except Exception as exc:
            return error_envelope(exc)
        return envelope


def list_bytes(profile: str) -> int:
    tools = ToolService(None, profile).describe()
    return len(json.dumps({"tools": tools}, ensure_ascii=False, separators=(",", ":")).encode())

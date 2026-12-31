"""Runtime entries are frozen dataclasses for replace()-compatible overrides."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
import json

from . import registry
from .schemas import OBJ, RESULTS, _ERROR_FIELDS, _PROJECTABLE, tool_output
from .validators import _PROJECTION_CHECKS, _compile_check, _fallback, _require_finite


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    run: Callable

    @cached_property
    def _fast_input(self):
        return _compile_check(self.input_schema)

    @cached_property
    def _fast_data(self):
        expected = RESULTS[self.name.removeprefix("dmine_")]
        return _compile_check(OBJ | {"properties": expected | _ERROR_FIELDS, "required": list(expected)})

    @cached_property
    def _input_validator(self):
        from jsonschema import Draft202012Validator

        return Draft202012Validator(self.input_schema)

    @cached_property
    def _output_validator(self):
        from jsonschema import Draft202012Validator

        return Draft202012Validator(tool_output(self.name))

    def validate_input(self, arguments):
        if not self._fast_input(arguments):
            _require_finite(arguments)
            self._input_validator.validate(arguments)

    def validated_output(self, status, data):
        envelope = {"status": status, "data": data}
        if type(status) is str and status in ("ok", "blocked") and type(data) is dict:
            check = self._fast_data
            if "projection" in data and self.name.removeprefix("dmine_") in _PROJECTABLE:
                mode = data["projection"]
                check = _PROJECTION_CHECKS.get(mode, _fallback) if type(mode) is str else _fallback
            if check(data):
                return envelope
        # Preserve legacy tuple/key normalization and detailed Draft errors.
        _require_finite(envelope)
        envelope = json.loads(json.dumps(envelope, ensure_ascii=False, allow_nan=False))
        self._output_validator.validate(envelope)
        return envelope

    def descriptor(self):
        return registry.descriptor(self)


def tool(name, description, properties, required, handler):
    return Tool(*registry.tool(name, description, properties, required, handler))


def _profiles():
    entries = {}
    for specs in registry.PROFILES.values():
        for spec in specs:
            if spec.name not in entries:
                entries[spec.name] = Tool(*spec)
    return {key: tuple(entries[spec.name] for spec in specs) for key, specs in registry.PROFILES.items()}


PROFILES = _profiles()
COMPACT, HYBRID, CODE_MODE = (PROFILES[key] for key in ("compact", "hybrid", "code_mode"))

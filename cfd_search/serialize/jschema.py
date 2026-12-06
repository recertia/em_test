"""Minimal Draft 2020-12 subset validator (stdlib only, local $ref only).

Covers exactly the keywords the shipped schemas use: type (incl.
lists), required, properties, additionalProperties (false or schema),
items, min/maxItems, minimum/maximum/exclusiveMinimum (numbers),
min/maxLength, pattern, enum, const, and local ``#/...`` $refs.
Anything else in a schema is ignored.
"""

from __future__ import annotations

import re
from typing import Any, NoReturn

from cfd_search.solver.exceptions import ConfigurationError


def validate(schema: dict[str, Any], value: Any) -> None:
    """Validate ``value`` against ``schema`` (raises on any violation)."""
    if not isinstance(schema, dict):
        raise ConfigurationError("schema must be an object")
    _check(schema, schema, value, "$")


def _fail(path: str, reason: str) -> NoReturn:
    raise ConfigurationError(f"{path}: {reason}")


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "unknown"


def _equals_strict(left: Any, right: Any) -> bool:
    if _json_type(left) != _json_type(right) and not (
        _json_type(left) in ("integer", "number") and _json_type(right) in ("integer", "number")
    ):
        return False
    return bool(left == right)


def _resolve(root: dict[str, Any], ref: str, path: str) -> dict[str, Any]:
    if not ref.startswith("#/"):
        _fail(path, f"only local $ref allowed, got {ref!r}")
    node: Any = root
    for part in ref[2:].split("/"):
        if not isinstance(node, dict) or part not in node:
            _fail(path, f"unresolvable $ref {ref!r}")
        node = node[part]
    if not isinstance(node, dict):
        _fail(path, f"unresolvable $ref {ref!r}")
    return node


def _check(root: dict[str, Any], schema: dict[str, Any], value: Any, path: str) -> None:
    if "$ref" in schema:
        ref = schema["$ref"]
        if not isinstance(ref, str):
            _fail(path, "$ref must be a string")
        _check(root, _resolve(root, ref, path), value, path)
        return
    expected = schema.get("type")
    if expected is not None:
        kinds = [expected] if isinstance(expected, str) else expected
        actual = _json_type(value)
        if actual == "integer" and "number" in kinds:
            actual = "number"
        if actual not in kinds:
            _fail(path, f"must be of type {expected}")
    if "const" in schema and not _equals_strict(value, schema["const"]):
        _fail(path, f"must equal {schema['const']!r}")
    if "enum" in schema and not any(_equals_strict(value, each) for each in schema["enum"]):
        _fail(path, f"must be one of {schema['enum']}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                _fail(path, f"missing required field {key!r}")
        props = schema.get("properties", {})
        for key, sub in props.items():
            if key in value:
                _check(root, sub, value[key], f"{path}.{key}")
        extra = schema.get("additionalProperties", True)
        for key in value:
            if key in props:
                continue
            if extra is False:
                _fail(path, f"unknown field {key!r}")
            if isinstance(extra, dict):
                _check(root, extra, value[key], f"{path}.{key}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            _fail(path, "too few items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            _fail(path, "too many items")
        if "items" in schema:
            for index, entry in enumerate(value):
                _check(root, schema["items"], entry, f"{path}[{index}]")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            _fail(path, "string too short")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            _fail(path, "string too long")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            _fail(path, "string does not match pattern")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            _fail(path, "below minimum")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            _fail(path, "at or below exclusive minimum")
        if "maximum" in schema and value > schema["maximum"]:
            _fail(path, "above maximum")

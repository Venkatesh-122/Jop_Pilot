"""Turn a Pydantic model into the JSON Schema an LLM sees for a tool's arguments.

The Pydantic model stays the single source of truth: the schema shown to the model and
the validation applied to its output come from the same class, so they cannot drift.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


def tool_input_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Self-contained, compact JSON Schema for `model`.

    Pydantic puts nested models and enums under "$defs" and points at them with "$ref",
    and adds a "title" to every field. Providers support "$ref" unevenly and titles only
    cost tokens, so references are inlined and titles removed. Recursive models are
    rejected, because inlining them would never terminate.
    """
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})
    cleaned = _inline(schema, definitions, resolving=())
    if not isinstance(cleaned, dict):
        raise TypeError(f"schema for {model.__name__} is not an object")
    return cleaned


def _inline(node: Any, definitions: dict[str, Any], resolving: tuple[str, ...]) -> Any:
    if isinstance(node, list):
        return [_inline(item, definitions, resolving) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        name = str(node["$ref"]).rsplit("/", 1)[-1]
        if name in resolving:
            raise ValueError(f"recursive schema reference to {name!r} cannot be inlined")
        # Keys next to "$ref" (e.g. "description", "default") override the shared definition.
        merged = {**definitions[name], **{k: v for k, v in node.items() if k != "$ref"}}
        return _inline(merged, definitions, (*resolving, name))
    return {
        key: _inline(value, definitions, resolving)
        for key, value in node.items()
        # "title" metadata is a string; a *property* named "title" maps to a dict and stays.
        if not (key == "title" and isinstance(value, str))
    }

"""Tool definitions and argument checks: what the model sees matches what the code validates."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast

import pytest
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from jobpilot.agent.json_schema import tool_input_schema
from jobpilot.agent.tool_registry import ToolContext, ToolRegistry
from jobpilot.agent.tools import SEARCH_JOBS, build_tool_registry
from jobpilot.enums import ToolCallStatus
from jobpilot.search.search_service import SearchService


class _TreeNode(BaseModel):
    children: list[_TreeNode] = []


class _Untouchable:
    """Stands in for the database session and search service: any use fails the test."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"a tool touched {name!r} although its arguments were rejected")


# Rejected arguments must be answered before any database or search access.
NO_IO_CONTEXT = ToolContext(
    user_id=1, session=cast(AsyncSession, _Untouchable()), search=cast(SearchService, _Untouchable())
)


def walk(node: Any) -> Iterator[tuple[str, Any]]:
    """Every (key, value) pair in a JSON document, at any depth."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield key, value
            yield from walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from walk(item)


def test_the_five_tools_are_offered_in_a_fixed_order() -> None:
    # A fixed order keeps the tool definitions byte-identical, so the prompt prefix caches.
    assert build_tool_registry().names == [
        "search_jobs",
        "get_job_details",
        "save_job",
        "list_saved_jobs",
        "update_profile",
    ]


def test_schemas_are_self_contained_and_carry_no_titles() -> None:
    for definition in build_tool_registry().definitions():
        pairs = list(walk(definition.input_schema))
        keys = {key for key, _ in pairs}
        assert "$ref" not in keys, definition.name
        assert "$defs" not in keys, definition.name
        assert not any(key == "title" and isinstance(value, str) for key, value in pairs), definition.name


def test_search_jobs_schema_inlines_filters_with_their_enums_and_bounds() -> None:
    schema = SEARCH_JOBS.definition().input_schema
    filters = schema["properties"]["filters"]

    assert filters["additionalProperties"] is False  # unknown filter names are rejected
    assert filters["properties"]["work_modes"]["items"]["enum"] == ["onsite", "hybrid", "remote"]
    assert schema["properties"]["limit"]["maximum"] == 10


def test_duplicate_tool_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate tool name"):
        ToolRegistry([SEARCH_JOBS, SEARCH_JOBS])


def test_recursive_argument_models_cannot_be_inlined() -> None:
    with pytest.raises(ValueError, match="recursive"):
        tool_input_schema(_TreeNode)


async def test_invalid_arguments_come_back_as_field_level_details() -> None:
    outcome = await build_tool_registry().execute(
        "search_jobs",
        {"limit": 50, "filters": {"work_modes": ["moon"]}, "colour": "red"},
        NO_IO_CONTEXT,
    )

    assert outcome.status is ToolCallStatus.INVALID_ARGUMENTS
    error = outcome.content["error"]
    assert error["code"] == "invalid_arguments"
    assert {detail["field"] for detail in error["details"]} == {"limit", "filters.work_modes.0", "colour"}


async def test_a_tool_cannot_act_on_another_user() -> None:
    outcome = await build_tool_registry().execute("save_job", {"user_id": 2, "job_id": 7}, NO_IO_CONTEXT)

    assert outcome.status is ToolCallStatus.INVALID_ARGUMENTS
    assert outcome.content["error"]["code"] == "forbidden_user"
    assert "user_id=1" in outcome.content["error"]["message"]  # tells the model how to fix it


async def test_an_unknown_tool_name_lists_the_real_tools() -> None:
    outcome = await build_tool_registry().execute("apply_to_job", {}, NO_IO_CONTEXT)

    assert outcome.status is ToolCallStatus.ERROR
    assert outcome.content["error"]["code"] == "unknown_tool"
    assert "search_jobs" in outcome.content["error"]["message"]

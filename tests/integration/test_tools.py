"""The five tools against the real database, through the registry the agent uses."""

from __future__ import annotations

import dataclasses
import json

import pytest
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from jobpilot.agent.tool_registry import ToolContext, ToolRegistry, ToolSpec
from jobpilot.agent.tools import SAVE_JOB, SaveJobArgs, build_tool_registry
from jobpilot.enums import ToolCallStatus
from jobpilot.repositories.profiles import ProfileRepository
from jobpilot.repositories.saved_jobs import SavedJobRepository
from jobpilot.search.postgres_fts import PostgresFullTextSearch
from tests.integration.dataset import Dataset

pytestmark = pytest.mark.db


@pytest.fixture
def registry() -> ToolRegistry:
    return build_tool_registry()


@pytest.fixture
def context(session: AsyncSession, search: PostgresFullTextSearch, dataset: Dataset) -> ToolContext:
    return ToolContext(user_id=dataset.user_id, session=session, search=search)


async def test_search_jobs_reports_which_jobs_it_showed(
    registry: ToolRegistry, context: ToolContext, dataset: Dataset
) -> None:
    outcome = await registry.execute(
        "search_jobs", {"query": "python", "filters": {"locations": ["Bengaluru"]}}, context
    )

    assert outcome.status is ToolCallStatus.SUCCESS
    assert set(dataset.names(outcome.job_ids)) == {"T-PY-BLR", "T-INTERN-BLR"}
    assert outcome.content["total"] == 2
    assert "score" not in outcome.content["jobs"][0]  # uncalibrated; never shown to the model


async def test_an_empty_search_tells_the_model_how_to_recover(
    registry: ToolRegistry, context: ToolContext
) -> None:
    outcome = await registry.execute(
        "search_jobs", {"query": "python", "filters": {"locations": ["Germany"]}}, context
    )

    assert outcome.content["total"] == 0
    assert outcome.content["hint"].startswith("No jobs matched")


async def test_get_job_details_returns_the_full_posting(
    registry: ToolRegistry, context: ToolContext, dataset: Dataset
) -> None:
    job_id = dataset.job_id("T-PY-BLR")

    outcome = await registry.execute("get_job_details", {"job_id": job_id}, context)

    assert outcome.status is ToolCallStatus.SUCCESS
    assert outcome.content["company"]["name"] == "Kitepay"
    assert outcome.content["skills"] == ["FastAPI", "PostgreSQL", "Python"]
    assert outcome.job_ids == (job_id,)


async def test_saving_is_idempotent_and_shows_up_in_the_saved_list(
    registry: ToolRegistry, context: ToolContext, dataset: Dataset
) -> None:
    arguments = {"user_id": dataset.user_id, "job_id": dataset.job_id("T-ML-HYD")}

    first = await registry.execute("save_job", arguments, context)
    again = await registry.execute("save_job", arguments, context)
    listed = await registry.execute("list_saved_jobs", {"user_id": dataset.user_id}, context)

    assert first.content["already_saved"] is False
    assert again.content["already_saved"] is True
    assert again.content["saved_at"] == first.content["saved_at"]
    assert listed.content["total"] == 1
    assert listed.job_ids == (dataset.job_id("T-ML-HYD"),)


async def test_closed_and_unknown_jobs_are_reported_not_raised(
    registry: ToolRegistry, context: ToolContext, dataset: Dataset
) -> None:
    closed = await registry.execute(
        "save_job", {"user_id": dataset.user_id, "job_id": dataset.job_id("T-CLOSED")}, context
    )
    missing = await registry.execute("get_job_details", {"job_id": 999_999}, context)

    assert (closed.status, closed.content["error"]["code"]) == (ToolCallStatus.ERROR, "job_closed")
    assert (missing.status, missing.content["error"]["code"]) == (ToolCallStatus.ERROR, "not_found")


async def test_update_profile_applies_a_merge_patch(
    registry: ToolRegistry, context: ToolContext, dataset: Dataset
) -> None:
    first = await registry.execute(
        "update_profile",
        {
            "user_id": dataset.user_id,
            "fields": {
                "skills": ["Python", "Go"],
                "headline": None,
                "extra_preferences": {"company_size": "startup"},
            },
        },
        context,
    )
    second = await registry.execute(
        "update_profile",
        {
            "user_id": dataset.user_id,
            "fields": {"extra_preferences": {"company_size": None, "remote_ok": True}},
        },
        context,
    )

    assert first.content["updated_fields"] == ["extra_preferences", "headline", "skills"]
    profile = first.content["profile"]
    assert profile["skills"] == ["Python", "Go"]  # a list replaces the stored list
    assert profile["headline"] is None  # null clears
    assert profile["preferred_locations"] == ["Bengaluru", "Hyderabad"]  # not sent: untouched
    # extra_preferences merges key by key; a null value removes that key.
    assert second.content["profile"]["extra_preferences"] == {"remote_ok": True}


async def test_a_minimum_salary_needs_a_currency(
    registry: ToolRegistry, context: ToolContext, dataset: Dataset, session: AsyncSession
) -> None:
    other_user = dataclasses.replace(context, user_id=dataset.other_user_id)  # has no profile yet

    outcome = await registry.execute(
        "update_profile", {"user_id": dataset.other_user_id, "fields": {"min_salary": 1_500_000}}, other_user
    )

    assert outcome.status is ToolCallStatus.INVALID_ARGUMENTS  # the model may retry with a currency
    assert "salary_currency" in outcome.content["error"]["message"]
    assert (await ProfileRepository(session).get(dataset.other_user_id)).min_salary is None


async def test_a_crashing_tool_undoes_only_its_own_writes(
    context: ToolContext, dataset: Dataset, session: AsyncSession
) -> None:
    async def save_then_crash(args: SaveJobArgs, ctx: ToolContext) -> BaseModel:
        await SavedJobRepository(ctx.session).save(ctx.user_id, args.job_id)
        raise RuntimeError("internal detail the model must not see")

    crashing = ToolSpec(
        name="save_then_crash", description="test", args_model=SaveJobArgs, handler=save_then_crash
    )
    registry = ToolRegistry([SAVE_JOB, crashing])
    kept, lost = dataset.job_id("T-PY-BLR"), dataset.job_id("T-ML-HYD")

    saved = await registry.execute("save_job", {"user_id": dataset.user_id, "job_id": kept}, context)
    crashed = await registry.execute("save_then_crash", {"user_id": dataset.user_id, "job_id": lost}, context)
    await session.commit()

    assert saved.status is ToolCallStatus.SUCCESS
    assert (crashed.status, crashed.content["error"]["code"]) == (ToolCallStatus.ERROR, "internal_error")
    assert "internal detail" not in json.dumps(crashed.content)
    # The SAVEPOINT rolled back the crashed tool's write; the earlier save survived.
    page = await SavedJobRepository(session).list_for_user(dataset.user_id)
    assert [item.job_id for item in page.items] == [kept]

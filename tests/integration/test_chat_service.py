"""Whole chat turns: fake LLM, real tools and database. Checks what each turn leaves stored."""

from __future__ import annotations

import json
from collections.abc import Callable

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobpilot.agent.loop import TurnOutcome
from jobpilot.agent.service import ChatService, ConversationNotFoundError, UserNotFoundError
from jobpilot.agent.tools import build_tool_registry
from jobpilot.db.models import Message, ToolCall
from jobpilot.enums import MessageRole, ToolCallStatus
from jobpilot.llm.fake_client import FakeLLMClient, json_reply, tool_calls
from jobpilot.llm.llm_client import (
    AssistantMessage,
    LLMRequest,
    LLMResponse,
    LLMUnavailableError,
    ToolResultsMessage,
    UserMessage,
)
from jobpilot.repositories.saved_jobs import SavedJobRepository
from jobpilot.search.postgres_fts import PostgresFullTextSearch
from tests.integration.dataset import NOW, Dataset

pytestmark = pytest.mark.db


def chat_service(llm: FakeLLMClient) -> ChatService:
    """A service per turn is fine: all conversation state lives in the database."""
    return ChatService(
        llm=llm,
        registry=build_tool_registry(),
        search_factory=lambda session: PostgresFullTextSearch(session, clock=lambda: NOW),
        max_steps=6,
        memory_messages=10,
        today=NOW.date,
    )


def reply_citing_search_results(message: str) -> Callable[[LLMRequest], LLMResponse]:
    """A scripted reply that cites every job the preceding search returned."""

    def respond(request: LLMRequest) -> LLMResponse:
        results = request.messages[-1]
        assert isinstance(results, ToolResultsMessage)
        return json_reply(message, job_ids=[job["id"] for job in results.results[0].content["jobs"]])

    return respond


async def test_a_turn_stores_both_messages_and_its_tool_calls(
    session: AsyncSession, session_factory: async_sessionmaker[AsyncSession], dataset: Dataset
) -> None:
    llm = FakeLLMClient(
        [
            tool_calls(("search_jobs", {"query": "python", "filters": {"locations": ["Bengaluru"]}})),
            reply_citing_search_results("Two Python roles in Bengaluru."),
        ]
    )

    result = await chat_service(llm).handle_turn(
        session, user_id=dataset.user_id, text="python jobs in Bengaluru"
    )

    assert result.outcome is TurnOutcome.ANSWERED
    assert set(dataset.names(result.reply.job_ids)) == {"T-PY-BLR", "T-INTERN-BLR"}
    # The system prompt was built from the stored profile (long-term memory).
    assert "- skills: Python, FastAPI, PostgreSQL, Docker" in llm.requests[0].system.dynamic

    async with session_factory() as fresh:  # a new session sees only what was committed
        messages = (await fresh.scalars(select(Message).order_by(Message.id))).all()
        calls = (await fresh.scalars(select(ToolCall))).all()
    assert [(m.role, m.content) for m in messages] == [
        (MessageRole.USER, "python jobs in Bengaluru"),
        (MessageRole.ASSISTANT, "Two Python roles in Bengaluru."),
    ]
    assert messages[1].structured_reply == result.reply.model_dump(mode="json")
    assert [(c.tool_name, c.status, c.step, c.message_id) for c in calls] == [
        ("search_jobs", ToolCallStatus.SUCCESS, 1, messages[0].id)
    ]


async def test_the_next_turn_remembers_which_jobs_were_shown(session: AsyncSession, dataset: Dataset) -> None:
    first = await chat_service(
        FakeLLMClient(
            [
                tool_calls(("search_jobs", {"query": "python", "filters": {"locations": ["Bengaluru"]}})),
                reply_citing_search_results("Two Python roles."),
            ]
        )
    ).handle_turn(session, user_id=dataset.user_id, text="python jobs in Bengaluru")
    second_job = first.reply.job_ids[1]
    llm = FakeLLMClient(
        [
            tool_calls(("save_job", {"user_id": dataset.user_id, "job_id": second_job})),
            json_reply("Saved it.", job_ids=[second_job]),
        ]
    )

    second = await chat_service(llm).handle_turn(
        session, user_id=dataset.user_id, text="save the second one", conversation_id=first.conversation_id
    )

    # Short-term memory: the earlier exchange is replayed, the reply as its JSON with ids.
    user_turn, remembered_reply, new_turn = llm.requests[0].messages
    assert user_turn == UserMessage("python jobs in Bengaluru")
    assert isinstance(remembered_reply, AssistantMessage)
    assert json.loads(remembered_reply.text)["job_ids"] == first.reply.job_ids
    assert new_turn == UserMessage("save the second one")
    assert second.outcome is TurnOutcome.ANSWERED
    page = await SavedJobRepository(session).list_for_user(dataset.user_id)
    assert [item.job_id for item in page.items] == [second_job]


async def test_a_profile_change_reaches_the_next_turns_system_prompt(
    session: AsyncSession, dataset: Dataset
) -> None:
    learning = FakeLLMClient(
        [
            tool_calls(
                ("update_profile", {"user_id": dataset.user_id, "fields": {"skills": ["Python", "Rust"]}})
            ),
            json_reply("Noted: Python and Rust."),
        ]
    )
    first = await chat_service(learning).handle_turn(
        session, user_id=dataset.user_id, text="I know Python and Rust"
    )
    next_turn = FakeLLMClient([json_reply("Hello again.")])

    await chat_service(next_turn).handle_turn(
        session, user_id=dataset.user_id, text="hi", conversation_id=first.conversation_id
    )

    # Within a turn the prompt stays frozen (prompt cache, replayed thinking)...
    assert learning.requests[1].system == learning.requests[0].system
    # ...and the next turn rebuilds it from the updated profile.
    assert "- skills: Python, Rust" in next_turn.requests[0].system.dynamic


async def test_conversations_belong_to_one_user(session: AsyncSession, dataset: Dataset) -> None:
    first = await chat_service(FakeLLMClient([json_reply("Hi.")])).handle_turn(
        session, user_id=dataset.user_id, text="hi"
    )
    no_llm_calls_expected = FakeLLMClient([])

    with pytest.raises(ConversationNotFoundError):
        await chat_service(no_llm_calls_expected).handle_turn(
            session, user_id=dataset.other_user_id, text="hi", conversation_id=first.conversation_id
        )
    with pytest.raises(UserNotFoundError):
        await chat_service(no_llm_calls_expected).handle_turn(session, user_id=999_999, text="hi")
    assert no_llm_calls_expected.requests == []


async def test_an_llm_failure_keeps_the_message_and_the_finished_tool_calls(
    session: AsyncSession, session_factory: async_sessionmaker[AsyncSession], dataset: Dataset
) -> None:
    job_id = dataset.job_id("T-ML-HYD")
    llm = FakeLLMClient(
        [
            tool_calls(("save_job", {"user_id": dataset.user_id, "job_id": job_id})),
            LLMUnavailableError("overloaded"),
        ]
    )

    with pytest.raises(LLMUnavailableError):
        await chat_service(llm).handle_turn(session, user_id=dataset.user_id, text="save the ML job")

    async with session_factory() as fresh:
        roles = (await fresh.scalars(select(Message.role))).all()
        calls = (await fresh.scalars(select(ToolCall.tool_name))).all()
        saved = await SavedJobRepository(fresh).list_for_user(dataset.user_id)
    # Commit points: the user message before the first LLM call, each tool call with its
    # audit row. The save happened and is on record; only the reply is missing.
    assert roles == [MessageRole.USER]
    assert calls == ["save_job"]
    assert [item.job_id for item in saved.items] == [job_id]

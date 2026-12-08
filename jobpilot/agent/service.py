"""One chat turn, end to end: load memory, run the agent loop, persist everything.

Transaction boundaries (the service owns them; repositories never commit):
  1. The user's message is committed before the first LLM call, so no database
     transaction - and no pooled connection - is held while the model thinks.
  2. Each tool call commits together with its audit row, so a saved job and the record
     of saving it can never disagree, even if a later step fails.
  3. The assistant's reply is committed at the end.
If the LLM fails mid-turn, the user message and the tool calls made so far stay on
record; the next turn sees the unanswered message in its memory.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from jobpilot.agent.loop import AgentLoop, TurnOutcome
from jobpilot.agent.memory import build_history, remembered_job_ids
from jobpilot.agent.output import AgentReply
from jobpilot.agent.prompts import build_system_prompt
from jobpilot.agent.tool_registry import ToolContext, ToolOutcome, ToolRegistry
from jobpilot.config import Settings
from jobpilot.db.models import User
from jobpilot.enums import MessageRole
from jobpilot.llm.llm_client import LLMClient, TokenUsage, ToolCallRequest
from jobpilot.repositories.conversations import ConversationRepository
from jobpilot.repositories.profiles import ProfileRepository
from jobpilot.search.factory import build_search_service
from jobpilot.search.search_service import SearchService
from jobpilot.text import normalize_whitespace

logger = logging.getLogger(__name__)

TITLE_MAX_LENGTH = 80


class ChatError(Exception):
    """A turn that cannot start because of the request itself."""


class UserNotFoundError(ChatError):
    pass


class ConversationNotFoundError(ChatError):
    pass


@dataclass(frozen=True)
class TurnResult:
    conversation_id: uuid.UUID
    user_message_id: int
    assistant_message_id: int
    reply: AgentReply
    outcome: TurnOutcome
    steps: int
    tool_calls: int
    usage: TokenUsage
    fallback_used: bool


class _RecordingExecutor:
    """Runs tools through the registry and commits each call with its audit row."""

    def __init__(
        self,
        registry: ToolRegistry,
        context: ToolContext,
        conversations: ConversationRepository,
        *,
        conversation_id: uuid.UUID,
        user_message_id: int,
    ) -> None:
        self._registry = registry
        self._context = context
        self._conversations = conversations
        self._conversation_id = conversation_id
        self._user_message_id = user_message_id

    async def execute(self, call: ToolCallRequest) -> ToolOutcome:
        return await self._registry.execute(call.name, call.arguments, self._context)

    async def record(self, step: int, call: ToolCallRequest, outcome: ToolOutcome) -> None:
        await self._conversations.add_tool_call(
            conversation_id=self._conversation_id,
            message_id=self._user_message_id,
            step=step,
            provider_call_id=call.id,
            tool_name=call.name,
            arguments=call.arguments,
            result=outcome.content,
            status=outcome.status,
            error_message=outcome.error_message,
            latency_ms=outcome.latency_ms,
        )
        await self._context.session.commit()


def _today_utc() -> date:
    return datetime.now(UTC).date()


class ChatService:
    def __init__(
        self,
        *,
        llm: LLMClient,
        registry: ToolRegistry,
        search_factory: Callable[[AsyncSession], SearchService],
        max_steps: int,
        memory_messages: int,
        today: Callable[[], date] = _today_utc,
    ) -> None:
        self._registry = registry
        self._loop = AgentLoop(llm, registry.definitions(), max_steps=max_steps)
        self._search_factory = search_factory
        self._memory_messages = memory_messages
        self._today = today

    @classmethod
    def from_settings(cls, settings: Settings, *, llm: LLMClient, registry: ToolRegistry) -> ChatService:
        return cls(
            llm=llm,
            registry=registry,
            search_factory=lambda session: build_search_service(session, settings),
            max_steps=settings.agent_max_steps,
            memory_messages=settings.agent_memory_messages,
        )

    async def handle_turn(
        self,
        session: AsyncSession,
        *,
        user_id: int,
        text: str,
        conversation_id: uuid.UUID | None = None,
    ) -> TurnResult:
        text = text.strip()
        if not text:
            raise ValueError("message text must not be empty")
        if await session.get(User, user_id) is None:
            raise UserNotFoundError(f"user {user_id} does not exist")

        conversations = ConversationRepository(session)
        if conversation_id is None:
            conversation_id = await conversations.create(
                user_id, title=normalize_whitespace(text)[:TITLE_MAX_LENGTH]
            )
        elif not await conversations.belongs_to(conversation_id, user_id):
            raise ConversationNotFoundError(f"conversation {conversation_id} not found")

        # Memory is read before the new message is stored, so it holds only earlier turns.
        stored = await conversations.recent_messages(conversation_id, self._memory_messages)
        user_message_id = await conversations.add_message(conversation_id, MessageRole.USER, text)
        profile = await ProfileRepository(session).get(user_id)
        await session.commit()

        context = ToolContext(user_id=user_id, session=session, search=self._search_factory(session))
        executor = _RecordingExecutor(
            self._registry,
            context,
            conversations,
            conversation_id=conversation_id,
            user_message_id=user_message_id,
        )
        result = await self._loop.run(
            system=build_system_prompt(profile, user_id=user_id, today=self._today()),
            history=build_history(stored),
            user_text=text,
            executor=executor,
            known_job_ids=remembered_job_ids(stored),
        )

        assistant_message_id = await conversations.add_message(
            conversation_id,
            MessageRole.ASSISTANT,
            result.reply.message,
            structured_reply=result.reply.model_dump(mode="json"),
        )
        await conversations.touch(conversation_id)
        await session.commit()

        logger.info(
            "chat turn finished",
            extra={
                "user_id": user_id,
                "conversation_id": str(conversation_id),
                "outcome": result.outcome.value,
                "steps": result.steps,
                "tool_calls": result.tool_calls,
                "input_tokens": result.usage.input_tokens,
                "output_tokens": result.usage.output_tokens,
                "cache_read_tokens": result.usage.cache_read_tokens,
                "fallback_used": result.fallback_used,
            },
        )
        return TurnResult(
            conversation_id=conversation_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            reply=result.reply,
            outcome=result.outcome,
            steps=result.steps,
            tool_calls=result.tool_calls,
            usage=result.usage,
            fallback_used=result.fallback_used,
        )

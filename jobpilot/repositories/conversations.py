"""Conversations, their messages (short-term memory) and the tool-call audit trail."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from jobpilot.db.models import Conversation, Message, ToolCall
from jobpilot.enums import MessageRole, ToolCallStatus

TOOL_NAME_MAX_LENGTH = 64  # tool_calls.tool_name: a hallucinated name can be longer
PROVIDER_CALL_ID_MAX_LENGTH = 100


@dataclass(frozen=True)
class StoredMessage:
    id: int
    role: MessageRole
    content: str
    structured_reply: dict[str, Any] | None


class ConversationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, user_id: int, title: str | None) -> uuid.UUID:
        conversation = Conversation(user_id=user_id, title=title)
        self._session.add(conversation)
        await self._session.flush()
        return conversation.id

    async def belongs_to(self, conversation_id: uuid.UUID, user_id: int) -> bool:
        """False for a missing conversation and for someone else's: callers answer 404 for
        both, so a guessed id reveals nothing."""
        stmt = select(Conversation.id).where(
            Conversation.id == conversation_id, Conversation.user_id == user_id
        )
        return await self._session.scalar(stmt) is not None

    async def recent_messages(self, conversation_id: uuid.UUID, limit: int) -> list[StoredMessage]:
        """The last `limit` messages, oldest first (index ix_messages_conversation_id_id,
        read backwards, then reversed here)."""
        if limit <= 0:
            return []
        stmt = (
            select(Message.id, Message.role, Message.content, Message.structured_reply)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.id.desc())
            .limit(limit)
        )
        rows = (await self._session.execute(stmt)).all()
        return [
            StoredMessage(
                id=row.id, role=row.role, content=row.content, structured_reply=row.structured_reply
            )
            for row in reversed(rows)
        ]

    async def add_message(
        self,
        conversation_id: uuid.UUID,
        role: MessageRole,
        content: str,
        *,
        structured_reply: dict[str, Any] | None = None,
    ) -> int:
        message = Message(
            conversation_id=conversation_id, role=role, content=content, structured_reply=structured_reply
        )
        self._session.add(message)
        await self._session.flush()
        return message.id

    async def add_tool_call(
        self,
        *,
        conversation_id: uuid.UUID,
        message_id: int,
        step: int,
        provider_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        status: ToolCallStatus,
        error_message: str | None,
        latency_ms: int,
    ) -> None:
        self._session.add(
            ToolCall(
                conversation_id=conversation_id,
                message_id=message_id,
                step=step,
                provider_call_id=provider_call_id[:PROVIDER_CALL_ID_MAX_LENGTH],
                tool_name=tool_name[:TOOL_NAME_MAX_LENGTH],
                arguments=arguments,
                result=result,
                status=status,
                error_message=error_message,
                latency_ms=latency_ms,
            )
        )
        await self._session.flush()

    async def touch(self, conversation_id: uuid.UUID) -> None:
        """Bump updated_at so "recent conversations" lists stay ordered by activity."""
        await self._session.execute(
            update(Conversation).where(Conversation.id == conversation_id).values(updated_at=func.now())
        )

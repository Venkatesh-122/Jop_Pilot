"""POST /chat: one conversational turn with the agent."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter

from jobpilot.api.deps import ServicesDep, SessionDep
from jobpilot.api.errors import ErrorResponse, TurnTimeoutError
from jobpilot.api.schemas import ChatRequest, ChatResponse, TurnMeta

router = APIRouter(tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Unknown user or conversation."},
        422: {"model": ErrorResponse, "description": "Invalid request body."},
        502: {"model": ErrorResponse, "description": "The LLM provider could not be reached."},
        503: {"model": ErrorResponse, "description": "The LLM provider is rate limiting; see Retry-After."},
        504: {"model": ErrorResponse, "description": "The LLM or the whole turn timed out."},
    },
)
async def chat(body: ChatRequest, session: SessionDep, services: ServicesDep) -> ChatResponse:
    """Send a message; get the agent's reply. Retries with backoff for transient LLM
    failures happen inside; the whole turn is bounded by CHAT_TURN_TIMEOUT_SECONDS."""
    deadline = services.settings.chat_turn_timeout_seconds
    timeout = asyncio.timeout(deadline)
    try:
        async with timeout:
            result = await services.chat.handle_turn(
                session, user_id=body.user_id, text=body.message, conversation_id=body.conversation_id
            )
    except TimeoutError as exc:
        if timeout.expired():  # our deadline, not some TimeoutError raised inside the turn
            raise TurnTimeoutError(deadline) from exc
        raise
    return ChatResponse(
        conversation_id=result.conversation_id,
        message_id=result.assistant_message_id,
        reply=result.reply,
        meta=TurnMeta(outcome=result.outcome, steps=result.steps, tool_calls=result.tool_calls),
    )

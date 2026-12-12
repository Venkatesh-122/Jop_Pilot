"""Request and response bodies of the HTTP API (they also generate the OpenAPI docs)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from jobpilot.agent.loop import TurnOutcome
from jobpilot.agent.output import AgentReply
from jobpilot.repositories.saved_jobs import SavedJobItem

MAX_USER_MESSAGE_LENGTH: Final = 4000

UserText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_USER_MESSAGE_LENGTH)
]


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"user_id": 4, "message": "Find remote Python backend jobs paying at least 12 LPA"},
                {
                    "user_id": 4,
                    "message": "Save the second one",
                    "conversation_id": "3b0f6a2e-5c1d-4f7a-9e2b-8d4c1a7f6e10",
                },
            ]
        },
    )

    # No authentication in this project, so the caller names the user. In production the
    # user id comes from the verified auth token, never from the request body.
    user_id: int = Field(ge=1)
    message: UserText
    conversation_id: uuid.UUID | None = Field(
        default=None, description="Omit to start a new conversation; pass the returned id to continue it."
    )


class TurnMeta(BaseModel):
    outcome: TurnOutcome = Field(description="How the turn ended, e.g. answered, repaired, step_limit.")
    steps: int = Field(description="LLM calls made in this turn.")
    tool_calls: int


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    message_id: int = Field(description="Id of the stored assistant message.")
    reply: AgentReply
    meta: TurnMeta


class SavedJobsResponse(BaseModel):
    user_id: int
    total: int
    limit: int
    offset: int
    items: list[SavedJobItem]


class SaveJobResponse(BaseModel):
    job_id: int
    already_saved: bool
    saved_at: datetime


class DemoUserResponse(BaseModel):
    """The shared user the public web page acts as."""

    user_id: int
    full_name: str | None
    headline: str | None
    skills: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    database: Literal["ok", "unreachable"]
    llm_provider: str
    version: str

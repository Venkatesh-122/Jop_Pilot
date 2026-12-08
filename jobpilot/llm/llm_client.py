"""The provider-neutral LLM interface: message types, request/response, errors, protocol.

The agent speaks only these types. Each provider (Anthropic, the offline stand-in, the
scripted fake used in tests) translates them to and from its own wire format, so
switching provider never touches agent code.

Conversation shape inside one turn:

    UserMessage -> AssistantMessage(tool_calls) -> ToolResultsMessage -> AssistantMessage ...

`AssistantMessage.provider_state` carries the provider's raw response content (for
Anthropic: thinking, text and tool_use blocks). Within a turn it is replayed verbatim,
because the API requires thinking blocks to come back unmodified in a tool loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field


class ToolDefinition(BaseModel):
    """A tool the model may call: a name, guidance on when to use it, and a JSON Schema."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    description: str
    input_schema: dict[str, Any]


# --------------------------------------------------------------------------- messages


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    """The model asking to run one tool. `id` pairs the call with its result."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class UserMessage:
    text: str


@dataclass(frozen=True, slots=True)
class AssistantMessage:
    text: str = ""
    tool_calls: tuple[ToolCallRequest, ...] = ()
    # Opaque provider content to replay verbatim (None: rebuild from text/tool_calls).
    provider_state: object | None = None


@dataclass(frozen=True, slots=True)
class ToolResult:
    call_id: str
    content: dict[str, Any]  # JSON-serialisable
    is_error: bool


@dataclass(frozen=True, slots=True)
class ToolResultsMessage:
    """The results of every tool call in the preceding assistant message, plus an
    optional note from the application (e.g. "this is your last step")."""

    results: tuple[ToolResult, ...]
    note: str | None = None


ChatMessage = UserMessage | AssistantMessage | ToolResultsMessage


# --------------------------------------------------------------------------- request / response


@dataclass(frozen=True, slots=True)
class SystemPrompt:
    """Split in two so the large, shared part can be cached across users and turns.

    `static` is identical for every user and request (instructions); `dynamic` changes
    per user and turn (profile, date). Providers with prompt caching put the cache
    breakpoint between them.
    """

    static: str
    dynamic: str


@dataclass(frozen=True, slots=True)
class LLMRequest:
    system: SystemPrompt
    messages: tuple[ChatMessage, ...]  # a snapshot: the loop keeps appending to its own list
    tools: tuple[ToolDefinition, ...]
    # False forbids tool calls for this request (the loop's final step).
    allow_tools: bool = True
    # JSON Schema the final text reply should follow. Providers that support constrained
    # decoding enforce it; the agent validates the reply either way.
    response_schema: dict[str, Any] | None = None


class StopReason(StrEnum):
    END_TURN = "end_turn"  # finished normally
    TOOL_USE = "tool_use"  # wants the tool calls run
    MAX_TOKENS = "max_tokens"  # cut off: text or tool input may be incomplete
    REFUSAL = "refusal"  # declined for policy reasons
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    tool_calls: tuple[ToolCallRequest, ...]
    stop_reason: StopReason
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: str = ""  # the model that actually produced the response
    provider_state: object | None = None
    request_id: str | None = None
    fallback_used: bool = False  # a fallback model answered after a policy decline
    refusal_category: str | None = None

    def to_message(self) -> AssistantMessage:
        return AssistantMessage(
            text=self.text, tool_calls=self.tool_calls, provider_state=self.provider_state
        )


# --------------------------------------------------------------------------- errors


class LLMError(Exception):
    """A failed LLM call. `retryable` says whether trying again can help."""

    retryable: bool = False

    def __init__(
        self, message: str, *, retry_after_seconds: float | None = None, request_id: str | None = None
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds
        self.request_id = request_id


class LLMTimeoutError(LLMError):
    retryable = True


class LLMRateLimitError(LLMError):
    retryable = True


class LLMUnavailableError(LLMError):
    """Network failure, overload or a 5xx from the provider."""

    retryable = True


class LLMAuthError(LLMError):
    """Missing or rejected credentials: a configuration problem, not transient."""


class LLMRequestError(LLMError):
    """The provider rejected the request itself (400/404/413/422): a bug, not transient."""


# --------------------------------------------------------------------------- protocol


class LLMClient(Protocol):
    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Run one model call. Raises LLMError on failure."""
        ...

    async def aclose(self) -> None:
        """Release network resources (connection pools)."""
        ...

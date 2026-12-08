"""LLMClient for Anthropic's Claude, through the official `anthropic` SDK (Messages API).

Request shape, and why:
  * `thinking: adaptive` + `output_config.effort`: thinking is always on for Claude
    Opus 5.5; effort is the dial for latency and cost. Sent explicitly so behaviour
    does not depend on a model's default.
  * `tool_choice: auto`, or `none` on the loop's final step. Forced tool use ("any" /
    "tool") is rejected by Opus 5.5, so the prompt steers instead.
  * `output_config.format`: constrained decoding of the final reply to the JSON schema.
    The agent still validates it (lengths, job ids) - the schema cannot express those.
  * Prompt caching: an explicit breakpoint after the static system block (tools +
    instructions, shared by every user) and automatic caching of the conversation tail
    (each step of a turn re-reads the previous step's prefix).
  * Refusal fallbacks (beta `server-side-fallback-2026-07-01`, `fallbacks: "default"`):
    if a safety classifier declines, the API re-runs the request on Anthropic's
    recommended fallback model inside the same call. Off with LLM_REFUSAL_FALLBACKS=false.
  * SDK retries are off (`max_retries=0`); `RetryingLLMClient` is the single retry layer.

Assistant content is replayed verbatim within a turn (`provider_state`): thinking blocks
must come back unmodified while a tool loop is in progress.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from typing import Any, Final

import anthropic
from anthropic.types.beta import BetaMessage, BetaTextBlock, BetaToolUseBlock

from jobpilot.config import Settings
from jobpilot.llm.llm_client import (
    AssistantMessage,
    ChatMessage,
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    LLMRequest,
    LLMRequestError,
    LLMResponse,
    LLMTimeoutError,
    LLMUnavailableError,
    StopReason,
    TokenUsage,
    ToolCallRequest,
    ToolResultsMessage,
    UserMessage,
)

logger = logging.getLogger(__name__)

FALLBACK_BETA: Final = "server-side-fallback-2026-07-01"

_STOP_REASONS: Final[dict[str, StopReason]] = {
    "end_turn": StopReason.END_TURN,
    "stop_sequence": StopReason.END_TURN,
    "tool_use": StopReason.TOOL_USE,
    "max_tokens": StopReason.MAX_TOKENS,
    "model_context_window_exceeded": StopReason.MAX_TOKENS,
    "refusal": StopReason.REFUSAL,
}


class AnthropicLLMClient:
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        *,
        model: str,
        effort: str,
        max_tokens: int,
        timeout_seconds: float,
        structured_output: bool,
        refusal_fallbacks: bool,
    ) -> None:
        self._client = client
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._structured_output = structured_output
        self._refusal_fallbacks = refusal_fallbacks

    @classmethod
    def from_settings(cls, settings: Settings) -> AnthropicLLMClient:
        api_key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
        try:
            client = anthropic.AsyncAnthropic(
                api_key=api_key, max_retries=0, timeout=settings.llm_timeout_seconds
            )
        except anthropic.AnthropicError as exc:  # e.g. a broken `ant auth login` profile
            raise LLMAuthError(f"Claude API credentials could not be loaded: {exc}") from exc
        # Fail at start-up, not on the first chat: without credentials the SDK raises a
        # plain TypeError while building the first request.
        if not (client.api_key or client.auth_token or client.credentials):
            raise LLMAuthError(
                "No Claude API credentials found. Run `ant auth login`, or set ANTHROPIC_API_KEY "
                "(in the environment or .env). To run without a key, set LLM_PROVIDER=offline."
            )
        return cls(
            client,
            model=settings.anthropic_model,
            effort=settings.llm_effort,
            max_tokens=settings.llm_max_tokens,
            timeout_seconds=settings.llm_timeout_seconds,
            structured_output=settings.llm_structured_output,
            refusal_fallbacks=settings.llm_refusal_fallbacks,
        )

    async def complete(self, request: LLMRequest) -> LLMResponse:
        params = self.build_params(request)
        started = time.perf_counter()
        try:
            message = await self._client.beta.messages.create(**params)
        except anthropic.AnthropicError as exc:
            raise translate_error(exc) from exc
        response = parse_message(message)
        logger.info(
            "llm call finished",
            extra={
                "provider": "anthropic",
                "model": response.model,
                "stop_reason": response.stop_reason.value,
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "cache_read_tokens": response.usage.cache_read_tokens,
                "cache_write_tokens": response.usage.cache_write_tokens,
                "fallback_used": response.fallback_used,
                "llm_request_id": response.request_id,
            },
        )
        return response

    async def aclose(self) -> None:
        await self._client.close()

    def build_params(self, request: LLMRequest) -> dict[str, Any]:
        """The exact keyword arguments for `beta.messages.create` (pure: no I/O)."""
        output_config: dict[str, Any] = {"effort": self._effort}
        if self._structured_output and request.response_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.response_schema}

        params: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": [
                {"type": "text", "text": request.system.static, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": request.system.dynamic},
            ],
            "messages": to_api_messages(request.messages),
            "thinking": {"type": "adaptive"},
            "output_config": output_config,
            "cache_control": {"type": "ephemeral"},  # automatic breakpoint on the conversation tail
            "timeout": self._timeout_seconds,
        }
        if request.tools:
            params["tools"] = [
                {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema}
                for tool in request.tools
            ]
            params["tool_choice"] = {"type": "auto" if request.allow_tools else "none"}
        if self._refusal_fallbacks:
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"
        return params


# --------------------------------------------------------------------------- translation


def to_api_messages(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    """Neutral messages -> Messages API turns. Consecutive same-role turns are merged
    (e.g. a repair instruction right after tool results)."""
    api_messages: list[dict[str, Any]] = []
    for message in messages:
        role, content = _to_api_content(message)
        if api_messages and api_messages[-1]["role"] == role:
            api_messages[-1]["content"].extend(content)
        else:
            api_messages.append({"role": role, "content": content})
    return api_messages


def _to_api_content(message: ChatMessage) -> tuple[str, list[Any]]:
    if isinstance(message, UserMessage):
        return "user", [{"type": "text", "text": message.text}]
    if isinstance(message, ToolResultsMessage):
        blocks: list[Any] = [
            {
                "type": "tool_result",
                "tool_use_id": result.call_id,
                "content": json.dumps(result.content, ensure_ascii=False, separators=(",", ":")),
                "is_error": result.is_error,
            }
            for result in message.results
        ]
        if message.note:
            # A text block after the tool results (never edited or removed later), so the
            # prefix of earlier requests stays byte-identical.
            blocks.append({"type": "text", "text": message.note})
        return "user", blocks
    return "assistant", _assistant_content(message)


def _assistant_content(message: AssistantMessage) -> list[Any]:
    if message.provider_state is not None:
        if not isinstance(message.provider_state, list):
            raise TypeError("Anthropic provider_state must be the response's content list")
        return list(message.provider_state)  # verbatim: thinking blocks must not be altered
    blocks: list[Any] = []
    if message.text:
        blocks.append({"type": "text", "text": message.text})
    blocks.extend(
        {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
        for call in message.tool_calls
    )
    if not blocks:
        raise ValueError("an assistant message needs text or tool calls")
    return blocks


def parse_message(message: BetaMessage) -> LLMResponse:
    text = "".join(block.text for block in message.content if isinstance(block, BetaTextBlock))
    tool_calls = tuple(
        ToolCallRequest(
            id=block.id, name=block.name, arguments=dict(block.input) if isinstance(block.input, dict) else {}
        )
        for block in message.content
        if isinstance(block, BetaToolUseBlock)
    )
    usage = message.usage
    fallback_used = any(
        getattr(entry, "type", None) == "fallback_message" for entry in usage.iterations or []
    )
    stop_details = getattr(message, "stop_details", None)
    return LLMResponse(
        text=text,
        tool_calls=tool_calls,
        stop_reason=_STOP_REASONS.get(message.stop_reason or "", StopReason.OTHER),
        usage=TokenUsage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_input_tokens or 0,
            cache_write_tokens=usage.cache_creation_input_tokens or 0,
        ),
        model=message.model,
        provider_state=list(message.content),
        # Set by the SDK on responses it received over HTTP; absent on messages built
        # any other way (tests, replays), so read it defensively.
        request_id=getattr(message, "_request_id", None),
        fallback_used=fallback_used,
        refusal_category=getattr(stop_details, "category", None),
    )


def translate_error(exc: anthropic.AnthropicError) -> LLMError:
    """Map SDK exceptions onto the neutral hierarchy; `retryable` is decided here, once."""
    request_id = getattr(exc, "request_id", None)
    if isinstance(exc, anthropic.APITimeoutError):  # subclass of APIConnectionError: check first
        return LLMTimeoutError("Claude API request timed out", request_id=request_id)
    if isinstance(exc, anthropic.APIConnectionError):
        return LLMUnavailableError("could not reach the Claude API", request_id=request_id)
    if isinstance(exc, anthropic.CredentialsError):
        return LLMAuthError(f"no usable Claude API credentials: {exc}")
    if isinstance(exc, anthropic.APIStatusError):
        status = exc.status_code
        retry_after = _retry_after_seconds(exc)
        detail = f"Claude API returned {status}: {exc.message}"
        if status == 429:
            return LLMRateLimitError(detail, retry_after_seconds=retry_after, request_id=request_id)
        if status in (401, 403):
            return LLMAuthError(detail, request_id=request_id)
        if status in (408, 504):
            return LLMTimeoutError(detail, retry_after_seconds=retry_after, request_id=request_id)
        if status == 409 or status >= 500:  # 529 = overloaded
            return LLMUnavailableError(detail, retry_after_seconds=retry_after, request_id=request_id)
        return LLMRequestError(detail, request_id=request_id)
    return LLMError(f"Claude API call failed: {exc}", request_id=request_id)


def _retry_after_seconds(exc: anthropic.APIStatusError) -> float | None:
    value = exc.response.headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:  # the HTTP-date form; rare for this API, so ignore it
        return None

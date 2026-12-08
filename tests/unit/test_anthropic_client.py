"""The Claude adapter, without network: request shape, message translation, error mapping."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import anthropic
import httpx2
import pytest
from anthropic.types.beta import BetaMessage

from jobpilot.agent.output import REPLY_JSON_SCHEMA
from jobpilot.agent.tools import build_tool_registry
from jobpilot.config import Settings
from jobpilot.llm.anthropic_client import (
    FALLBACK_BETA,
    AnthropicLLMClient,
    parse_message,
    to_api_messages,
    translate_error,
)
from jobpilot.llm.llm_client import (
    AssistantMessage,
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    LLMRequest,
    LLMRequestError,
    LLMTimeoutError,
    LLMUnavailableError,
    StopReason,
    SystemPrompt,
    ToolCallRequest,
    ToolResult,
    ToolResultsMessage,
    UserMessage,
)

TOOLS = tuple(build_tool_registry().definitions())
API_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.fixture
async def sdk() -> AsyncIterator[anthropic.AsyncAnthropic]:
    """A real SDK client. Nothing here sends a request; the key is a placeholder."""
    client = anthropic.AsyncAnthropic(api_key="placeholder-not-a-key", max_retries=0)
    yield client
    await client.close()


def claude(
    sdk: anthropic.AsyncAnthropic, *, structured: bool = True, fallbacks: bool = True
) -> AnthropicLLMClient:
    return AnthropicLLMClient(
        sdk,
        model="claude-opus-5-5",
        effort="low",
        max_tokens=16000,
        timeout_seconds=60,
        structured_output=structured,
        refusal_fallbacks=fallbacks,
    )


def request(*, allow_tools: bool = True) -> LLMRequest:
    return LLMRequest(
        system=SystemPrompt("static part", "dynamic part"),
        messages=(UserMessage("find python jobs"),),
        tools=TOOLS,
        allow_tools=allow_tools,
        response_schema=REPLY_JSON_SCHEMA,
    )


async def test_request_shape(sdk: anthropic.AsyncAnthropic) -> None:
    params = claude(sdk).build_params(request())

    assert params["model"] == "claude-opus-5-5"
    # Cache breakpoint after the static block: it is shared by every user and turn.
    assert params["system"] == [
        {"type": "text", "text": "static part", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "dynamic part"},
    ]
    assert params["cache_control"] == {"type": "ephemeral"}  # and on the growing conversation
    assert params["thinking"] == {"type": "adaptive"}
    assert params["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": REPLY_JSON_SCHEMA},
    }
    assert [tool["name"] for tool in params["tools"]] == [tool.name for tool in TOOLS]
    assert params["tool_choice"] == {"type": "auto"}
    assert params["betas"] == [FALLBACK_BETA]
    assert params["fallbacks"] == "default"


async def test_final_step_switches_tools_off_but_keeps_their_definitions(
    sdk: anthropic.AsyncAnthropic,
) -> None:
    params = claude(sdk).build_params(request(allow_tools=False))

    assert params["tool_choice"] == {"type": "none"}
    # Removing the tools would change the cached prefix; tool_choice only affects the tail.
    assert len(params["tools"]) == len(TOOLS)


async def test_structured_output_and_fallbacks_can_be_switched_off(sdk: anthropic.AsyncAnthropic) -> None:
    params = claude(sdk, structured=False, fallbacks=False).build_params(request())

    assert params["output_config"] == {"effort": "low"}
    assert "betas" not in params
    assert "fallbacks" not in params


def test_messages_translate_into_alternating_turns() -> None:
    provider_blocks = [
        {"type": "thinking", "thinking": "Search first.", "signature": "sig"},
        {"type": "tool_use", "id": "toolu_1", "name": "search_jobs", "input": {"query": "python"}},
    ]
    messages = (
        UserMessage("find python jobs"),
        AssistantMessage(
            tool_calls=(ToolCallRequest("toolu_1", "search_jobs", {"query": "python"}),),
            provider_state=provider_blocks,
        ),
        ToolResultsMessage(results=(ToolResult("toolu_1", {"total": 0}, is_error=False),), note="Last step."),
        UserMessage("Application note: reply with JSON."),
    )

    api_messages = to_api_messages(messages)

    assert [message["role"] for message in api_messages] == ["user", "assistant", "user"]
    assert api_messages[1]["content"] == provider_blocks  # thinking replayed verbatim
    # Tool results, the note and the repair instruction merge into one user turn.
    assert api_messages[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"total":0}', "is_error": False},
        {"type": "text", "text": "Last step."},
        {"type": "text", "text": "Application note: reply with JSON."},
    ]


def test_responses_are_parsed_into_the_neutral_shape() -> None:
    message = BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [
                {"type": "thinking", "thinking": "Search first.", "signature": "sig"},
                {"type": "text", "text": "Searching."},
                {"type": "tool_use", "id": "toolu_1", "name": "search_jobs", "input": {"query": "python"}},
            ],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_input_tokens": 7,
                "cache_creation_input_tokens": 3,
                "iterations": [
                    {
                        "type": "fallback_message",
                        "model": "claude-fallback",
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    }
                ],
            },
        }
    )

    response = parse_message(message)

    assert response.text == "Searching."
    assert response.tool_calls == (ToolCallRequest("toolu_1", "search_jobs", {"query": "python"}),)
    assert response.stop_reason is StopReason.TOOL_USE
    assert (response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (7, 3)
    assert response.fallback_used
    assert response.provider_state == message.content  # replayed as is in the next request
    assert response.request_id is None  # only set on responses received over HTTP


def _status_error(
    error_class: type[anthropic.APIStatusError], status: int, headers: dict[str, str] | None = None
) -> anthropic.APIStatusError:
    response = httpx2.Response(status, headers=headers, request=API_REQUEST)
    return error_class(f"HTTP {status}", response=response, body=None)


@pytest.mark.parametrize(
    ("make_error", "expected_type", "retry_after"),
    [
        (lambda: _status_error(anthropic.RateLimitError, 429, {"retry-after": "3"}), LLMRateLimitError, 3.0),
        (lambda: _status_error(anthropic.InternalServerError, 529), LLMUnavailableError, None),
        (lambda: anthropic.APITimeoutError(request=API_REQUEST), LLMTimeoutError, None),
        (lambda: anthropic.APIConnectionError(request=API_REQUEST), LLMUnavailableError, None),
        (lambda: _status_error(anthropic.AuthenticationError, 401), LLMAuthError, None),
        (lambda: _status_error(anthropic.BadRequestError, 400), LLMRequestError, None),
    ],
    ids=["429", "529-overloaded", "timeout", "connection", "401", "400"],
)
def test_sdk_errors_map_onto_the_neutral_hierarchy(
    make_error: Callable[[], anthropic.AnthropicError],
    expected_type: type[LLMError],
    retry_after: float | None,
) -> None:
    error = translate_error(make_error())

    assert type(error) is expected_type
    assert error.retry_after_seconds == retry_after
    # Retryable: rate limits, timeouts, overload. Not: bad credentials, bad requests.
    assert error.retryable is (expected_type in (LLMRateLimitError, LLMTimeoutError, LLMUnavailableError))


def test_start_up_without_credentials_fails_fast(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in [name for name in os.environ if name.startswith("ANTHROPIC_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path))  # an empty dir: no `ant auth login` profile

    with pytest.raises(LLMAuthError, match="credentials"):
        AnthropicLLMClient.from_settings(Settings(_env_file=None))

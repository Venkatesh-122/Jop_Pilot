"""A scripted LLMClient for tests: the agent loop runs end to end with no network.

Each call to `complete` records the request and returns the next scripted item:
an LLMResponse, an LLMError to raise, or a function that builds the response from the
request (for replies that depend on tool results).

    llm = FakeLLMClient([
        tool_calls(("search_jobs", {"query": "python"})),
        json_reply("Here are two jobs.", job_ids=[12, 40]),
    ])
"""

from __future__ import annotations

import itertools
import json
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from jobpilot.llm.llm_client import (
    LLMError,
    LLMRequest,
    LLMResponse,
    StopReason,
    TokenUsage,
    ToolCallRequest,
)

ScriptItem = LLMResponse | LLMError | Callable[[LLMRequest], LLMResponse]

_call_ids = itertools.count(1)


class ScriptExhaustedError(AssertionError):
    """The code under test made more LLM calls than the test scripted."""


class FakeLLMClient:
    def __init__(self, script: Iterable[ScriptItem]) -> None:
        self._script: deque[ScriptItem] = deque(script)
        self.requests: list[LLMRequest] = []
        self.closed = False

    @property
    def remaining(self) -> int:
        return len(self._script)

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._script:
            raise ScriptExhaustedError(f"no scripted response left for LLM call #{len(self.requests)}")
        item = self._script.popleft()
        if isinstance(item, LLMError):
            raise item
        if isinstance(item, LLMResponse):
            return item
        return item(request)

    async def aclose(self) -> None:
        self.closed = True


def tool_calls(*calls: tuple[str, dict[str, Any]], text: str = "") -> LLMResponse:
    """A response asking for one or more tool calls, each with a fresh unique id."""
    return LLMResponse(
        text=text,
        tool_calls=tuple(
            ToolCallRequest(id=f"fake_call_{next(_call_ids)}", name=name, arguments=arguments)
            for name, arguments in calls
        ),
        stop_reason=StopReason.TOOL_USE,
        usage=TokenUsage(input_tokens=100, output_tokens=20),
        model="fake",
    )


def text_reply(text: str, *, stop_reason: StopReason = StopReason.END_TURN) -> LLMResponse:
    """A final response with arbitrary text (valid JSON or not)."""
    return LLMResponse(
        text=text, tool_calls=(), stop_reason=stop_reason, usage=TokenUsage(100, 20), model="fake"
    )


def json_reply(
    message: str, job_ids: Sequence[int] = (), follow_up_question: str | None = None
) -> LLMResponse:
    """A final response in the agent's reply format."""
    payload = {"message": message, "job_ids": list(job_ids), "follow_up_question": follow_up_question}
    return text_reply(json.dumps(payload))


def refusal() -> LLMResponse:
    return LLMResponse(
        text="", tool_calls=(), stop_reason=StopReason.REFUSAL, model="fake", refusal_category="cyber"
    )

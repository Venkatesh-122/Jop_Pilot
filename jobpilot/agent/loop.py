"""The agent loop: call the model, run the tools it asks for, feed results back, repeat.

Rules, all enforced here and independent of the provider:
  * At most `max_steps` LLM calls per turn (default 6), the repair call included. The
    call before the last is told the next one is final, and the last call has tools
    switched off, so a turn always ends in a reply rather than a dangling tool call.
  * Tool calls in one response run sequentially: they share one database session,
    which must not be used concurrently, and order can matter (save, then list).
  * A tool whose arguments fail validation gets the error back and may retry once.
    After a second invalid call it is blocked for the rest of the turn.
  * The final reply is checked by `check_reply`. If it fails, the model gets one repair
    instruction. If the repair also fails, the turn ends with a safe fixed reply
    (or, when the only problem is unknown job ids, with those ids removed).
  * A policy refusal ends the turn immediately with a fixed reply; tools requested in a
    refused response are never run.

The loop does no I/O of its own besides the LLM call: tools run through a `ToolExecutor`,
which also records each call. That keeps the loop testable with a fake LLM and an
in-memory executor, without a database or network.
"""

from __future__ import annotations

import dataclasses
import logging
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final, Protocol

from jobpilot.agent.output import (
    INVALID_OUTPUT_REPLY,
    REFUSED_REPLY,
    REPLY_JSON_SCHEMA,
    STEP_LIMIT_REPLY,
    AgentReply,
    ReplyCheck,
    check_reply,
    repair_instruction,
    without_unknown_ids,
)
from jobpilot.agent.prompts import FINAL_STEP_NOTE
from jobpilot.agent.tool_registry import ToolOutcome, error_payload
from jobpilot.enums import ToolCallStatus
from jobpilot.llm.llm_client import (
    AssistantMessage,
    ChatMessage,
    LLMClient,
    LLMRequest,
    LLMResponse,
    StopReason,
    SystemPrompt,
    TokenUsage,
    ToolCallRequest,
    ToolDefinition,
    ToolResult,
    ToolResultsMessage,
    UserMessage,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_STEPS: Final = 6
MAX_INVALID_CALLS_PER_TOOL: Final = 2  # the first attempt plus one retry


class TurnOutcome(StrEnum):
    ANSWERED = "answered"  # valid reply first time
    REPAIRED = "repaired"  # valid after one repair round
    SANITIZED = "sanitized"  # repair left unknown job ids; they were removed
    INVALID_OUTPUT = "invalid_output"  # no usable reply; fixed apology returned
    STEP_LIMIT = "step_limit"  # ran out of steps
    REFUSED = "refused"  # policy refusal


class ToolExecutor(Protocol):
    async def execute(self, call: ToolCallRequest) -> ToolOutcome:
        """Run one tool call. Never raises for a tool-level problem."""
        ...

    async def record(self, step: int, call: ToolCallRequest, outcome: ToolOutcome) -> None:
        """Persist the call and its outcome (also for calls the loop refused to run)."""
        ...


@dataclass(frozen=True)
class LoopResult:
    reply: AgentReply
    outcome: TurnOutcome
    steps: int  # LLM calls made
    tool_calls: int
    usage: TokenUsage
    fallback_used: bool  # some call was answered by a fallback model after a refusal


@dataclass
class _TurnState:
    messages: list[ChatMessage]
    known_job_ids: set[int]
    invalid_calls: Counter[str] = field(default_factory=Counter)
    usage: TokenUsage = field(default_factory=TokenUsage)
    tool_calls: int = 0
    repair_used: bool = False
    fallback_used: bool = False


class AgentLoop:
    def __init__(
        self, llm: LLMClient, tools: Sequence[ToolDefinition], *, max_steps: int = DEFAULT_MAX_STEPS
    ) -> None:
        if max_steps < 2:
            raise ValueError("max_steps must allow at least one tool step and one reply")
        self._llm = llm
        self._tools = tuple(tools)
        self._max_steps = max_steps

    async def run(
        self,
        *,
        system: SystemPrompt,
        history: Sequence[ChatMessage],
        user_text: str,
        executor: ToolExecutor,
        known_job_ids: Collection[int] = (),
    ) -> LoopResult:
        state = _TurnState(messages=[*history, UserMessage(text=user_text)], known_job_ids=set(known_job_ids))

        def finish(reply: AgentReply, outcome: TurnOutcome, steps: int) -> LoopResult:
            return LoopResult(
                reply=reply,
                outcome=outcome,
                steps=steps,
                tool_calls=state.tool_calls,
                usage=state.usage,
                fallback_used=state.fallback_used,
            )

        for step in range(1, self._max_steps + 1):
            final_step = step == self._max_steps
            response = await self._llm.complete(
                LLMRequest(
                    system=system,
                    messages=tuple(state.messages),
                    tools=self._tools,
                    allow_tools=not final_step,
                    response_schema=REPLY_JSON_SCHEMA,
                )
            )
            state.usage += response.usage
            state.fallback_used |= response.fallback_used

            if response.stop_reason is StopReason.REFUSAL:
                logger.warning("model refused", extra={"step": step, "category": response.refusal_category})
                return finish(REFUSED_REPLY, TurnOutcome.REFUSED, step)

            if response.tool_calls and response.stop_reason is not StopReason.MAX_TOKENS:
                if final_step:
                    # Only reachable if a provider ignores allow_tools=False. Never run tools
                    # whose results the model would not get to see.
                    return finish(STEP_LIMIT_REPLY, TurnOutcome.STEP_LIMIT, step)
                results = [await self._run_tool(call, step, executor, state) for call in response.tool_calls]
                note = FINAL_STEP_NOTE if step + 1 == self._max_steps else None
                state.messages.append(response.to_message())
                state.messages.append(ToolResultsMessage(results=tuple(results), note=note))
                continue

            check = check_reply(response.text, state.known_job_ids)
            if check.ok and check.reply is not None:
                outcome = TurnOutcome.REPAIRED if state.repair_used else TurnOutcome.ANSWERED
                return finish(check.reply, outcome, step)
            if state.repair_used or final_step:
                reply, outcome = _salvage(check)
                logger.warning("unusable final reply", extra={"step": step, "problems": list(check.problems)})
                return finish(reply, outcome, step)

            state.repair_used = True
            problems = check.problems
            if response.stop_reason is StopReason.MAX_TOKENS:
                problems = ("the reply was cut off by the length limit; keep it shorter", *problems)
            state.messages.extend(_replayable(response))
            state.messages.append(UserMessage(text=repair_instruction(problems)))

        raise AssertionError("unreachable: the final step always returns")  # pragma: no cover

    async def _run_tool(
        self, call: ToolCallRequest, step: int, executor: ToolExecutor, state: _TurnState
    ) -> ToolResult:
        if state.invalid_calls[call.name] >= MAX_INVALID_CALLS_PER_TOOL:
            outcome = ToolOutcome(
                status=ToolCallStatus.INVALID_ARGUMENTS,
                content=error_payload(
                    "retry_limit_reached",
                    f"{call.name} was called with invalid arguments twice in this turn, so it is "
                    "disabled until the user's next message. Tell the user what you could not do.",
                ),
                latency_ms=0,
            )
        else:
            outcome = await executor.execute(call)
            if outcome.status is ToolCallStatus.INVALID_ARGUMENTS:
                state.invalid_calls[call.name] += 1
                if state.invalid_calls[call.name] >= MAX_INVALID_CALLS_PER_TOOL:
                    outcome = _mark_last_attempt(outcome, call.name)
        await executor.record(step, call, outcome)
        state.tool_calls += 1
        state.known_job_ids.update(outcome.job_ids)
        return ToolResult(
            call_id=call.id, content=outcome.content, is_error=outcome.status is not ToolCallStatus.SUCCESS
        )


def _mark_last_attempt(outcome: ToolOutcome, tool_name: str) -> ToolOutcome:
    error = dict(outcome.content.get("error", {}))
    error["message"] = (
        f"{error.get('message', '')} This was your retry: do not call {tool_name} again in this turn; "
        "tell the user what you could not do."
    ).strip()
    return dataclasses.replace(outcome, content={**outcome.content, "error": error})


def _replayable(response: LLMResponse) -> list[ChatMessage]:
    """The rejected reply, as history for the repair request.

    Normally replayed verbatim. A reply with no text is not replayed at all (the repair
    instruction then simply follows the previous user turn). A reply cut off at
    max_tokens may end in a half-written tool call, which must not be replayed without a
    result, so only its text is kept.
    """
    if not response.text.strip():
        return []
    if response.stop_reason is StopReason.MAX_TOKENS:
        return [AssistantMessage(text=response.text)]
    return [response.to_message()]


def _salvage(check: ReplyCheck) -> tuple[AgentReply, TurnOutcome]:
    """After the repair attempt: keep a reply whose only fault is unknown job ids (drop
    them - the message text itself is fine); otherwise fall back to a fixed reply."""
    if check.reply is not None and check.unknown_job_ids and len(check.problems) == 1:
        return without_unknown_ids(check.reply, check.unknown_job_ids), TurnOutcome.SANITIZED
    return INVALID_OUTPUT_REPLY, TurnOutcome.INVALID_OUTPUT

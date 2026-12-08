"""The agent loop, driven by the scripted FakeLLMClient: no network, no database.

Tools run through an in-memory executor, so each test states exactly what every tool
call returns, and can check what the loop sent back to the model afterwards.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Collection, Mapping, Sequence

import pytest

from jobpilot.agent.loop import AgentLoop, LoopResult, TurnOutcome
from jobpilot.agent.output import INVALID_OUTPUT_REPLY, REFUSED_REPLY, STEP_LIMIT_REPLY
from jobpilot.agent.prompts import FINAL_STEP_NOTE
from jobpilot.agent.tool_registry import ToolOutcome, error_payload
from jobpilot.agent.tools import build_tool_registry
from jobpilot.enums import ToolCallStatus
from jobpilot.llm.fake_client import FakeLLMClient, json_reply, text_reply, tool_calls
from jobpilot.llm.llm_client import (
    AssistantMessage,
    ChatMessage,
    StopReason,
    SystemPrompt,
    ToolCallRequest,
    ToolResultsMessage,
    UserMessage,
)

SYSTEM = SystemPrompt(static="static instructions", dynamic="profile")
TOOLS = build_tool_registry().definitions()

ToolFunction = Callable[[ToolCallRequest], ToolOutcome]


class InMemoryExecutor:
    """Runs each tool as a plain function and remembers every call."""

    def __init__(self, tools: Mapping[str, ToolFunction] | None = None) -> None:
        self._tools = dict(tools or {})
        self.executed: list[ToolCallRequest] = []
        self.recorded: list[tuple[int, str, ToolCallStatus]] = []

    async def execute(self, call: ToolCallRequest) -> ToolOutcome:
        self.executed.append(call)
        return self._tools[call.name](call)

    async def record(self, step: int, call: ToolCallRequest, outcome: ToolOutcome) -> None:
        self.recorded.append((step, call.name, outcome.status))


def finds(*job_ids: int) -> ToolFunction:
    """A search tool that always returns these jobs."""

    def run(call: ToolCallRequest) -> ToolOutcome:
        content = {"jobs": [{"id": job_id} for job_id in job_ids]}
        return ToolOutcome(ToolCallStatus.SUCCESS, content, latency_ms=1, job_ids=job_ids)

    return run


def rejects_arguments(call: ToolCallRequest) -> ToolOutcome:
    payload = error_payload("invalid_arguments", "limit: must be at most 10.")
    return ToolOutcome(ToolCallStatus.INVALID_ARGUMENTS, payload, latency_ms=0)


async def run_turn(
    llm: FakeLLMClient,
    executor: InMemoryExecutor,
    *,
    history: Sequence[ChatMessage] = (),
    known_job_ids: Collection[int] = (),
) -> LoopResult:
    loop = AgentLoop(llm, TOOLS, max_steps=6)
    return await loop.run(
        system=SYSTEM,
        history=history,
        user_text="find python jobs",
        executor=executor,
        known_job_ids=known_job_ids,
    )


def tool_results_sent(llm: FakeLLMClient, call_index: int) -> ToolResultsMessage:
    """The tool results at the end of the `call_index`-th LLM request."""
    message = llm.requests[call_index].messages[-1]
    assert isinstance(message, ToolResultsMessage)
    return message


# --------------------------------------------------------------------------- the normal path


async def test_tool_results_are_fed_back_and_the_reply_returned() -> None:
    llm = FakeLLMClient(
        [tool_calls(("search_jobs", {"query": "python"})), json_reply("One match.", job_ids=[12])]
    )
    executor = InMemoryExecutor({"search_jobs": finds(12)})

    result = await run_turn(llm, executor)

    assert result.outcome is TurnOutcome.ANSWERED
    assert result.reply.job_ids == [12]
    assert (result.steps, result.tool_calls) == (2, 1)
    assert result.usage.input_tokens == 200  # summed over both calls
    results = tool_results_sent(llm, 1).results
    assert results[0].call_id == executor.executed[0].id  # paired with the model's call id
    assert results[0].content == {"jobs": [{"id": 12}]}
    assert executor.recorded == [(1, "search_jobs", ToolCallStatus.SUCCESS)]


async def test_tool_calls_from_one_response_run_in_order() -> None:
    def saved(call: ToolCallRequest) -> ToolOutcome:
        return ToolOutcome(ToolCallStatus.SUCCESS, {"saved": call.arguments["job_id"]}, latency_ms=1)

    llm = FakeLLMClient(
        [
            tool_calls(("save_job", {"user_id": 1, "job_id": 12}), ("list_saved_jobs", {"user_id": 1})),
            json_reply("Saved."),
        ]
    )
    executor = InMemoryExecutor({"save_job": saved, "list_saved_jobs": finds(12)})

    await run_turn(llm, executor)

    # Sequential, in the model's order: they share one database session, and "save, then list"
    # must see the save.
    assert [call.name for call in executor.executed] == ["save_job", "list_saved_jobs"]
    assert [r.call_id for r in tool_results_sent(llm, 1).results] == [c.id for c in executor.executed]


async def test_cited_job_ids_may_come_from_earlier_turns() -> None:
    history: list[ChatMessage] = [
        UserMessage("python jobs"),
        AssistantMessage(
            text=json.dumps({"message": "Two.", "job_ids": [12, 40], "follow_up_question": None})
        ),
    ]
    llm = FakeLLMClient([json_reply("Job 40 is remote.", job_ids=[40])])

    result = await run_turn(llm, InMemoryExecutor(), history=history, known_job_ids={12, 40})

    assert result.outcome is TurnOutcome.ANSWERED
    assert llm.requests[0].messages[:2] == tuple(history)


# --------------------------------------------------------------------------- invalid tool arguments


async def test_invalid_arguments_get_one_retry_then_the_tool_is_blocked() -> None:
    llm = FakeLLMClient(
        [
            tool_calls(("search_jobs", {"limit": 50})),
            tool_calls(("search_jobs", {"limit": 40})),  # the retry, still invalid
            tool_calls(("search_jobs", {"limit": 30})),  # blocked: never reaches the executor
            json_reply("I couldn't run that search."),
        ]
    )
    executor = InMemoryExecutor({"search_jobs": rejects_arguments})

    result = await run_turn(llm, executor)

    assert len(executor.executed) == 2
    assert [status for _, _, status in executor.recorded] == [ToolCallStatus.INVALID_ARGUMENTS] * 3
    assert "This was your retry" in tool_results_sent(llm, 2).results[0].content["error"]["message"]
    blocked = tool_results_sent(llm, 3).results[0]
    assert blocked.is_error
    assert blocked.content["error"]["code"] == "retry_limit_reached"
    assert result.outcome is TurnOutcome.ANSWERED


# --------------------------------------------------------------------------- the step limit


async def test_the_last_step_has_tools_switched_off_and_is_announced() -> None:
    searches = [tool_calls(("search_jobs", {"query": f"attempt {n}"})) for n in range(5)]
    llm = FakeLLMClient([*searches, json_reply("Best I could find.", job_ids=[7])])

    result = await run_turn(llm, InMemoryExecutor({"search_jobs": finds(7)}))

    assert (result.outcome, result.steps) == (TurnOutcome.ANSWERED, 6)
    assert [r.allow_tools for r in llm.requests] == [True, True, True, True, True, False]
    notes = [m.note for m in llm.requests[5].messages if isinstance(m, ToolResultsMessage)]
    assert notes == [None, None, None, None, FINAL_STEP_NOTE]


async def test_a_provider_ignoring_the_tool_switch_cannot_run_tools_on_the_last_step() -> None:
    llm = FakeLLMClient([tool_calls(("search_jobs", {"query": "python"})) for _ in range(6)])
    executor = InMemoryExecutor({"search_jobs": finds(7)})

    result = await run_turn(llm, executor)

    assert result.outcome is TurnOutcome.STEP_LIMIT
    assert result.reply == STEP_LIMIT_REPLY
    assert len(executor.executed) == 5  # the sixth call's tools were never run


def test_a_loop_needs_room_for_a_tool_step_and_a_reply() -> None:
    with pytest.raises(ValueError, match="max_steps"):
        AgentLoop(FakeLLMClient([]), TOOLS, max_steps=1)


# --------------------------------------------------------------------------- the final reply


async def test_an_invalid_reply_is_repaired_once() -> None:
    llm = FakeLLMClient([text_reply("Here are some jobs!"), json_reply("Here are some jobs.")])

    result = await run_turn(llm, InMemoryExecutor())

    assert (result.outcome, result.steps) == (TurnOutcome.REPAIRED, 2)
    rejected, instruction = llm.requests[1].messages[-2:]
    assert rejected == AssistantMessage(text="Here are some jobs!")  # the model sees its own reply
    assert isinstance(instruction, UserMessage)
    assert instruction.text.startswith("Application note")
    assert "not a single JSON object" in instruction.text


async def test_a_failed_repair_ends_with_a_fixed_apology() -> None:
    llm = FakeLLMClient([text_reply("not json"), text_reply("still not json")])

    result = await run_turn(llm, InMemoryExecutor())

    assert (result.outcome, result.reply) == (TurnOutcome.INVALID_OUTPUT, INVALID_OUTPUT_REPLY)
    assert result.steps == 2  # one repair attempt, no more


async def test_invented_job_ids_are_repaired_then_dropped() -> None:
    llm = FakeLLMClient(
        [
            tool_calls(("search_jobs", {"query": "python"})),
            json_reply("Jobs 12 and 99.", job_ids=[12, 99]),
            json_reply("Jobs 12 and 99.", job_ids=[12, 99]),  # the repair keeps the invented id
        ]
    )

    result = await run_turn(llm, InMemoryExecutor({"search_jobs": finds(12)}))

    instruction = llm.requests[2].messages[-1]
    assert isinstance(instruction, UserMessage)
    assert "[99]" in instruction.text
    assert result.outcome is TurnOutcome.SANITIZED
    assert result.reply.job_ids == [12]  # the message text is still shown; the bad id is not


async def test_a_reply_cut_off_at_max_tokens_is_repaired_and_its_tool_calls_dropped() -> None:
    cut_off = dataclasses.replace(
        tool_calls(("search_jobs", {"query": "py"}), text='{"message": "Here are'),
        stop_reason=StopReason.MAX_TOKENS,
    )
    llm = FakeLLMClient([cut_off, json_reply("Here you go.")])
    executor = InMemoryExecutor({"search_jobs": finds(12)})

    result = await run_turn(llm, executor)

    assert result.outcome is TurnOutcome.REPAIRED
    assert executor.executed == []  # a half-written tool call is never run
    replayed, instruction = llm.requests[1].messages[-2:]
    assert replayed == AssistantMessage(text='{"message": "Here are')  # text only, no tool call
    assert isinstance(instruction, UserMessage)
    assert "cut off by the length limit" in instruction.text


async def test_a_refusal_ends_the_turn_and_runs_none_of_its_tools() -> None:
    refused = dataclasses.replace(
        tool_calls(("save_job", {"user_id": 1, "job_id": 12})), stop_reason=StopReason.REFUSAL
    )
    llm = FakeLLMClient([refused])
    executor = InMemoryExecutor({"save_job": finds(12)})

    result = await run_turn(llm, executor)

    assert (result.outcome, result.reply, result.steps) == (TurnOutcome.REFUSED, REFUSED_REPLY, 1)
    assert executor.executed == []

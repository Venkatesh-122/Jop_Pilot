"""A deterministic, network-free LLMClient for demos and local development.

LLM_PROVIDER=offline runs the whole stack (API, agent loop, tools, database) without an
API key. It is deliberately simple and says so in every reply: on a new user message
it calls search_jobs with the user's words, then lists what came back.
"""

from __future__ import annotations

import itertools
import json
from typing import Any, Final

from jobpilot.llm.llm_client import (
    LLMRequest,
    LLMResponse,
    StopReason,
    ToolCallRequest,
    ToolResultsMessage,
    UserMessage,
)

MAX_LISTED_JOBS: Final = 3


class OfflineLLMClient:
    def __init__(self) -> None:
        self._call_ids = itertools.count(1)

    async def complete(self, request: LLMRequest) -> LLMResponse:
        last = request.messages[-1] if request.messages else None
        can_search = request.allow_tools and any(tool.name == "search_jobs" for tool in request.tools)
        if isinstance(last, UserMessage) and can_search:
            call = ToolCallRequest(
                id=f"offline_{next(self._call_ids)}",
                name="search_jobs",
                arguments={"query": last.text[:200], "limit": MAX_LISTED_JOBS},
            )
            return LLMResponse(text="", tool_calls=(call,), stop_reason=StopReason.TOOL_USE, model="offline")
        if isinstance(last, ToolResultsMessage) and last.results:
            return self._reply(_summarise(last.results[0].content))
        return self._reply(("Offline mode: I can only run a keyword search. Try describing a role.", []))

    async def aclose(self) -> None:
        return None

    @staticmethod
    def _reply(content: tuple[str, list[int]]) -> LLMResponse:
        message, job_ids = content
        payload = {
            "message": message,
            "job_ids": job_ids,
            "follow_up_question": "Want other results? Send another job title or skill." if job_ids else None,
        }
        return LLMResponse(
            text=json.dumps(payload), tool_calls=(), stop_reason=StopReason.END_TURN, model="offline"
        )


def _summarise(result: dict[str, Any]) -> tuple[str, list[int]]:
    if "error" in result:
        return f"Offline mode: the search failed ({result['error'].get('message', 'unknown error')}).", []
    jobs: list[dict[str, Any]] = result.get("jobs", [])
    if not jobs:
        return "Offline mode: no jobs matched those words.", []
    lines = [f"Offline mode (no LLM): {result.get('total', len(jobs))} jobs matched. Top results:"]
    for job in jobs[:MAX_LISTED_JOBS]:
        place = job.get("location_city") or job.get("work_mode", "")
        lines.append(f"- {job['title']} at {job['company']} ({place})")
    return "\n".join(lines), [int(job["id"]) for job in jobs[:MAX_LISTED_JOBS]]

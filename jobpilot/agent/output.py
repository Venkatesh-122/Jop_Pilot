"""The agent's final reply: its schema, parsing, validation and the repair prompt.

Every turn ends in {"message": str, "job_ids": [int], "follow_up_question": str | null}.
Two layers guard it:
  1. Providers that support constrained decoding get `REPLY_JSON_SCHEMA`, so the JSON
     is well-formed by construction (Anthropic: `output_config.format`).
  2. `check_reply` validates it here regardless of provider: field lengths the schema
     language cannot express, and that every job id came from a tool result. The model
     can only cite jobs it has actually seen; this is what stops invented ids.
If the check fails, the loop asks the model once to repair its reply.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Annotated, Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

MAX_MESSAGE_LENGTH: Final = 4000
MAX_FOLLOW_UP_LENGTH: Final = 300
MAX_JOB_IDS: Final = 20

# What providers enforce. Only keywords that constrained decoding supports: no length or
# numeric bounds (those are checked by AgentReply below).
REPLY_JSON_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "message": {"type": "string", "description": "The reply the user reads."},
        "job_ids": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "Ids of the jobs the message mentions, in order.",
        },
        "follow_up_question": {
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "description": "One short question to move the search forward, or null.",
        },
    },
    "required": ["message", "job_ids", "follow_up_question"],
    "additionalProperties": False,
}


class AgentReply(BaseModel):
    """The validated reply. Unknown extra keys are ignored: we re-serialise this model,
    so they never reach the client, and rejecting them would waste a repair call."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)
    job_ids: list[Annotated[int, Field(ge=1)]] = Field(default_factory=list, max_length=MAX_JOB_IDS)
    follow_up_question: str | None = Field(default=None, max_length=MAX_FOLLOW_UP_LENGTH)

    @field_validator("message", mode="before")
    @classmethod
    def _strip_message(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @field_validator("follow_up_question", mode="before")
    @classmethod
    def _blank_question_is_none(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("job_ids")
    @classmethod
    def _dedupe_in_order(cls, value: list[int]) -> list[int]:
        return list(dict.fromkeys(value))


@dataclass(frozen=True)
class ReplyCheck:
    reply: AgentReply | None  # set when the JSON matched the schema (ids may still be unknown)
    problems: tuple[str, ...]  # empty: the reply can be used as is
    unknown_job_ids: tuple[int, ...] = ()

    @property
    def ok(self) -> bool:
        return self.reply is not None and not self.problems


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def check_reply(text: str, known_job_ids: Collection[int]) -> ReplyCheck:
    data, problem = _extract_json_object(text)
    if problem is not None:
        return ReplyCheck(reply=None, problems=(problem,))
    try:
        reply = AgentReply.model_validate(data)
    except ValidationError as exc:
        problems = tuple(
            f"{'.'.join(str(part) for part in error['loc']) or 'reply'}: {error['msg']}"
            for error in exc.errors()[:5]
        )
        return ReplyCheck(reply=None, problems=problems)
    unknown = tuple(job_id for job_id in reply.job_ids if job_id not in known_job_ids)
    if unknown:
        problem = (
            f"job_ids {list(unknown)} did not appear in any tool result in this conversation. "
            "Use only ids that tools returned, or remove them."
        )
        return ReplyCheck(reply=reply, problems=(problem,), unknown_job_ids=unknown)
    return ReplyCheck(reply=reply, problems=())


def _extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse the reply as a JSON object. Tolerated, because models do it and the content
    is still exact: a surrounding ```json fence, or prose around a single {...} object."""
    stripped = text.strip()
    if not stripped:
        return None, "the reply was empty"
    candidates = [stripped]
    fenced = _FENCE.match(stripped)
    if fenced:
        candidates.append(fenced.group(1))
    start, end = stripped.find("{"), stripped.rfind("}")
    if 0 <= start < end:
        candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data, None
    return None, "the reply was not a single JSON object"


def without_unknown_ids(reply: AgentReply, unknown_job_ids: Collection[int]) -> AgentReply:
    return reply.model_copy(update={"job_ids": [i for i in reply.job_ids if i not in unknown_job_ids]})


def repair_instruction(problems: Collection[str]) -> str:
    listed = "\n".join(f"- {problem}" for problem in problems)
    return (
        "Application note: your last reply could not be shown to the user because:\n"
        f"{listed}\n"
        "Reply again with only the JSON object "
        '{"message": "...", "job_ids": [...], "follow_up_question": "..." or null} '
        "and no text before or after it."
    )


# Fixed replies for turns that cannot end in a valid model reply. They cite no jobs.
INVALID_OUTPUT_REPLY: Final = AgentReply(
    message="Sorry, I couldn't put a proper answer together. Could you rephrase your request?"
)
STEP_LIMIT_REPLY: Final = AgentReply(
    message=(
        "I couldn't finish that within the steps I'm allowed for one message. "
        "Could you narrow it down, for example to one role or one city?"
    )
)
REFUSED_REPLY: Final = AgentReply(
    message=(
        "I can't help with that request. I can search jobs, explain postings, save jobs "
        "to your list and remember your preferences."
    )
)

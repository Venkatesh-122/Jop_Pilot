"""Generic tool machinery: definitions, argument validation, authorisation and execution.

Every tool call goes through `ToolRegistry.execute`, which guarantees that:
  * arguments are validated by the tool's Pydantic model before any code runs, and a
    failure becomes a structured error the model can read and correct;
  * a `user_id` argument must equal the user the conversation belongs to: the model
    picks it, so it is checked, never trusted;
  * each call runs inside a SAVEPOINT, so a failing tool undoes only its own writes and
    the rest of the turn's transaction stays usable;
  * unexpected exceptions are logged with a traceback but reach the model only as a
    generic message, never as internals.
The executor never raises for a tool-level problem: the outcome is data for the agent loop.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final, Generic, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from jobpilot.agent.json_schema import tool_input_schema
from jobpilot.enums import ToolCallStatus
from jobpilot.llm.llm_client import ToolDefinition
from jobpilot.search.search_service import SearchService

logger = logging.getLogger(__name__)

MAX_ERROR_DETAILS: Final = 10


@dataclass(frozen=True)
class ToolContext:
    """What a tool may act on: the authenticated user and the turn's database session."""

    user_id: int
    session: AsyncSession
    search: SearchService


class ToolError(Exception):
    """An expected failure the model should be told about (not found, forbidden, ...)."""

    def __init__(self, code: str, message: str, *, status: ToolCallStatus = ToolCallStatus.ERROR) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


class UserScopedArgs(BaseModel):
    """Base for tools whose arguments name a user. The executor checks the id."""

    user_id: int = Field(ge=1, description="The current user's id, as given in the system prompt.")


@runtime_checkable
class ReferencesJobs(Protocol):
    """A tool result that names jobs. The agent may only cite job ids it was given."""

    def referenced_job_ids(self) -> list[int]: ...


@dataclass(frozen=True)
class ToolOutcome:
    status: ToolCallStatus
    content: dict[str, Any]  # JSON-serialisable payload returned to the model
    latency_ms: int
    job_ids: tuple[int, ...] = ()  # jobs this result showed the model

    @property
    def error_message(self) -> str | None:
        if self.status is ToolCallStatus.SUCCESS:
            return None
        return str(self.content.get("error", {}).get("message", ""))


ArgsT = TypeVar("ArgsT", bound=BaseModel)


@dataclass(frozen=True)
class ToolSpec(Generic[ArgsT]):
    name: str
    description: str
    args_model: type[ArgsT]
    handler: Callable[[ArgsT, ToolContext], Awaitable[BaseModel]]

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name, description=self.description, input_schema=tool_input_schema(self.args_model)
        )


def error_payload(code: str, message: str, details: list[dict[str, str]] | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if details:
        error["details"] = details
    return {"error": error}


def _validation_details(exc: ValidationError) -> list[dict[str, str]]:
    details = []
    for item in exc.errors()[:MAX_ERROR_DETAILS]:
        field = ".".join(str(part) for part in item["loc"]) or "(arguments)"
        details.append({"field": field, "problem": item["msg"].removeprefix("Value error, ")})
    return details


class ToolRegistry:
    """The set of tools offered to the model, and the only way to run one."""

    def __init__(self, specs: Iterable[ToolSpec[Any]]) -> None:
        self._specs: dict[str, ToolSpec[Any]] = {}
        for spec in specs:
            if spec.name in self._specs:
                raise ValueError(f"duplicate tool name {spec.name!r}")
            self._specs[spec.name] = spec
        # Built once: the definitions are identical on every request, which also keeps
        # the prompt prefix byte-stable for provider-side prompt caching.
        self._definitions = [spec.definition() for spec in self._specs.values()]

    @property
    def names(self) -> list[str]:
        return list(self._specs)

    def definitions(self) -> list[ToolDefinition]:
        return list(self._definitions)

    async def execute(self, name: str, arguments: Mapping[str, Any], context: ToolContext) -> ToolOutcome:
        started = time.perf_counter()

        def finish(
            status: ToolCallStatus, content: dict[str, Any], job_ids: tuple[int, ...] = ()
        ) -> ToolOutcome:
            latency_ms = int((time.perf_counter() - started) * 1000)
            logger.info(
                "tool call finished",
                extra={
                    "tool": name,
                    "status": status.value,
                    "latency_ms": latency_ms,
                    "user_id": context.user_id,
                },
            )
            return ToolOutcome(status=status, content=content, latency_ms=latency_ms, job_ids=job_ids)

        spec = self._specs.get(name)
        if spec is None:
            message = f"There is no tool named {name!r}. Available tools: {', '.join(self._specs)}."
            return finish(ToolCallStatus.ERROR, error_payload("unknown_tool", message))

        try:
            args = spec.args_model.model_validate(dict(arguments))
        except ValidationError as exc:
            message = (
                f"The arguments for {name} are invalid. "
                f"Fix the fields listed in details and call {name} again."
            )
            payload = error_payload("invalid_arguments", message, _validation_details(exc))
            return finish(ToolCallStatus.INVALID_ARGUMENTS, payload)

        if isinstance(args, UserScopedArgs) and args.user_id != context.user_id:
            message = (
                f"This conversation belongs to user {context.user_id}; tools can only act on that user. "
                f"Call {name} again with user_id={context.user_id}."
            )
            return finish(ToolCallStatus.INVALID_ARGUMENTS, error_payload("forbidden_user", message))

        try:
            async with context.session.begin_nested():
                result = await spec.handler(args, context)
        except ToolError as exc:
            return finish(exc.status, error_payload(exc.code, exc.message))
        except Exception:
            logger.exception("tool raised an unexpected error", extra={"tool": name})
            message = (
                f"{name} failed because of an internal error. Do not retry it; tell the user it did not work."
            )
            return finish(ToolCallStatus.ERROR, error_payload("internal_error", message))

        job_ids = tuple(result.referenced_job_ids()) if isinstance(result, ReferencesJobs) else ()
        return finish(ToolCallStatus.SUCCESS, result.model_dump(mode="json"), job_ids)

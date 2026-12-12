"""One error format for every failure, and the mapping from exceptions to HTTP status.

    {"error": {"code": "conversation_not_found", "message": "...", "details": [...]},
     "request_id": "3f2a..."}

`code` is stable and machine-readable (clients branch on it); `message` is for people;
`request_id` matches the X-Request-ID header and the server logs. Upstream details (an
LLM provider's error text, stack traces) are logged, never returned.

| Exception                         | Status | code                   |
|-----------------------------------|--------|------------------------|
| request validation                | 422    | validation_error       |
| UserNotFoundError                 | 404    | user_not_found         |
| ConversationNotFoundError         | 404    | conversation_not_found |
| JobNotFoundError                  | 404    | job_not_found          |
| JobClosedError                    | 409    | job_closed             |
| LLMRateLimitError                 | 503    | llm_rate_limited (+ Retry-After) |
| LLMUnavailableError               | 502    | llm_unavailable        |
| LLMTimeoutError                   | 504    | llm_timeout            |
| TurnTimeoutError                  | 504    | turn_timeout           |
| other LLMError (auth, bad request)| 500    | llm_error              |
| anything else                     | 500    | internal_error (in the middleware) |
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Final

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from jobpilot.agent.service import ConversationNotFoundError, UserNotFoundError
from jobpilot.llm.llm_client import LLMError, LLMRateLimitError, LLMTimeoutError, LLMUnavailableError
from jobpilot.logging_config import request_id_var

logger = logging.getLogger(__name__)

MAX_VALIDATION_DETAILS: Final = 20
DEFAULT_RETRY_AFTER_SECONDS: Final = 5


class ErrorDetail(BaseModel):
    field: str
    problem: str


class ErrorBody(BaseModel):
    code: str
    message: str
    details: list[ErrorDetail] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
    request_id: str | None = None


class JobNotFoundError(Exception):
    """No job has the requested id."""


class JobClosedError(Exception):
    """The job is no longer open, so it cannot be saved."""


class TurnTimeoutError(Exception):
    """The whole chat turn exceeded CHAT_TURN_TIMEOUT_SECONDS."""

    def __init__(self, seconds: float) -> None:
        super().__init__(f"chat turn exceeded {seconds:g} s")
        self.seconds = seconds


def error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details: list[ErrorDetail] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorBody(code=code, message=message, details=details), request_id=request_id_var.get()
    )
    return JSONResponse(
        body.model_dump(mode="json", exclude_none=True), status_code=status_code, headers=headers
    )


_HTTP_CODES: Final = {404: "not_found", 405: "method_not_allowed"}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            ErrorDetail(field=".".join(str(part) for part in error["loc"]), problem=error["msg"])
            for error in exc.errors()[:MAX_VALIDATION_DETAILS]
        ]
        return error_response(422, "validation_error", "The request is invalid.", details=details)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _HTTP_CODES.get(exc.status_code, "http_error")
        return error_response(exc.status_code, code, str(exc.detail), headers=exc.headers)

    @app.exception_handler(UserNotFoundError)
    async def _user_not_found(request: Request, exc: UserNotFoundError) -> JSONResponse:
        return error_response(404, "user_not_found", "No user with that id exists.")

    @app.exception_handler(ConversationNotFoundError)
    async def _conversation_not_found(request: Request, exc: ConversationNotFoundError) -> JSONResponse:
        # Same answer for "doesn't exist" and "belongs to someone else": ids reveal nothing.
        return error_response(
            404, "conversation_not_found", "No conversation with that id exists for this user."
        )

    @app.exception_handler(JobNotFoundError)
    async def _job_not_found(request: Request, exc: JobNotFoundError) -> JSONResponse:
        return error_response(404, "job_not_found", "No job with that id exists.")

    @app.exception_handler(JobClosedError)
    async def _job_closed(request: Request, exc: JobClosedError) -> JSONResponse:
        return error_response(409, "job_closed", "This job is closed, so it cannot be saved.")

    @app.exception_handler(TurnTimeoutError)
    async def _turn_timeout(request: Request, exc: TurnTimeoutError) -> JSONResponse:
        logger.warning("chat turn timed out", extra={"timeout_seconds": exc.seconds})
        return error_response(504, "turn_timeout", "The assistant took too long to answer. Please try again.")

    @app.exception_handler(LLMError)
    async def _llm(request: Request, exc: LLMError) -> JSONResponse:
        log_extra = {"error": type(exc).__name__, "detail": str(exc), "llm_request_id": exc.request_id}
        if isinstance(exc, LLMRateLimitError):
            logger.warning("llm rate limited", extra=log_extra)
            retry_after = math.ceil(exc.retry_after_seconds or DEFAULT_RETRY_AFTER_SECONDS)
            return error_response(
                503,
                "llm_rate_limited",
                "The assistant is busy right now. Please try again shortly.",
                headers={"Retry-After": str(retry_after)},
            )
        if isinstance(exc, LLMTimeoutError):
            logger.warning("llm timed out", extra=log_extra)
            return error_response(
                504, "llm_timeout", "The assistant took too long to answer. Please try again."
            )
        if isinstance(exc, LLMUnavailableError):
            logger.warning("llm unavailable", extra=log_extra)
            return error_response(
                502, "llm_unavailable", "The assistant could not be reached. Please try again."
            )
        logger.error("llm call failed", extra=log_extra)
        return error_response(
            500, "llm_error", "The assistant failed to answer. The problem has been logged."
        )

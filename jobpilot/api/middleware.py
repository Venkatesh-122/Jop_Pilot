"""Request context: an id per request, one access-log line, and a last-resort JSON 500.

A pure ASGI middleware rather than Starlette's BaseHTTPMiddleware: it wraps `send`
instead of buffering responses through an extra task, so it adds almost no overhead
and keeps context variables intact for the handler.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from typing import Final

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from jobpilot.api.errors import error_response
from jobpilot.logging_config import request_id_var

logger = logging.getLogger("jobpilot.access")

REQUEST_ID_HEADER: Final = "X-Request-ID"
# Accept a caller's id (a gateway's, a client's) only if it is safe to echo and log.
_VALID_REQUEST_ID: Final = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = Headers(scope=scope).get(REQUEST_ID_HEADER)
        request_id = incoming if incoming and _VALID_REQUEST_ID.match(incoming) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            # Handlers turn every expected error into a response; reaching here is a bug.
            logger.exception("unhandled error")
            if response_started:
                raise  # too late for a clean response; the server closes the connection
            response = error_response(
                500, "internal_error", "Something went wrong on our side. Please try again."
            )
            await response(scope, receive, send_with_request_id)
        finally:
            route = scope.get("route")
            logger.info(
                "request finished",
                extra={
                    "method": scope["method"],
                    "path": scope["path"],
                    "route": getattr(route, "path", None),  # template: low-cardinality for metrics
                    "status": status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
            request_id_var.reset(token)

"""JSON log lines: one object per line, tagged with the request id."""

from __future__ import annotations

import json
import logging

from jobpilot.logging_config import JsonFormatter, request_id_var


def test_log_lines_carry_the_request_id_and_extras_only() -> None:
    record = logging.makeLogRecord(
        {
            "name": "jobpilot.agent",
            "levelno": logging.INFO,
            "levelname": "INFO",
            "msg": "tool call finished",
            "tool": "search_jobs",  # an `extra=` field
            "color_message": "\x1b[32mtool call finished\x1b[0m",  # uvicorn's coloured duplicate
        }
    )
    token = request_id_var.set("req-0123456789")
    try:
        entry = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)

    assert entry["request_id"] == "req-0123456789"
    assert (entry["level"], entry["logger"], entry["message"]) == (
        "INFO",
        "jobpilot.agent",
        "tool call finished",
    )
    assert entry["tool"] == "search_jobs"
    assert "color_message" not in entry
    assert "pathname" not in entry  # standard LogRecord attributes are not repeated

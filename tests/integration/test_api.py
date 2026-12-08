"""The HTTP API, in process: the real app with its lifespan, a fake LLM and the test database."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import pytest

from jobpilot.api.app import create_app
from jobpilot.config import Settings
from jobpilot.llm.fake_client import FakeLLMClient, json_reply, tool_calls
from jobpilot.llm.llm_client import (
    LLMAuthError,
    LLMClient,
    LLMError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMUnavailableError,
)
from tests.integration.dataset import Dataset

pytestmark = pytest.mark.db


@asynccontextmanager
async def api_client(settings: Settings, llm: LLMClient) -> AsyncIterator[httpx.AsyncClient]:
    """The app, started (lifespan) and served in process: no port, no server."""
    app = create_app(settings, llm=llm, configure_logs=False)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://jobpilot.test") as client:
            yield client


class SlowLLM:
    async def complete(self, request: LLMRequest) -> LLMResponse:
        await asyncio.sleep(5)
        raise AssertionError("the turn deadline should have cancelled this call")

    async def aclose(self) -> None:
        return None


def crash(request: LLMRequest) -> LLMResponse:
    raise RuntimeError("secret internals")


async def test_health_reports_the_database_and_provider(test_settings: Settings) -> None:
    async with api_client(test_settings, FakeLLMClient([])) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() | {"version": "-"} == {
        "status": "ok",
        "database": "ok",
        "llm_provider": "offline",
        "version": "-",
    }


async def test_chat_then_continue_then_list_saved_jobs(test_settings: Settings, dataset: Dataset) -> None:
    job_id = dataset.job_id("T-ML-HYD")
    llm = FakeLLMClient(
        [
            tool_calls(("save_job", {"user_id": dataset.user_id, "job_id": job_id})),
            json_reply("Saved the ML role.", job_ids=[job_id], follow_up_question="Want similar roles?"),
            json_reply("You have one saved job.", job_ids=[job_id]),
        ]
    )

    async with api_client(test_settings, llm) as client:
        first = await client.post("/chat", json={"user_id": dataset.user_id, "message": "save the ML job"})
        conversation_id = first.json()["conversation_id"]
        second = await client.post(
            "/chat",
            json={
                "user_id": dataset.user_id,
                "message": "what did I save?",
                "conversation_id": conversation_id,
            },
        )
        saved = await client.get(f"/users/{dataset.user_id}/saved-jobs", params={"limit": 5})

    assert first.status_code == 200
    body = first.json()
    assert uuid.UUID(body["conversation_id"])
    assert body["reply"] == {
        "message": "Saved the ML role.",
        "job_ids": [job_id],
        "follow_up_question": "Want similar roles?",
    }
    assert body["meta"] == {"outcome": "answered", "steps": 2, "tool_calls": 1}
    assert second.json()["conversation_id"] == conversation_id
    assert saved.json()["total"] == 1
    assert saved.json()["items"][0]["job_id"] == job_id


async def test_invalid_requests_get_the_error_envelope_with_the_request_id(test_settings: Settings) -> None:
    async with api_client(test_settings, FakeLLMClient([])) as client:
        response = await client.post(
            "/chat",
            json={"user_id": 0, "message": "   ", "is_admin": True},
            headers={"X-Request-ID": "trace-0001-abcd"},
        )

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert {detail["field"] for detail in body["error"]["details"]} == {
        "body.user_id",
        "body.message",
        "body.is_admin",
    }
    # The caller's request id is kept, so their logs and ours can be joined.
    assert body["request_id"] == response.headers["x-request-id"] == "trace-0001-abcd"


async def test_unknown_users_and_conversations_are_404(test_settings: Settings, dataset: Dataset) -> None:
    async with api_client(test_settings, FakeLLMClient([])) as client:
        unknown_user = await client.post("/chat", json={"user_id": 999_999, "message": "hi"})
        unknown_conversation = await client.post(
            "/chat", json={"user_id": dataset.user_id, "message": "hi", "conversation_id": str(uuid.uuid4())}
        )
        saved_of_unknown_user = await client.get("/users/999999/saved-jobs")

    assert (unknown_user.status_code, unknown_user.json()["error"]["code"]) == (404, "user_not_found")
    assert unknown_conversation.json()["error"]["code"] == "conversation_not_found"
    assert saved_of_unknown_user.status_code == 404


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (LLMRateLimitError("upstream said 429", retry_after_seconds=6.2), 503, "llm_rate_limited"),
        (LLMTimeoutError("upstream timed out"), 504, "llm_timeout"),
        (LLMUnavailableError("upstream said 529"), 502, "llm_unavailable"),
        (LLMAuthError("upstream said 401"), 500, "llm_error"),
    ],
    ids=["rate-limited", "timeout", "overloaded", "bad-credentials"],
)
async def test_llm_failures_map_to_clear_statuses(
    test_settings: Settings, dataset: Dataset, error: LLMError, status: int, code: str
) -> None:
    async with api_client(test_settings, FakeLLMClient([error])) as client:
        response = await client.post("/chat", json={"user_id": dataset.user_id, "message": "python jobs"})

    assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    assert "upstream" not in response.text  # provider details are logged, never returned
    if status == 503:
        assert response.headers["retry-after"] == "7"  # 6.2 s, rounded up


async def test_a_turn_over_the_deadline_returns_504(test_settings: Settings, dataset: Dataset) -> None:
    impatient = test_settings.model_copy(update={"chat_turn_timeout_seconds": 0.2})

    async with api_client(impatient, SlowLLM()) as client:
        response = await client.post("/chat", json={"user_id": dataset.user_id, "message": "python jobs"})

    assert (response.status_code, response.json()["error"]["code"]) == (504, "turn_timeout")


async def test_an_unexpected_error_returns_a_generic_500(test_settings: Settings, dataset: Dataset) -> None:
    async with api_client(test_settings, FakeLLMClient([crash])) as client:
        response = await client.post("/chat", json={"user_id": dataset.user_id, "message": "python jobs"})

    assert (response.status_code, response.json()["error"]["code"]) == (500, "internal_error")
    assert "secret internals" not in response.text
    assert response.json()["request_id"] == response.headers["x-request-id"]

"""Retries with backoff: transient LLM errors are retried, permanent ones are not.

The sleep function is injected, so no test waits: it records the delays instead.
"""

from __future__ import annotations

import random

import pytest

from jobpilot.llm.fake_client import FakeLLMClient, ScriptItem, json_reply
from jobpilot.llm.llm_client import (
    LLMAuthError,
    LLMError,
    LLMRateLimitError,
    LLMRequest,
    LLMRequestError,
    LLMTimeoutError,
    LLMUnavailableError,
    SystemPrompt,
    UserMessage,
)
from jobpilot.llm.retry import RetryingLLMClient, RetryPolicy

REQUEST = LLMRequest(system=SystemPrompt("static", "dynamic"), messages=(UserMessage("hi"),), tools=())
POLICY = RetryPolicy(max_attempts=3, base_delay_seconds=0.5, max_delay_seconds=8.0)


class RecordedSleeps:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


def retrying(script: list[ScriptItem]) -> tuple[RetryingLLMClient, FakeLLMClient, RecordedSleeps]:
    fake = FakeLLMClient(script)
    sleeps = RecordedSleeps()
    return RetryingLLMClient(fake, POLICY, sleep=sleeps, rng=random.Random(7)), fake, sleeps


async def test_transient_errors_are_retried_until_a_response_arrives() -> None:
    client, fake, sleeps = retrying(
        [LLMUnavailableError("529"), LLMTimeoutError("timeout"), json_reply("ok")]
    )

    response = await client.complete(REQUEST)

    assert '"ok"' in response.text
    assert len(fake.requests) == 3
    assert len(sleeps.delays) == 2


async def test_gives_up_after_max_attempts() -> None:
    client, fake, _ = retrying([LLMRateLimitError("429"), LLMRateLimitError("429"), LLMRateLimitError("429")])

    with pytest.raises(LLMRateLimitError):
        await client.complete(REQUEST)
    assert len(fake.requests) == POLICY.max_attempts


@pytest.mark.parametrize("error", [LLMAuthError("401"), LLMRequestError("400")], ids=["auth", "bad-request"])
async def test_errors_that_cannot_succeed_are_not_retried(error: LLMError) -> None:
    client, fake, sleeps = retrying([error])

    with pytest.raises(type(error)):
        await client.complete(REQUEST)
    assert len(fake.requests) == 1
    assert sleeps.delays == []


async def test_retry_after_is_respected_as_a_minimum_wait() -> None:
    client, _, sleeps = retrying([LLMRateLimitError("429", retry_after_seconds=2.0), json_reply("ok")])

    await client.complete(REQUEST)

    assert len(sleeps.delays) == 1
    assert sleeps.delays[0] >= 2.0


async def test_a_retry_after_longer_than_the_cap_fails_fast() -> None:
    # Waiting 30 s inside a chat request is worse than failing now with a clear 503.
    client, fake, sleeps = retrying([LLMRateLimitError("429", retry_after_seconds=30.0)])

    with pytest.raises(LLMRateLimitError):
        await client.complete(REQUEST)
    assert len(fake.requests) == 1
    assert sleeps.delays == []


def test_backoff_uses_full_jitter_within_a_capped_exponential_window() -> None:
    policy = RetryPolicy(max_attempts=10, base_delay_seconds=0.5, max_delay_seconds=4.0)
    rng = random.Random(0)
    for failed_attempt in range(1, 9):
        ceiling = min(4.0, 0.5 * 2 ** (failed_attempt - 1))  # 0.5, 1, 2, 4, 4, ...
        delays = []
        for _ in range(200):
            delay = policy.delay_before_retry(failed_attempt, rng, retry_after=None)
            assert delay is not None
            delays.append(delay)
        assert all(0 <= delay <= ceiling for delay in delays)
        assert max(delays) > 0.8 * ceiling  # the whole window is used, not just its top

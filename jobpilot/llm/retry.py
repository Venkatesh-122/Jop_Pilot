"""Retries with exponential backoff and full jitter, for any LLMClient.

Exactly one layer retries: the provider SDK's own retries are switched off
(`max_retries=0`), otherwise attempts would multiply (3 SDK x 3 ours = 9 calls).
Retrying here, at the provider-neutral boundary, gives every provider the same policy,
one log line per retry, and a policy the tests can drive with a fake client.

Retrying an LLM call is safe because the call itself has no side effects; tools are
never retried by this layer (their results go back to the model instead).
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from jobpilot.llm.llm_client import LLMClient, LLMError, LLMRequest, LLMResponse

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3  # the first try included
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 8.0

    def delay_before_retry(
        self, failed_attempt: int, rng: random.Random, retry_after: float | None
    ) -> float | None:
        """Seconds to wait after `failed_attempt` (1-based) failed, or None to give up.

        Full jitter: a uniform draw from [0, base * 2^(n-1)], capped. Randomising the whole
        interval spreads clients that failed together, so they don't retry in lockstep
        and overload the provider again. A server's Retry-After is a floor; if it asks
        for longer than we would ever wait, fail now and let the caller decide.
        """
        ceiling = min(self.max_delay_seconds, self.base_delay_seconds * 2 ** (failed_attempt - 1))
        delay = rng.uniform(0, ceiling)
        if retry_after is not None:
            if retry_after > self.max_delay_seconds:
                return None
            delay = max(delay, retry_after)
        return delay


class RetryingLLMClient:
    """Wraps another client; retries only errors marked `retryable`."""

    def __init__(
        self,
        inner: LLMClient,
        policy: RetryPolicy,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._inner = inner
        self._policy = policy
        self._sleep = sleep
        self._rng = rng or random.Random()

    async def complete(self, request: LLMRequest) -> LLMResponse:
        attempt = 1
        while True:
            try:
                return await self._inner.complete(request)
            except LLMError as exc:
                if not exc.retryable or attempt >= self._policy.max_attempts:
                    raise
                delay = self._policy.delay_before_retry(attempt, self._rng, exc.retry_after_seconds)
                if delay is None:
                    raise
                logger.warning(
                    "llm call failed; retrying",
                    extra={
                        "attempt": attempt,
                        "error": type(exc).__name__,
                        "delay_seconds": round(delay, 3),
                        "llm_request_id": exc.request_id,
                    },
                )
                await self._sleep(delay)
                attempt += 1

    async def aclose(self) -> None:
        await self._inner.aclose()

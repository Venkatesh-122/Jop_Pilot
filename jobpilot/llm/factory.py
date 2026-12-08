"""Choose the LLM provider from settings (LLM_PROVIDER). The only place that knows them all."""

from __future__ import annotations

from jobpilot.config import Settings
from jobpilot.llm.anthropic_client import AnthropicLLMClient
from jobpilot.llm.llm_client import LLMClient
from jobpilot.llm.offline_client import OfflineLLMClient
from jobpilot.llm.retry import RetryingLLMClient, RetryPolicy


def build_llm_client(settings: Settings) -> LLMClient:
    match settings.llm_provider:
        case "anthropic":
            policy = RetryPolicy(
                max_attempts=settings.llm_max_attempts,
                base_delay_seconds=settings.llm_retry_base_delay_seconds,
                max_delay_seconds=settings.llm_retry_max_delay_seconds,
            )
            return RetryingLLMClient(AnthropicLLMClient.from_settings(settings), policy)
        case "offline":
            return OfflineLLMClient()  # deterministic and local: nothing to retry

"""GET /health: is this instance able to serve traffic?"""

from __future__ import annotations

import asyncio
import logging
from importlib.metadata import PackageNotFoundError, version
from typing import Final

from fastapi import APIRouter, Response
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from jobpilot.api.deps import ServicesDep
from jobpilot.api.schemas import HealthResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])

DATABASE_CHECK_TIMEOUT_SECONDS: Final = 2.0


def _app_version() -> str:
    try:
        return version("jobpilot")
    except PackageNotFoundError:  # running from a source tree that was never installed
        return "0.0.0+unknown"


APP_VERSION: Final = _app_version()


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse, "description": "The database is unreachable."}},
)
async def health(services: ServicesDep, response: Response) -> HealthResponse:
    """Checks the database with a bounded `SELECT 1`. It does not call the LLM: a health
    probe must be cheap and must not fail because a third party is slow."""
    database_ok = await _database_ok(services.engine)
    if not database_ok:
        response.status_code = 503
    return HealthResponse(
        status="ok" if database_ok else "unavailable",
        database="ok" if database_ok else "unreachable",
        llm_provider=services.settings.llm_provider,
        version=APP_VERSION,
    )


async def _database_ok(engine: AsyncEngine) -> bool:
    try:
        async with asyncio.timeout(DATABASE_CHECK_TIMEOUT_SECONDS):
            async with engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
    except Exception:
        logger.warning("health check: database unreachable", exc_info=True)
        return False
    return True

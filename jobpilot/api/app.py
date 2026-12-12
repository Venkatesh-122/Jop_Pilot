"""The FastAPI application factory.

    uvicorn jobpilot.api.app:create_app --factory

A factory (not a module-level `app`) so importing this module has no side effects, and
tests can build an app with their own settings and a fake LLM:

    app = create_app(test_settings, llm=FakeLLMClient([...]))

Start-up fails fast: missing LLM credentials raise here, so a misconfigured instance
never starts taking traffic instead of failing every chat with a 500.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from jobpilot.agent.service import ChatService
from jobpilot.agent.tools import build_tool_registry
from jobpilot.api.deps import AppServices
from jobpilot.api.errors import install_error_handlers
from jobpilot.api.middleware import RequestContextMiddleware
from jobpilot.api.routes import chat, health, jobs, users, web
from jobpilot.config import Settings, get_settings
from jobpilot.db.session import build_engine, build_session_factory
from jobpilot.llm.factory import build_llm_client
from jobpilot.llm.llm_client import LLMClient
from jobpilot.logging_config import configure_logging

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None, *, llm: LLMClient | None = None, configure_logs: bool = True
) -> FastAPI:
    """Build the app. `llm` injects a client (tests); by default it comes from settings.

    `configure_logs=False` leaves the process's logging alone. Tests use it: installing
    the JSON handler would replace pytest's log capture.
    """
    settings = settings or get_settings()
    if configure_logs:
        configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        llm_client = llm if llm is not None else build_llm_client(settings)
        engine = build_engine(settings)
        app.state.services = AppServices(
            settings=settings,
            engine=engine,
            session_factory=build_session_factory(engine),
            llm=llm_client,
            chat=ChatService.from_settings(settings, llm=llm_client, registry=build_tool_registry()),
        )
        logger.info(
            "api started",
            extra={
                "app_env": settings.app_env,
                "llm_provider": settings.llm_provider,
                "model": settings.anthropic_model,
            },
        )
        try:
            yield
        finally:
            if llm is None:  # an injected client belongs to the caller
                await llm_client.aclose()
            await engine.dispose()
            logger.info("api stopped")

    app = FastAPI(
        title="JobPilot API",
        version=health.APP_VERSION,
        description="Conversational job search: an LLM agent with tools over Postgres full-text search.",
        lifespan=lifespan,
    )
    app.add_middleware(RequestContextMiddleware)
    install_error_handlers(app)
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(users.router)
    app.include_router(jobs.router)
    app.include_router(web.router)
    app.mount("/static", web.WebFiles(directory=web.WEB_DIR), name="static")
    return app

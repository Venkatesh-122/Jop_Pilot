"""Typed access to the objects the app builds at start-up, and the per-request session."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from jobpilot.agent.service import ChatService
from jobpilot.config import Settings
from jobpilot.llm.llm_client import LLMClient


@dataclass(frozen=True)
class AppServices:
    """Everything long-lived, created once in the lifespan and shared by all requests."""

    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    llm: LLMClient
    chat: ChatService


def get_services(request: Request) -> AppServices:
    services: AppServices = request.app.state.services
    return services


ServicesDep = Annotated[AppServices, Depends(get_services)]


async def get_session(services: ServicesDep) -> AsyncIterator[AsyncSession]:
    """One session per request. Closing it rolls back anything not committed."""
    async with services.session_factory() as session:
        yield session


# scope="function": the session is closed when the handler returns, before the response
# is sent, so a slow client never holds a database connection.
SessionDep = Annotated[AsyncSession, Depends(get_session, scope="function")]

"""Async engine and session factory.

The engine is built from settings by a function (not at import time), so the API,
the seed script and the tests each create exactly the engine they need and dispose of it.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from jobpilot.config import Settings


def build_engine(settings: Settings, *, database_url: str | None = None) -> AsyncEngine:
    """Create the connection pool. `pool_pre_ping` drops connections the server closed;
    `statement_timeout` is set per connection, so Postgres itself cancels a runaway query."""
    connect_args: dict[str, Any] = {}
    if settings.db_statement_timeout_ms > 0:
        connect_args["server_settings"] = {"statement_timeout": str(settings.db_statement_timeout_ms)}
    return create_async_engine(
        database_url or settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout_seconds,
        pool_pre_ping=True,
        echo=settings.db_echo,
        connect_args=connect_args,
    )


def build_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Sessions keep loaded attributes after commit so responses can be built from them."""
    return async_sessionmaker(engine, expire_on_commit=False)

"""Fixtures for the tests that need Postgres (every module here is marked `db`).

The database is TEST_DATABASE_URL (default: the `jobpilot_test` database that
docker-compose creates). At the start of every run its schema is dropped and rebuilt by
the Alembic migrations, so the tests always run against exactly what the migrations
produce. The URL must name a database ending in `_test`: a mistyped URL can never wipe
development data.

Isolation: the dataset (companies, jobs, skills, two users) is loaded once per run.
After every test, the tables a chat turn writes to are emptied and the demo user's
profile is restored. Wrapping each test in a rolled-back transaction would be faster,
but the code under test commits on purpose (once per tool call) and the API opens its
own connections, so these tests check what a real request leaves behind.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Final

import pytest
from alembic import command
from alembic.config import Config as AlembicConfig
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Connection, delete, select, text, update
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from jobpilot.config import Settings
from jobpilot.db.models import Job, Profile, User
from jobpilot.db.session import build_engine, build_session_factory
from jobpilot.ingest.loader import ensure_demo_user, load_jobs
from jobpilot.search.postgres_fts import PostgresFullTextSearch
from tests.integration.dataset import CLOSED_JOBS, JOB_RECORDS, NOW, OTHER_USER_EMAIL, Dataset

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]

# What a chat turn writes. Emptied after every test (profiles are restored separately).
WRITTEN_TABLES: Final = ("saved_jobs", "tool_calls", "messages", "conversations")


class _TestDatabaseSettings(BaseSettings):
    """Where the test database is: the environment or .env, like the app's own settings."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    test_database_url: str = "postgresql+asyncpg://jobpilot:jobpilot@localhost:5432/jobpilot_test"


@pytest.fixture(scope="session")
def test_settings() -> Settings:
    """App settings for the tests. `.env` is not read, so a developer's local choices
    (LLM provider, agent limits) cannot change test results."""
    url = _TestDatabaseSettings().test_database_url
    database = make_url(url).database or ""
    if not database.endswith("_test"):
        pytest.exit(
            f"TEST_DATABASE_URL must name a database ending in '_test', got {database!r}. "
            "The tests drop and recreate that database's schema.",
            returncode=2,
        )
    return Settings(
        _env_file=None,
        app_env="test",
        log_level="WARNING",
        database_url=url,
        db_pool_size=2,
        llm_provider="offline",
    )


def _migrate_to_head(connection: Connection) -> None:
    config = AlembicConfig()
    config.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    config.attributes["connection"] = connection  # see migrations/env.py
    command.upgrade(config, "head")


@pytest.fixture(scope="session")
async def engine(test_settings: Settings) -> AsyncIterator[AsyncEngine]:
    """The test database, rebuilt from the migrations in one transaction."""
    engine = build_engine(test_settings)
    try:
        async with engine.begin() as connection:
            await connection.execute(text("DROP SCHEMA public CASCADE"))
            await connection.execute(text("CREATE SCHEMA public"))
            await connection.run_sync(_migrate_to_head)
    except (OSError, SQLAlchemyError) as exc:
        await engine.dispose()
        where = make_url(test_settings.database_url).render_as_string(hide_password=True)
        pytest.fail(
            f"Cannot prepare the test database {where}: {exc}\n"
            "Is Postgres running? Start it with: docker compose up -d db",
            pytrace=False,
        )
    yield engine
    await engine.dispose()


@pytest.fixture(scope="session")
def session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return build_session_factory(engine)


@pytest.fixture(scope="session")
async def dataset(session_factory: async_sessionmaker[AsyncSession]) -> Dataset:
    """Load the dataset in tests/integration/dataset.py through the real loader."""
    async with session_factory() as session, session.begin():
        await load_jobs(session, JOB_RECORDS)
        await session.execute(update(Job).where(Job.external_id.in_(CLOSED_JOBS)).values(is_active=False))
        user_id = await ensure_demo_user(session)
        other_user = User(email=OTHER_USER_EMAIL, full_name="Other User")
        session.add(other_user)
        await session.flush()
        rows = await session.execute(select(Job.external_id, Job.id))
        job_ids = {external_id: job_id for external_id, job_id in rows}
    return Dataset(job_ids=job_ids, user_id=user_id, other_user_id=other_user.id)


@pytest.fixture(autouse=True)
async def _restore_written_tables(
    dataset: Dataset, session_factory: async_sessionmaker[AsyncSession]
) -> AsyncIterator[None]:
    """After each test: empty what chat turns write and restore the demo profile."""
    yield
    async with session_factory() as session, session.begin():
        await session.execute(text(f"TRUNCATE {', '.join(WRITTEN_TABLES)}"))
        await session.execute(delete(Profile))
        await ensure_demo_user(session)


@pytest.fixture
async def session(session_factory: async_sessionmaker[AsyncSession]) -> AsyncIterator[AsyncSession]:
    async with session_factory() as session:
        yield session


@pytest.fixture
def search(session: AsyncSession) -> PostgresFullTextSearch:
    """Search with a fixed clock, so "posted within N days" matches the dataset's dates."""
    return PostgresFullTextSearch(session, clock=lambda: NOW)

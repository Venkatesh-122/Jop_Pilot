"""The migrations and the ORM models describe the same schema."""

from __future__ import annotations

from typing import Any

import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import Connection
from sqlalchemy.ext.asyncio import AsyncEngine

from jobpilot.db import models  # noqa: F401  (registers every table on Base.metadata)
from jobpilot.db.base import Base

pytestmark = pytest.mark.db


def _differences(connection: Connection) -> list[Any]:
    context = MigrationContext.configure(connection, opts={"compare_type": True})
    return list(compare_metadata(context, Base.metadata))


async def test_orm_models_match_the_migrated_schema(engine: AsyncEngine) -> None:
    # The test database was built by running the migrations (see conftest.py). Any
    # difference means a model changed without a migration, or the reverse.
    async with engine.connect() as connection:
        differences = await connection.run_sync(_differences)

    assert differences == []

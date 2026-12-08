"""Choose the search implementation from configuration.

This is the single line that changes when hybrid vector search arrives: add a backend
name to `Settings.search_backend` and a branch here; no caller changes.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from jobpilot.config import Settings
from jobpilot.search.postgres_fts import PostgresFullTextSearch
from jobpilot.search.search_service import SearchService


def build_search_service(session: AsyncSession, settings: Settings) -> SearchService:
    """Return the configured `SearchService`, bound to the request's database session."""
    match settings.search_backend:
        case "postgres_fts":
            return PostgresFullTextSearch(session)

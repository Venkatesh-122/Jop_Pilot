"""User profiles: the agent's durable memory of preferences."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Final

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from jobpilot.db.models import Profile
from jobpilot.enums import WorkMode

LIST_FIELDS: Final = frozenset({"desired_titles", "preferred_locations", "preferred_work_modes", "skills"})


class ProfileView(BaseModel):
    user_id: int
    headline: str | None = None
    years_experience: int | None = None
    desired_titles: list[str] = []
    preferred_locations: list[str] = []
    preferred_work_modes: list[WorkMode] = []
    skills: list[str] = []
    min_salary: int | None = None
    salary_currency: str | None = None
    extra_preferences: dict[str, Any] = {}
    updated_at: datetime | None = None

    @classmethod
    def from_orm_profile(cls, profile: Profile) -> ProfileView:
        return cls(
            user_id=profile.user_id,
            headline=profile.headline,
            years_experience=profile.years_experience,
            desired_titles=list(profile.desired_titles),
            preferred_locations=list(profile.preferred_locations),
            preferred_work_modes=[WorkMode(mode) for mode in profile.preferred_work_modes],
            skills=list(profile.skills),
            min_salary=profile.min_salary,
            salary_currency=profile.salary_currency,
            extra_preferences=dict(profile.extra_preferences),
            updated_at=profile.updated_at,
        )


class ProfileRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get(self, user_id: int) -> ProfileView:
        """The user's profile, or an empty one if they have none yet."""
        profile = await self._session.get(Profile, user_id)
        return ProfileView.from_orm_profile(profile) if profile else ProfileView(user_id=user_id)

    async def apply_patch(self, user_id: int, patch: dict[str, Any]) -> ProfileView:
        """Apply JSON Merge Patch (RFC 7396) semantics and return the stored result.

        A key present in `patch` replaces the stored value; a missing key is left alone;
        None clears the field (an empty list for list fields). `extra_preferences` is
        merged key by key, and a None value deletes that key.

        Every change assigns a new list/dict object: SQLAlchemy only notices reassignment,
        not in-place mutation of an ARRAY or JSONB value.
        """
        profile = await self._session.get(Profile, user_id)
        if profile is None:
            profile = Profile(user_id=user_id, extra_preferences={})
            self._session.add(profile)

        for field, value in patch.items():
            if field == "extra_preferences":
                merged = dict(profile.extra_preferences or {})
                for key, item in (value or {}).items():
                    if item is None:
                        merged.pop(key, None)
                    else:
                        merged[key] = item
                profile.extra_preferences = merged
            elif field in LIST_FIELDS:
                setattr(profile, field, [str(item) for item in (value or [])])
            else:
                setattr(profile, field, value)

        await self._session.flush()
        # Reload server-generated values (updated_at) explicitly: an implicit lazy refresh
        # would be blocking I/O, which async SQLAlchemy forbids.
        await self._session.refresh(profile)
        return ProfileView.from_orm_profile(profile)

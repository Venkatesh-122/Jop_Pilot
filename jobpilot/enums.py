"""Closed vocabularies shared by the database, the search layer, the tools and the API.

They are stored as VARCHAR + CHECK constraints rather than native Postgres ENUM types:
adding a value is then a one-line constraint change inside a normal transactional
migration, and removing a value is possible at all (native ENUMs cannot drop values).
"""

from __future__ import annotations

from enum import StrEnum


class WorkMode(StrEnum):
    ONSITE = "onsite"
    HYBRID = "hybrid"
    REMOTE = "remote"


class EmploymentType(StrEnum):
    FULL_TIME = "full_time"
    PART_TIME = "part_time"
    CONTRACT = "contract"
    INTERNSHIP = "internship"


class ExperienceLevel(StrEnum):
    INTERNSHIP = "internship"
    ENTRY = "entry"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class ToolCallStatus(StrEnum):
    SUCCESS = "success"
    INVALID_ARGUMENTS = "invalid_arguments"
    ERROR = "error"

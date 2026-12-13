"""ORM models: the source of truth for the schema.

Alembic migrations mirror these definitions; tests/integration/test_migrations.py fails
if they drift.

Conventions used throughout:
  * BIGINT identity keys for high-volume tables, so ids never run out.
    Conversations use UUIDs because their ids are handed to clients, and must not be guessable.
  * TIMESTAMPTZ everywhere; the database clock sets created_at/updated_at.
  * Every relationship is `lazy="raise"`: with async SQLAlchemy an implicit lazy load
    is a hidden blocking query (and an error), so callers must eager-load explicitly.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    Computed,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    SmallInteger,
    String,
    Table,
    Text,
    Uuid,
    text,
)
from sqlalchemy import Enum as SAEnum
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from jobpilot.db.base import Base, CreatedAtMixin, TimestampMixin
from jobpilot.enums import EmploymentType, ExperienceLevel, MessageRole, ToolCallStatus, WorkMode

# Weighted document for full-text search: a match in the title (A) outranks a match in
# the description (C). Skills are written into each description, so they are searchable
# too; exact skill filtering goes through the normalised job_skills table instead.
JOB_SEARCH_VECTOR_SQL = (
    "setweight(to_tsvector('english'::regconfig, coalesce(title, '')), 'A') || "
    "setweight(to_tsvector('english'::regconfig, coalesce(description, '')), 'C')"
)


def _str_enum(enum_cls: type[StrEnum], name: str) -> SAEnum:
    """VARCHAR(20) column restricted to the enum's values by a named CHECK constraint."""
    return SAEnum(
        enum_cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=20,
        values_callable=lambda members: [member.value for member in members],
        validate_strings=True,
    )


# --------------------------------------------------------------------------- users & profiles


class User(TimestampMixin, Base):
    __tablename__ = "users"
    __table_args__ = (
        # Case-insensitive uniqueness: "A@x.com" and "a@x.com" are the same person.
        Index("uq_users_email_lower", text("lower(email)"), unique=True),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    email: Mapped[str] = mapped_column(String(320))
    full_name: Mapped[str | None] = mapped_column(String(200))

    profile: Mapped[Profile | None] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan", lazy="raise"
    )


class Profile(TimestampMixin, Base):
    """Durable user preferences: the agent's long-term memory.

    One row per user (user_id is the primary key). List-valued preferences are Postgres
    arrays because the profile is always read and written as a whole, once per chat turn.
    Free-form preferences the schema does not model go in `extra_preferences`.
    """

    __tablename__ = "profiles"
    __table_args__ = (
        CheckConstraint("years_experience BETWEEN 0 AND 60", name="years_experience_range"),
        CheckConstraint("min_salary >= 0", name="min_salary_non_negative"),
        CheckConstraint("salary_currency ~ '^[A-Z]{3}$'", name="salary_currency_iso"),
        CheckConstraint(
            "preferred_work_modes <@ ARRAY['onsite', 'hybrid', 'remote']::varchar[]",
            name="preferred_work_modes_valid",
        ),
    )

    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    headline: Mapped[str | None] = mapped_column(String(200))
    years_experience: Mapped[int | None] = mapped_column(SmallInteger)
    desired_titles: Mapped[list[str]] = mapped_column(
        ARRAY(String(120)), default=list, server_default=text("'{}'")
    )
    preferred_locations: Mapped[list[str]] = mapped_column(
        ARRAY(String(120)), default=list, server_default=text("'{}'")
    )
    preferred_work_modes: Mapped[list[str]] = mapped_column(
        ARRAY(String(20)), default=list, server_default=text("'{}'")
    )
    skills: Mapped[list[str]] = mapped_column(ARRAY(String(80)), default=list, server_default=text("'{}'"))
    min_salary: Mapped[int | None] = mapped_column(Integer)
    salary_currency: Mapped[str | None] = mapped_column(String(3))
    extra_preferences: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )

    user: Mapped[User] = relationship(back_populates="profile", lazy="raise")


# --------------------------------------------------------------------------- companies, jobs, skills


class Company(TimestampMixin, Base):
    __tablename__ = "companies"
    __table_args__ = (
        # Case-insensitive uniqueness; the seed script upserts companies on this key.
        Index("uq_companies_name_lower", text("lower(name)"), unique=True),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    website: Mapped[str | None] = mapped_column(String(500))
    industry: Mapped[str | None] = mapped_column(String(100))
    size_range: Mapped[str | None] = mapped_column(String(20))

    jobs: Mapped[list[Job]] = relationship(back_populates="company", lazy="raise")


job_skills = Table(
    "job_skills",
    Base.metadata,
    Column("job_id", BigInteger, ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True),
    Column("skill_id", Integer, ForeignKey("skills.id", ondelete="CASCADE"), primary_key=True),
    # The primary key (job_id, skill_id) serves "skills of a job". This reverse index serves
    # "jobs that require skill X" as an index-only scan, and FK checks when a skill is deleted.
    Index("ix_job_skills_skill_id_job_id", "skill_id", "job_id"),
)


class Skill(Base):
    __tablename__ = "skills"

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    name: Mapped[str] = mapped_column(String(80))  # display form, e.g. "PostgreSQL"
    slug: Mapped[str] = mapped_column(String(80), unique=True)  # normalised key, e.g. "postgresql"


class Job(TimestampMixin, Base):
    __tablename__ = "jobs"
    __table_args__ = (
        CheckConstraint("min_experience_years >= 0", name="min_experience_non_negative"),
        CheckConstraint(
            "max_experience_years IS NULL OR max_experience_years >= min_experience_years",
            name="experience_range_valid",
        ),
        CheckConstraint("salary_min IS NULL OR salary_min >= 0", name="salary_min_non_negative"),
        CheckConstraint(
            "salary_min IS NULL OR salary_max IS NULL OR salary_max >= salary_min",
            name="salary_range_valid",
        ),
        CheckConstraint(
            "(salary_min IS NULL AND salary_max IS NULL) OR salary_currency IS NOT NULL",
            name="salary_has_currency",
        ),
        CheckConstraint("salary_currency ~ '^[A-Z]{3}$'", name="salary_currency_iso"),
        # Full-text search: `search_vector @@ query` is answered from this inverted index.
        Index("ix_jobs_search_vector", "search_vector", postgresql_using="gin"),
        # FK lookups (jobs of a company) and the RESTRICT check when deleting a company.
        Index("ix_jobs_company_id", "company_id"),
        # Browsing without a text query: newest active jobs first. Partial, so closed
        # postings never bloat the index, and pre-sorted, so `ORDER BY ... LIMIT` stops early.
        Index("ix_jobs_active_posted_at", text("posted_at DESC"), postgresql_where=text("is_active")),
        # Location filter. Cities are selective (dozens of values); countries are not
        # (most rows share one), so country is deliberately left unindexed.
        Index("ix_jobs_location_city_lower", text("lower(location_city)")),
        # Salary filter: equality on currency, then a range scan on salary_max.
        Index("ix_jobs_salary_currency_salary_max", "salary_currency", "salary_max"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    external_id: Mapped[str] = mapped_column(
        String(64), unique=True
    )  # source system id; makes seeding idempotent
    company_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("companies.id", ondelete="RESTRICT"))
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    location_city: Mapped[str | None] = mapped_column(String(120))  # NULL for remote roles
    location_country: Mapped[str] = mapped_column(String(80))
    work_mode: Mapped[WorkMode] = mapped_column(_str_enum(WorkMode, "work_mode"))
    employment_type: Mapped[EmploymentType] = mapped_column(_str_enum(EmploymentType, "employment_type"))
    experience_level: Mapped[ExperienceLevel] = mapped_column(_str_enum(ExperienceLevel, "experience_level"))
    min_experience_years: Mapped[int] = mapped_column(SmallInteger, default=0, server_default=text("0"))
    max_experience_years: Mapped[int | None] = mapped_column(SmallInteger)
    # Annual amounts in `salary_currency`; NULL when the posting does not disclose pay.
    salary_min: Mapped[int | None] = mapped_column(Integer)
    salary_max: Mapped[int | None] = mapped_column(Integer)
    salary_currency: Mapped[str | None] = mapped_column(String(3))
    apply_url: Mapped[str | None] = mapped_column(String(500))
    posted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    is_active: Mapped[bool] = mapped_column(default=True, server_default=text("true"))
    # Maintained by Postgres on every insert/update; the application never writes it.
    search_vector: Mapped[str] = mapped_column(TSVECTOR, Computed(JOB_SEARCH_VECTOR_SQL, persisted=True))

    company: Mapped[Company] = relationship(back_populates="jobs", lazy="raise")
    skills: Mapped[list[Skill]] = relationship(secondary=job_skills, lazy="raise")


class SavedJob(CreatedAtMixin, Base):
    """A user's bookmark. The composite primary key makes saving idempotent."""

    __tablename__ = "saved_jobs"
    __table_args__ = (
        # "My saved jobs, newest first" reads the index in order: no sort, cheap pagination.
        Index("ix_saved_jobs_user_id_created_at", "user_id", text("created_at DESC")),
        # FK on job_id needs its own index, or deleting a job scans the whole table.
        Index("ix_saved_jobs_job_id", "job_id"),
    )

    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    job_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True
    )

    job: Mapped[Job] = relationship(lazy="raise")


# --------------------------------------------------------------------------- conversations


class Conversation(TimestampMixin, Base):
    __tablename__ = "conversations"
    __table_args__ = (
        # "A user's recent conversations": equality on user_id, already sorted by recency.
        Index("ix_conversations_user_id_updated_at", "user_id", text("updated_at DESC")),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4, server_default=text("gen_random_uuid()")
    )
    user_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("users.id", ondelete="CASCADE"))
    title: Mapped[str | None] = mapped_column(String(200))

    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation", order_by="Message.id", lazy="raise"
    )


class Message(CreatedAtMixin, Base):
    """One user or assistant turn. Tool traffic is stored in `tool_calls`, not here."""

    __tablename__ = "messages"
    __table_args__ = (
        # Short-term memory query: WHERE conversation_id = ? ORDER BY id DESC LIMIT 10.
        # A B-tree is read backwards just as fast, so no DESC is needed. `id` (not
        # created_at) orders the turns because it is unique and strictly increasing.
        Index("ix_messages_conversation_id_id", "conversation_id", "id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("conversations.id", ondelete="CASCADE")
    )
    role: Mapped[MessageRole] = mapped_column(_str_enum(MessageRole, "role"))
    content: Mapped[str] = mapped_column(Text)
    # Assistant turns only: the validated {"message", "job_ids", "follow_up_question"} reply.
    structured_reply: Mapped[dict[str, Any] | None] = mapped_column(JSONB)

    conversation: Mapped[Conversation] = relationship(back_populates="messages", lazy="raise")


class ToolCall(CreatedAtMixin, Base):
    """Audit trail of every tool the agent ran: arguments, outcome and latency."""

    __tablename__ = "tool_calls"
    __table_args__ = (
        CheckConstraint("step >= 1", name="step_positive"),
        CheckConstraint("latency_ms >= 0", name="latency_non_negative"),
        # Debugging a conversation: every tool call in order. Also covers the FK cascade.
        Index("ix_tool_calls_conversation_id_id", "conversation_id", "id"),
        # Tool calls of one turn, and the FK cascade when a message is deleted.
        Index("ix_tool_calls_message_id", "message_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("conversations.id", ondelete="CASCADE")
    )
    # The user message whose turn triggered this call.
    message_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("messages.id", ondelete="CASCADE"))
    step: Mapped[int] = mapped_column(SmallInteger)  # agent-loop iteration, 1-based
    provider_call_id: Mapped[str] = mapped_column(String(100))  # the LLM's id for the call
    tool_name: Mapped[str] = mapped_column(String(64))
    arguments: Mapped[dict[str, Any]] = mapped_column(JSONB)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    status: Mapped[ToolCallStatus] = mapped_column(_str_enum(ToolCallStatus, "status"))
    error_message: Mapped[str | None] = mapped_column(Text)
    latency_ms: Mapped[int] = mapped_column(Integer)

"""Short-term memory (the message window) and long-term memory (the profile in the prompt)."""

from __future__ import annotations

import json
from datetime import date

from jobpilot.agent.memory import build_history, remembered_job_ids
from jobpilot.agent.prompts import STATIC_INSTRUCTIONS, build_system_prompt, render_profile
from jobpilot.enums import MessageRole, WorkMode
from jobpilot.llm.llm_client import AssistantMessage, UserMessage
from jobpilot.repositories.conversations import StoredMessage
from jobpilot.repositories.profiles import ProfileView

TWO_JOBS_REPLY = {"message": "Two jobs.", "job_ids": [12, 40], "follow_up_question": None}

FULL_PROFILE = ProfileView(
    user_id=4,
    headline="Backend developer",
    years_experience=1,
    desired_titles=["Backend Engineer"],
    preferred_locations=["Bengaluru", "Hyderabad"],
    preferred_work_modes=[WorkMode.HYBRID, WorkMode.REMOTE],
    skills=["Python", "FastAPI"],
    min_salary=1_200_000,
    salary_currency="INR",
    extra_preferences={"needs_visa_sponsorship": False, "company_size": "startup"},
)


def test_history_replays_replies_as_their_json_and_starts_with_the_user() -> None:
    stored = [
        # The window can start mid-exchange; a conversation sent to a model cannot.
        StoredMessage(1, MessageRole.ASSISTANT, "Earlier reply.", {"message": "Earlier.", "job_ids": [5]}),
        StoredMessage(2, MessageRole.USER, "python jobs", None),
        StoredMessage(3, MessageRole.ASSISTANT, "Two jobs.", TWO_JOBS_REPLY),
        StoredMessage(4, MessageRole.USER, "save the second one", None),
    ]

    assert build_history(stored) == [
        UserMessage("python jobs"),
        AssistantMessage(text=json.dumps(TWO_JOBS_REPLY)),
        UserMessage("save the second one"),
    ]
    # Only ids the model is shown again may be cited again: 5 was dropped with its reply.
    assert remembered_job_ids(stored) == {12, 40}


def test_the_static_prompt_is_identical_for_every_user_and_day() -> None:
    # The static part is the cached prefix shared by everyone; anything per-user in it
    # would make every request a cache miss.
    first = build_system_prompt(ProfileView(user_id=1), user_id=1, today=date(2026, 12, 7))
    second = build_system_prompt(FULL_PROFILE, user_id=4, today=date(2027, 1, 1))

    assert first.static == second.static == STATIC_INSTRUCTIONS


def test_the_dynamic_prompt_carries_the_session_and_the_profile() -> None:
    prompt = build_system_prompt(FULL_PROFILE, user_id=4, today=date(2026, 12, 7))

    assert "- user_id: 4" in prompt.dynamic
    assert "- today: 2026-12-07 (Monday)" in prompt.dynamic
    assert "- preferred work modes: hybrid, remote" in prompt.dynamic
    assert "- minimum salary: 1,200,000 INR per year" in prompt.dynamic


def test_profile_rendering_is_deterministic_and_marks_gaps() -> None:
    assert render_profile(ProfileView(user_id=1)).count("not set") == 8
    # Sorted keys: the same preferences always render as the same bytes.
    assert "- other preferences: company_size=startup, needs_visa_sponsorship=False" in render_profile(
        FULL_PROFILE
    )

"""The final-reply contract: parsing, validation, and the guard against invented job ids."""

from __future__ import annotations

import json

import pytest

from jobpilot.agent.output import AgentReply, check_reply, repair_instruction, without_unknown_ids

KNOWN_JOB_IDS = {12, 40}


def reply_json(
    message: str = "Two matches.", job_ids: tuple[int, ...] = (12, 40), follow_up_question: str | None = None
) -> str:
    return json.dumps(
        {"message": message, "job_ids": list(job_ids), "follow_up_question": follow_up_question}
    )


@pytest.mark.parametrize(
    "text",
    [
        reply_json(),
        f"```json\n{reply_json()}\n```",
        f"Here is my answer:\n{reply_json()}\nHope that helps.",
    ],
    ids=["bare", "json-fence", "prose-around"],
)
def test_accepts_the_reply_object_and_common_wrappers(text: str) -> None:
    check = check_reply(text, KNOWN_JOB_IDS)

    assert check.ok
    assert check.reply == AgentReply(message="Two matches.", job_ids=[12, 40])


@pytest.mark.parametrize(
    ("text", "expected_problem"),
    [
        ("", "the reply was empty"),
        ("Sure! Here are some jobs.", "the reply was not a single JSON object"),
        ("[12, 40]", "the reply was not a single JSON object"),
        (reply_json(message="   "), "message: String should have at least 1 character"),
        ('{"message": "Hi", "job_ids": ["twelve"], "follow_up_question": null}', "job_ids.0:"),
        ('{"job_ids": [], "follow_up_question": null}', "message: Field required"),
    ],
    ids=["empty", "prose", "json-array", "blank-message", "id-not-int", "missing-message"],
)
def test_explains_why_a_reply_is_unusable(text: str, expected_problem: str) -> None:
    check = check_reply(text, KNOWN_JOB_IDS)

    assert not check.ok
    assert check.reply is None
    assert any(problem.startswith(expected_problem) for problem in check.problems), check.problems


def test_job_ids_no_tool_returned_are_flagged_but_the_reply_is_kept() -> None:
    check = check_reply(reply_json(job_ids=(12, 99)), KNOWN_JOB_IDS)

    assert not check.ok
    assert check.unknown_job_ids == (99,)
    assert check.reply is not None  # kept, so the loop can salvage it by dropping 99
    assert without_unknown_ids(check.reply, check.unknown_job_ids).job_ids == [12]


def test_reply_fields_are_normalised() -> None:
    reply = AgentReply.model_validate(
        {"message": "  Hi  ", "job_ids": [3, 3, 1, 3], "follow_up_question": "   ", "confidence": 0.9}
    )

    # Trimmed, duplicate ids dropped in order, blank question -> null, unknown keys ignored.
    assert reply == AgentReply(message="Hi", job_ids=[3, 1], follow_up_question=None)


def test_repair_instruction_lists_every_problem() -> None:
    text = repair_instruction(["message: Field required", "job_ids [99] did not appear"])

    assert text.startswith("Application note:")
    assert "- message: Field required\n- job_ids [99] did not appear" in text

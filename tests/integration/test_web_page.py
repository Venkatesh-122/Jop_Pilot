"""The web page and the endpoints it adds: the demo user, one job, save and remove."""

from __future__ import annotations

import httpx
import pytest

from jobpilot.config import Settings
from jobpilot.llm.fake_client import FakeLLMClient
from tests.integration.dataset import Dataset
from tests.integration.test_api import api_client

pytestmark = pytest.mark.db


def code(response: httpx.Response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


async def test_the_page_and_every_file_it_uses_are_served(test_settings: Settings) -> None:
    async with api_client(test_settings, FakeLLMClient([])) as client:
        page = await client.get("/")
        probe = await client.head("/")  # hosting platforms check a site this way
        script = await client.get("/static/app.js")
        style = await client.get("/static/style.css")
        icon = await client.get("/static/icon.svg")
        missing = await client.get("/static/nope.js")

    assert page.status_code == probe.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    for path in ("/static/app.js", "/static/style.css", "/static/icon.svg"):
        assert path in page.text
    assert [script.status_code, style.status_code, icon.status_code] == [200, 200, 200]
    # Browsers must check for a new version, or visitors keep the old page after a deploy.
    assert page.headers["cache-control"] == script.headers["cache-control"] == "no-cache"
    assert code(missing) == (404, "not_found")


async def test_demo_user_gives_the_page_its_user_id(test_settings: Settings, dataset: Dataset) -> None:
    async with api_client(test_settings, FakeLLMClient([])) as client:
        response = await client.get("/demo-user")

    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == dataset.user_id
    assert "Python" in body["skills"]
    assert "email" not in body


async def test_get_job_returns_the_full_posting(test_settings: Settings, dataset: Dataset) -> None:
    job_id = dataset.job_id("T-ML-HYD")
    async with api_client(test_settings, FakeLLMClient([])) as client:
        found = await client.get(f"/jobs/{job_id}")
        unknown = await client.get("/jobs/999999")

    assert found.status_code == 200
    assert found.json()["id"] == job_id
    assert found.json()["description"]
    assert code(unknown) == (404, "job_not_found")


async def test_save_and_remove_can_be_repeated_safely(test_settings: Settings, dataset: Dataset) -> None:
    saved_jobs = f"/users/{dataset.user_id}/saved-jobs"
    one_job = f"{saved_jobs}/{dataset.job_id('T-ML-HYD')}"
    async with api_client(test_settings, FakeLLMClient([])) as client:
        first = await client.put(one_job)
        second = await client.put(one_job)
        after_saving = await client.get(saved_jobs)
        removed = [(await client.delete(one_job)).status_code for _ in range(2)]
        after_removing = await client.get(saved_jobs)

    assert (first.status_code, first.json()["already_saved"]) == (200, False)
    assert (second.status_code, second.json()["already_saved"]) == (200, True)
    assert second.json()["saved_at"] == first.json()["saved_at"]
    assert after_saving.json()["total"] == 1
    assert removed == [204, 204]
    assert after_removing.json()["total"] == 0


async def test_saving_rejects_unknown_users_unknown_jobs_and_closed_jobs(
    test_settings: Settings, dataset: Dataset
) -> None:
    job_id = dataset.job_id("T-ML-HYD")
    saved_jobs = f"/users/{dataset.user_id}/saved-jobs"
    async with api_client(test_settings, FakeLLMClient([])) as client:
        unknown_user = await client.put(f"/users/999999/saved-jobs/{job_id}")
        unknown_user_remove = await client.delete(f"/users/999999/saved-jobs/{job_id}")
        unknown_job = await client.put(f"{saved_jobs}/999999")
        closed_job = await client.put(f"{saved_jobs}/{dataset.job_id('T-CLOSED')}")

    assert code(unknown_user) == code(unknown_user_remove) == (404, "user_not_found")
    assert code(unknown_job) == (404, "job_not_found")
    assert code(closed_job) == (409, "job_closed")

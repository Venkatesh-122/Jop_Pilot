"""The web page: plain HTML, CSS and JavaScript served by the API itself.

The page lives in `jobpilot/web/` and has no build step. Because the API and the page
share one address, the browser needs no CORS set-up and there is only one thing to deploy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from fastapi import APIRouter
from fastapi.responses import FileResponse
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

WEB_DIR: Final = Path(__file__).resolve().parents[2] / "web"
# "no-cache" means "check with the server before reusing your copy", so visitors get the
# new page right after a deploy. Unchanged files still cost only a tiny 304 response.
CACHE_HEADERS: Final = {"Cache-Control": "no-cache"}

router = APIRouter(include_in_schema=False)


@router.api_route("/", methods=["GET", "HEAD"])
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", headers=CACHE_HEADERS)


class WebFiles(StaticFiles):
    """The page's stylesheet, script and icon, sent with `CACHE_HEADERS`."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers.update(CACHE_HEADERS)
        return response

from pathlib import Path

from backend.main import app as api_app
from starlette.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.responses import PlainTextResponse

DIST = Path(__file__).resolve().parents[1] / "frontend-react" / "dist"
frontend = StaticFiles(directory=str(DIST), html=True)


async def app(scope, receive, send):
    path = scope.get("path", "")
    if (
        scope["type"] != "http"
        or path == "/api"
        or path.startswith("/api/")
        or path in {"/health", "/openapi.json", "/redoc", "/docs"}
        or path.startswith("/docs/")
    ):
        await api_app(scope, receive, send)
    else:
        try:
            await frontend(scope, receive, send)
        except HTTPException as exc:
            response = PlainTextResponse(
                str(exc.detail), status_code=exc.status_code, headers=exc.headers
            )
            await response(scope, receive, send)

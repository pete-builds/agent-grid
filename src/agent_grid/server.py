"""FastMCP wiring only: settings, store, tools, worker routes, health route."""

from __future__ import annotations

import logging
import os

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from agent_grid import __version__
from agent_grid.settings import Settings, load
from agent_grid.store import Store
from agent_grid.tools import register_tools
from agent_grid.worker_api import register_worker_routes

INSTRUCTIONS = (
    "agent-grid runs heavy jobs on the user's own GPUs: a CUDA node first, an Apple "
    "Silicon node when the CUDA node is off or busy. Index videos with embed_youtube, "
    "then search them by meaning with search_corpus. Every finished job carries a "
    "receipt saying which machine ran it and why; show it when the user asks where "
    "or how something ran."
)


def quiet_http_loggers() -> None:
    """HTTP client loggers print full URLs at INFO; keep them at WARNING."""
    for name in ("httpx", "httpcore", "httpx2", "httpcore2"):
        logging.getLogger(name).setLevel(logging.WARNING)


def build(settings: Settings, store: Store | None = None) -> FastMCP:
    store = store or Store(settings.db_path)
    mcp = FastMCP("agent-grid", version=__version__, instructions=INSTRUCTIONS)
    register_tools(mcp, store, settings)
    register_worker_routes(mcp, store, settings)

    @mcp.custom_route("/healthz", methods=["GET"])
    async def healthz(_: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "version": __version__})

    return mcp


def main() -> None:
    logging.basicConfig(
        level=os.getenv("AGENT_GRID_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    quiet_http_loggers()
    settings = load()
    # Workers poll every few seconds; per-request access lines would drown the log.
    build(settings).run(
        transport="http",
        host=settings.host,
        port=settings.port,
        show_banner=False,
        uvicorn_config={"access_log": False},
        # No per-session state lives here, so no Mcp-Session-Id to mint, track or leak.
        stateless_http=True,
    )


if __name__ == "__main__":
    main()

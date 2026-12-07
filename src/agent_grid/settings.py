"""Configuration from the environment. Validated once at startup."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    db_path: str
    # Streamable HTTP URL of a YouTube transcript MCP server exposing
    # fetch_transcript(url_or_id). Empty disables embed_youtube.
    youtube_mcp_url: str
    # Optional shared secret workers must send as "Authorization: Bearer <token>".
    # Empty means the worker routes are open to the local network.
    worker_token: str


def load() -> Settings:
    port_raw = os.getenv("AGENT_GRID_PORT", "8765")
    try:
        port = int(port_raw)
    except ValueError as exc:
        raise SystemExit(f"AGENT_GRID_PORT must be an integer, got {port_raw!r}") from exc
    return Settings(
        host=os.getenv("AGENT_GRID_HOST", "0.0.0.0"),
        port=port,
        db_path=os.getenv("AGENT_GRID_DB", "agent-grid.db"),
        youtube_mcp_url=os.getenv("AGENT_GRID_YOUTUBE_MCP_URL", "").strip(),
        worker_token=os.getenv("AGENT_GRID_WORKER_TOKEN", "").strip(),
    )

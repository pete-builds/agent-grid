"""Text sources. agent-grid does not fetch transcripts itself: it asks an existing
YouTube transcript MCP server, and only adds the GPU half (embedding and search).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx
from fastmcp import Client

_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_URL_ID = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/|/live/)([A-Za-z0-9_-]{11})")


class SourceError(Exception):
    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Transcript:
    video_id: str
    title: str
    transcript: str


def video_id(url_or_id: str) -> str | None:
    s = url_or_id.strip()
    if _ID.match(s):
        return s
    m = _URL_ID.search(s)
    return m.group(1) if m else None


async def fetch_youtube(mcp_url: str, vid: str) -> Transcript:
    """Fetch one transcript through the transcript MCP server's fetch_transcript tool."""
    try:
        async with Client(mcp_url, timeout=60) as client:
            res = await client.call_tool(
                "fetch_transcript", {"url_or_id": vid}, raise_on_error=False
            )
    except Exception as exc:  # connection refused, DNS, protocol errors
        raise SourceError(f"transcript server unreachable: {exc}", "UPSTREAM_DOWN") from exc

    text = "".join(getattr(b, "text", "") for b in res.content)
    try:
        body = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SourceError("transcript server returned non-JSON", "UPSTREAM_DOWN") from exc
    if "error" in body or res.is_error:
        raise SourceError(
            f"no transcript for {vid}: {body.get('error', 'unknown error')}",
            "NOT_FOUND" if body.get("code") == "NOT_FOUND" else "UPSTREAM_DOWN",
        )
    data = body.get("data", {})
    if not data.get("transcript"):
        raise SourceError(f"empty transcript for {vid}", "NOT_FOUND")
    return Transcript(vid, await _title(vid), data["transcript"])


async def _title(vid: str) -> str:
    """Best-effort title from YouTube's public oEmbed endpoint; falls back to the id."""
    try:
        async with httpx.AsyncClient(timeout=10) as http:
            r = await http.get(
                "https://www.youtube.com/oembed",
                params={"url": f"https://www.youtube.com/watch?v={vid}", "format": "json"},
            )
            if r.status_code == 200:
                return str(r.json().get("title") or vid)
    except (httpx.HTTPError, ValueError):
        pass
    return vid

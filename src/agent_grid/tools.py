"""The MCP tools. Every tool returns {"data": ...} or {"error", "code", "details"}."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

import numpy as np
from fastmcp import FastMCP
from pydantic import Field

from agent_grid import sources
from agent_grid.chunking import chunk_transcript
from agent_grid.models import DEFAULT_MODEL, MODELS
from agent_grid.placement import OFFLINE_AFTER_S
from agent_grid.settings import Settings
from agent_grid.store import Store
from agent_grid.worker_api import decode_vectors

MAX_VIDEOS = 10
POLL_S = 0.25


def err(message: str, code: str, **details: Any) -> dict[str, Any]:
    return {"error": message, "code": code, "details": details}


def _envelope(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "data": data,
            "error": {"type": "string"},
            "code": {
                "type": "string",
                "enum": [
                    "UPSTREAM_DOWN",
                    "AUTH_FAILED",
                    "INVALID_INPUT",
                    "NOT_FOUND",
                    "RATE_LIMITED",
                    "INTERNAL",
                ],
            },
            "details": {"type": "object"},
        },
    }


_RECEIPT = {
    "type": "object",
    "description": "Where a job ran and why: node, backend, device, placement_reason, model, "
    "items, queued_ms, run_ms, load_ms, total_ms, peak_mem_mb, mem_note.",
}
_OBJ = {"type": "object"}
_ARR_OBJ = {"type": "array", "items": _OBJ}

CORPUS = Annotated[
    str,
    Field(
        description="Corpus name: a bucket of documents searched together. Default 'default'.",
        min_length=1,
        max_length=64,
        pattern=r"^[a-z0-9][a-z0-9_-]*$",
    ),
]


def _node_status(row: dict[str, Any], now: float) -> str:
    if now - row["last_seen"] > OFFLINE_AFTER_S:
        return "offline"
    return "busy" if row["busy"] else "idle"


async def _wait(store: Store, job_ids: list[str], seconds: float) -> list[dict[str, Any]]:
    deadline = asyncio.get_running_loop().time() + max(0.0, seconds)
    while True:
        jobs = [store.job(j) for j in job_ids]
        if all(j and j["status"] in ("done", "failed") for j in jobs):
            return [j for j in jobs if j]
        if asyncio.get_running_loop().time() >= deadline:
            return [j for j in jobs if j]
        await asyncio.sleep(POLL_S)


def _job_summary(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job["id"],
        "status": job["status"],
        "error": job["error"],
        "receipt": job["receipt"],
    }


def register_tools(mcp: FastMCP, store: Store, settings: Settings) -> None:
    @mcp.tool(
        annotations={"idempotentHint": True, "openWorldHint": True},
        output_schema=_envelope(
            {
                "type": "object",
                "properties": {
                    "corpus": {"type": "string"},
                    "status": {"type": "string", "enum": ["done", "partial", "pending"]},
                    "videos": _ARR_OBJ,
                },
            }
        ),
    )
    async def embed_youtube(
        videos: Annotated[
            list[str],
            Field(
                description="YouTube URLs or 11-character video ids, 1 to 10 per call.",
                min_length=1,
                max_length=MAX_VIDEOS,
            ),
        ],
        corpus: CORPUS = "default",
        wait_seconds: Annotated[
            int,
            Field(description="How long to wait for the GPU before returning. Default 180.",
                  ge=0, le=900),
        ] = 180,
    ) -> dict[str, Any]:
        """Index YouTube videos for meaning-based search by embedding their transcripts on a GPU.

        Call this when the user wants to search, compare or ask questions across talks,
        keynotes or other videos, before calling search_corpus. Transcripts come from the
        configured transcript MCP server; the embedding runs on the best available GPU
        node (CUDA first, Apple Silicon when the CUDA node is off or busy). Not for a
        single quick summary of one video: fetch that transcript directly instead.
        Returns {"data": {"corpus", "status": "done"|"partial"|"pending", "videos": [{"video_id",
        "title", "chunks", "job_id", "status", "error", "receipt"}]}}. A pending video keeps
        running after the call returns; check it later with get_job. Idempotent:
        re-embedding a video replaces its earlier passages in that corpus.
        Example: embed_youtube(videos=["https://www.youtube.com/watch?v=jw_o0xr8MWU"],
        corpus="gtc").
        """
        if not settings.youtube_mcp_url:
            return err(
                "no transcript server configured (set AGENT_GRID_YOUTUBE_MCP_URL)",
                "INVALID_INPUT",
            )
        model = MODELS[DEFAULT_MODEL]
        out: list[dict[str, Any]] = []
        job_ids: list[str] = []
        for raw in dict.fromkeys(videos):
            vid = sources.video_id(raw)
            if vid is None:
                out.append({"video_id": None, "input": raw, "status": "failed",
                            "error": "not a YouTube URL or video id"})
                continue
            try:
                t = await sources.fetch_youtube(settings.youtube_mcp_url, vid)
            except sources.SourceError as exc:
                out.append({"video_id": vid, "status": "failed", "error": str(exc),
                            "code": exc.code})
                continue
            passages = chunk_transcript(t.transcript)
            job_id = store.create_job(
                "embed",
                {"model": model.name, "kind": "passage", "texts": [p.text for p in passages]},
                {
                    "purpose": "index",
                    "corpus": corpus,
                    "doc_id": f"yt:{vid}",
                    "title": t.title,
                    "url": f"https://www.youtube.com/watch?v={vid}",
                    "starts": [p.start_seconds for p in passages],
                },
                model.mem_mb,
            )
            job_ids.append(job_id)
            out.append({"video_id": vid, "title": t.title, "chunks": len(passages),
                        "job_id": job_id})

        if not job_ids:
            return err("no video could be fetched", "UPSTREAM_DOWN", videos=out)

        finished = {j["id"]: j for j in await _wait(store, job_ids, wait_seconds)}
        for item in out:
            job = finished.get(item.get("job_id", ""))
            if job:
                item.update({"status": job["status"], "error": job["error"],
                             "receipt": job["receipt"]})
        states = {i["status"] for i in out}
        status = "done" if states == {"done"} else "pending" if "queued" in states or \
            "running" in states else "partial"
        return {"data": {"corpus": corpus, "status": status, "videos": out}}

    @mcp.tool(
        annotations={"readOnlyHint": True, "idempotentHint": True},
        output_schema=_envelope(
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "corpus": {"type": "string"},
                    "hits": _ARR_OBJ,
                    "receipt": _RECEIPT,
                },
            }
        ),
    )
    async def search_corpus(
        query: Annotated[str, Field(description="What to look for, in plain words.",
                                    min_length=2, max_length=1000)],
        corpus: CORPUS = "default",
        top_k: Annotated[int, Field(description="Passages to return. Default 5.",
                                    ge=1, le=25)] = 5,
        wait_seconds: Annotated[int, Field(description="How long to wait for a GPU node to "
                                           "embed the query. Default 60.", ge=1, le=300)] = 60,
    ) -> dict[str, Any]:
        """Search an indexed corpus by meaning and return the best-matching passages.

        Call this when the user asks what was said about a topic across videos already
        indexed with embed_youtube, especially when exact keywords may not match ("what
        did Jensen say about memory bandwidth?"). The query is embedded on a GPU node,
        then ranked by cosine similarity. Not for corpora that were never indexed:
        call list_corpora to see what exists. Returns {"data": {"query", "corpus",
        "hits": [{"score", "title", "doc_id", "start_seconds", "url", "text"}],
        "receipt"}}; each url jumps to the passage's moment in the video.
        Read-only and safe to repeat. Example: search_corpus(query="NVLink bandwidth",
        corpus="gtc", top_k=3).
        """
        meta, matrix, models = store.corpus(corpus)
        if not meta:
            return err(f"corpus {corpus!r} is empty or does not exist", "NOT_FOUND",
                       corpora=[c["corpus"] for c in store.corpora()])
        if len(models) != 1:
            return err("corpus mixes embedding models; re-embed it", "INTERNAL",
                       models=sorted(models))
        model = MODELS.get(next(iter(models)))
        if model is None:
            return err("corpus was embedded with a model this server no longer offers",
                       "INTERNAL", models=sorted(models))

        job_id = store.create_job(
            "embed",
            {"model": model.name, "kind": "query", "texts": [model.query_prefix + query]},
            {"purpose": "query", "corpus": corpus},
            model.mem_mb,
        )
        job = (await _wait(store, [job_id], wait_seconds))[0]
        if job["status"] != "done":
            return err(
                f"no GPU node answered within {wait_seconds}s" if job["status"] in
                ("queued", "running") else f"query embedding failed: {job['error']}",
                "UPSTREAM_DOWN",
                job_id=job_id,
                nodes=[{"name": r["name"], "status": _node_status(r, store.clock())}
                       for r in store.workers()],
            )
        q = decode_vectors(job["result"], 1, model.dim)[0]
        scores = matrix @ q / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(q) + 1e-9)
        hits = []
        for i in np.argsort(-scores)[:top_k]:
            m = meta[int(i)]
            hits.append({
                "score": round(float(scores[i]), 4),
                "title": m["title"],
                "doc_id": m["doc_id"],
                "start_seconds": m["start_seconds"],
                "url": f"{m['url']}&t={m['start_seconds']}s" if "youtube.com" in m["url"]
                else m["url"],
                "text": m["text"],
            })
        return {"data": {"query": query, "corpus": corpus, "hits": hits,
                         "receipt": job["receipt"]}}

    @mcp.tool(
        annotations={"readOnlyHint": True, "idempotentHint": True},
        output_schema=_envelope(_OBJ),
    )
    async def get_job(
        job_id: Annotated[str, Field(description="Id returned by another tool, like "
                                     "'job_3f2a9c1b7d4e'.", pattern=r"^job_[0-9a-f]{12}$")],
    ) -> dict[str, Any]:
        """Check one offloaded job: its status and, once finished, its receipt.

        Call this when an earlier embed_youtube call returned status "pending" and the
        user wants to know whether it finished, or to see where a job ran and why.
        Returns {"data": {"job_id", "status": "queued"|"running"|"done"|"failed", "node",
        "placement_reason", "error", "receipt"}}. Read-only. Example:
        get_job(job_id="job_3f2a9c1b7d4e").
        """
        job = store.job(job_id)
        if job is None:
            return err(f"no job {job_id}", "NOT_FOUND")
        return {"data": {**_job_summary(job), "node": job["node"],
                         "placement_reason": job["placement_reason"]}}

    @mcp.tool(
        annotations={"readOnlyHint": True, "idempotentHint": True},
        output_schema=_envelope({"type": "object", "properties": {"nodes": _ARR_OBJ}}),
    )
    async def list_nodes() -> dict[str, Any]:
        """Show every GPU node: online or offline, busy or idle, and its free memory.

        Call this when the user asks what hardware is available, why a job ran where it
        did, or before a big job to see whether the CUDA node is up. Returns {"data":
        {"nodes": [{"name", "backend", "device", "status": "idle"|"busy"|"offline",
        "busy_reason", "mem_total_mb", "mem_free_mb", "last_seen_s_ago", "jobs_done"}]}}.
        Read-only. Example: list_nodes().
        """
        now = store.clock()
        nodes = [
            {
                "name": r["name"], "backend": r["backend"], "device": r["device"],
                "status": _node_status(r, now), "busy_reason": r["busy_reason"],
                "mem_total_mb": r["mem_total_mb"], "mem_free_mb": r["mem_free_mb"],
                "last_seen_s_ago": round(now - r["last_seen"], 1), "jobs_done": r["jobs_done"],
            }
            for r in store.workers()
        ]
        return {"data": {"nodes": nodes}}

    @mcp.tool(
        annotations={"readOnlyHint": True, "idempotentHint": True},
        output_schema=_envelope({"type": "object", "properties": {"corpora": _ARR_OBJ}}),
    )
    async def list_corpora() -> dict[str, Any]:
        """List the indexed corpora and the documents in each.

        Call this before search_corpus when you do not know which corpus holds the
        material, or when the user asks what has been indexed. Returns {"data":
        {"corpora": [{"corpus", "docs", "chunks", "models", "updated_unix",
        "titles": [{"doc_id", "title", "chunks"}]}]}}. Read-only. Example: list_corpora().
        """
        return {"data": {"corpora": store.corpora()}}

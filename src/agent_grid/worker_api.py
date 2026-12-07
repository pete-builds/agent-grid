"""HTTP routes the GPU workers call. Workers pull: they poll for a job, run it, and
post the result back. No worker opens a port, so a desktop PC can come and go.

    POST /v1/workers/poll        heartbeat + claim one job (or none)
    POST /v1/jobs/{job_id}/result  report a finished or failed job
"""

from __future__ import annotations

import base64
import hmac
import logging
from typing import Any

import numpy as np
from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from agent_grid.models import MODELS
from agent_grid.placement import BACKEND_RANK, decide
from agent_grid.settings import Settings
from agent_grid.store import Store

log = logging.getLogger("agent_grid.workers")

_WORKER_FIELDS = {
    "name": str,
    "backend": str,
    "device": str,
    "mem_total_mb": int,
    "mem_free_mb": int,
    "busy": bool,
    "busy_reason": str,
}


def _bad(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _authorized(request: Request, token: str) -> bool:
    if not token:
        return True
    got = request.headers.get("authorization", "")
    return hmac.compare_digest(got.encode(), f"Bearer {token}".encode())


def _worker(body: Any) -> dict[str, Any] | str:
    if not isinstance(body, dict):
        return "body must be a JSON object"
    out: dict[str, Any] = {}
    for key, typ in _WORKER_FIELDS.items():
        val = body.get(key, "" if typ is str else None)
        if typ is int and isinstance(val, bool) or not isinstance(val, typ):
            return f"field {key!r} must be {typ.__name__}"
        out[key] = val
    if out["backend"] not in BACKEND_RANK:
        return f"backend must be one of {sorted(BACKEND_RANK)}"
    if not out["name"] or len(out["name"]) > 64:
        return "name must be 1-64 characters"
    return out


def decode_vectors(result: dict[str, Any], n: int, dim: int) -> np.ndarray:
    raw = base64.b64decode(result["vectors_b64"], validate=True)
    arr = np.frombuffer(raw, dtype="<f4")
    if arr.size != n * dim:
        raise ValueError(f"expected {n}x{dim} floats, got {arr.size}")
    arr = arr.reshape(n, dim)
    if not np.isfinite(arr).all():
        raise ValueError("vectors contain NaN or infinity")
    return arr


def register_worker_routes(mcp: FastMCP, store: Store, settings: Settings) -> None:
    @mcp.custom_route("/v1/workers/poll", methods=["POST"])
    async def poll(request: Request) -> JSONResponse:
        if not _authorized(request, settings.worker_token):
            return _bad("unauthorized", 401)
        try:
            parsed = _worker(await request.json())
        except ValueError:
            return _bad("body must be JSON")
        if isinstance(parsed, str):
            return _bad(parsed)
        store.upsert_worker(parsed)
        rows = store.workers()
        me = next(store.view(r) for r in rows if r["name"] == parsed["name"])
        others = [store.view(r) for r in rows if r["name"] != parsed["name"]]
        job = store.claim(me.name, lambda mem: decide(mem, me, others, store.clock()))
        if job is None:
            return JSONResponse({"job": None})
        log.info("job %s -> %s: %s", job["id"], me.name, job["placement_reason"])
        return JSONResponse(
            {"job": {"id": job["id"], "kind": job["kind"], "payload": job["payload"]}}
        )

    @mcp.custom_route("/v1/jobs/{job_id}/result", methods=["POST"])
    async def result(request: Request) -> JSONResponse:
        if not _authorized(request, settings.worker_token):
            return _bad("unauthorized", 401)
        job_id = request.path_params["job_id"]
        try:
            body = await request.json()
        except ValueError:
            return _bad("body must be JSON")
        if not isinstance(body, dict) or not isinstance(body.get("worker"), str):
            return _bad("body needs a worker name")
        job = store.job(job_id)
        if job is None:
            return _bad("unknown job", 404)

        ok = bool(body.get("ok"))
        error = str(body.get("error") or "")[:2000] or None
        res = body.get("result") if ok else None
        vectors = None
        if ok:
            payload = job["payload"]
            model = MODELS.get(payload.get("model", ""))
            try:
                if model is None:
                    raise ValueError("job names an unknown model")
                vectors = decode_vectors(res or {}, len(payload["texts"]), model.dim)
            except (ValueError, KeyError, TypeError) as exc:
                ok, error, res = False, f"worker returned bad vectors: {exc}", None

        raw_receipt = body.get("receipt")
        worker_receipt: dict[str, Any] = raw_receipt if isinstance(raw_receipt, dict) else {}
        receipt = build_receipt(job, worker_receipt, store.clock())
        done = store.finish(job_id, body["worker"], ok, res, error, receipt)
        if done is None:
            return _bad("job is not running on this worker", 409)

        meta = job["meta"]
        if ok and meta.get("purpose") == "index" and vectors is not None:
            store.replace_doc(
                meta["corpus"],
                meta["doc_id"],
                meta["title"],
                meta["url"],
                job["payload"]["model"],
                meta["starts"],
                job["payload"]["texts"],
                vectors,
            )
        log.info("job %s finished on %s ok=%s", job_id, body["worker"], ok)
        return JSONResponse({"ok": True})


def build_receipt(job: dict[str, Any], worker: dict[str, Any], now: float) -> dict[str, Any]:
    """What ran where, why, and what it cost. Times in milliseconds."""
    created, claimed = job["created"], job["claimed"] or now

    def num(key: str) -> float | None:
        v = worker.get(key)
        return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None

    return {
        "job_id": job["id"],
        "node": job["node"],
        "backend": str(worker.get("backend", ""))[:16],
        "device": str(worker.get("device", ""))[:120],
        "placement_reason": job["placement_reason"],
        "model": job["payload"].get("model"),
        "items": len(job["payload"].get("texts", [])),
        "queued_ms": round((claimed - created) * 1000),
        "run_ms": num("run_ms"),
        "load_ms": num("load_ms"),
        "total_ms": round((now - created) * 1000),
        "peak_mem_mb": num("peak_mem_mb"),
        "mem_note": str(worker.get("mem_note", ""))[:200],
    }

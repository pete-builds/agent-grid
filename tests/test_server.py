"""End to end in one process: MCP tools through an in-memory client, and a real
Worker loop talking to the worker routes through a test HTTP client.
"""

from __future__ import annotations

import asyncio
import base64

import numpy as np
import pytest
from fastmcp import Client
from starlette.testclient import TestClient

from agent_grid import sources
from agent_grid.models import DEFAULT_MODEL, MODELS
from agent_grid.server import build
from agent_grid.settings import Settings
from agent_grid.store import Store
from agent_grid_worker.device import Status
from agent_grid_worker.worker import Worker

DIM = MODELS[DEFAULT_MODEL].dim


def settings(**kw):
    base = dict(host="127.0.0.1", port=0, db_path=":memory:", youtube_mcp_url="",
                worker_token="")
    return Settings(**{**base, **kw})


class FakeDevice:
    backend = "cpu"

    def __init__(self, backend="cuda", busy=False):
        self.backend = backend
        self.busy = busy

    def status(self):
        return Status(self.backend, "Fake GPU", 12282, 11000, self.busy,
                      "game.exe using 6000 MB" if self.busy else "")


class FakeEmbedder:
    """Maps text to a one-hot vector keyed by the first digit it contains."""

    def run(self, payload):
        vecs = np.zeros((len(payload["texts"]), DIM), dtype="<f4")
        for i, t in enumerate(payload["texts"]):
            digits = [c for c in t if c.isdigit()]
            vecs[i, int(digits[0]) if digits else 0] = 1.0
        return ({"dim": DIM, "vectors_b64": base64.b64encode(vecs.tobytes()).decode()},
                {"run_ms": 1.5, "load_ms": 0.0, "peak_mem_mb": 512.0, "mem_note": "fake"})


@pytest.fixture
def grid():
    store = Store(":memory:")
    mcp = build(settings(), store)
    http = TestClient(mcp.http_app())
    return mcp, store, http


def make_worker(http, name="pc", backend="cuda", busy=False):
    w = Worker("http://test", name, "", FakeDevice(backend, busy))
    w.http = http
    w.embedder = FakeEmbedder()
    return w


def index_doc(store, texts, starts):
    return store.create_job(
        "embed", {"model": DEFAULT_MODEL, "kind": "passage", "texts": texts},
        {"purpose": "index", "corpus": "gtc", "doc_id": "yt:abcdefghijk", "title": "Keynote",
         "url": "https://www.youtube.com/watch?v=abcdefghijk", "starts": starts},
        1500,
    )


def test_worker_indexes_a_document_and_receipt_records_placement(grid):
    mcp, store, http = grid
    job_id = index_doc(store, ["zero", "one 1", "two 2"], [0, 30, 60])
    assert make_worker(http).once() is True
    job = store.job(job_id)
    assert job["status"] == "done"
    r = job["receipt"]
    assert r["node"] == "pc" and r["backend"] == "cuda" and r["peak_mem_mb"] == 512.0
    assert "preferred node" in r["placement_reason"]
    assert store.corpora()[0]["chunks"] == 3


async def test_search_ranks_by_meaning_and_links_to_the_moment(grid):
    mcp, store, http = grid
    worker = make_worker(http)
    index_doc(store, ["zero", "one 1", "two 2"], [0, 30, 60])
    await asyncio.to_thread(worker.once)

    async def answer():
        while not await asyncio.to_thread(worker.once):
            await asyncio.sleep(0.05)

    async with Client(mcp) as c:
        task = asyncio.create_task(answer())
        res = await c.call_tool("search_corpus", {"query": "about 2", "corpus": "gtc",
                                                  "top_k": 1})
        await task
    data = res.structured_content["data"]
    assert data["hits"][0]["start_seconds"] == 60
    assert data["hits"][0]["url"].endswith("&t=60s")
    assert data["receipt"]["node"] == "pc"


def test_mac_takes_over_when_pc_is_busy_and_says_why(grid):
    mcp, store, http = grid
    make_worker(http, "pc", "cuda", busy=True).once()
    job_id = index_doc(store, ["one 1"], [0])
    assert make_worker(http, "mac", "mps").once() is True
    reason = store.job(job_id)["receipt"]["placement_reason"]
    assert reason.startswith("fallback to mac (mps)") and "game.exe" in reason


def test_mac_leaves_job_for_idle_pc(grid):
    mcp, store, http = grid
    make_worker(http, "pc", "cuda").once()  # registers, queue empty
    job_id = index_doc(store, ["one 1"], [0])
    assert make_worker(http, "mac", "mps").once() is False
    assert store.job(job_id)["status"] == "queued"


def test_bad_vectors_fail_the_job_instead_of_poisoning_the_corpus(grid):
    mcp, store, http = grid
    job_id = index_doc(store, ["a", "b"], [0, 1])
    claim = http.post("/v1/workers/poll", json={
        "name": "pc", "backend": "cuda", "device": "x", "mem_total_mb": 1, "mem_free_mb": 9999,
        "busy": False, "busy_reason": ""}).json()
    assert claim["job"]["id"] == job_id
    short = base64.b64encode(np.zeros(5, dtype="<f4").tobytes()).decode()
    http.post(f"/v1/jobs/{job_id}/result",
              json={"worker": "pc", "ok": True, "result": {"vectors_b64": short}})
    job = store.job(job_id)
    assert job["status"] == "failed" and "bad vectors" in job["error"]
    assert store.corpora() == []


def test_result_from_another_worker_is_refused(grid):
    mcp, store, http = grid
    job_id = index_doc(store, ["a"], [0])
    make_worker(http, "pc").http.post("/v1/workers/poll", json={
        "name": "pc", "backend": "cuda", "device": "x", "mem_total_mb": 1, "mem_free_mb": 9999,
        "busy": False, "busy_reason": ""})
    r = http.post(f"/v1/jobs/{job_id}/result", json={"worker": "intruder", "ok": False})
    assert r.status_code == 409


def test_poll_rejects_unknown_backend(grid):
    _, _, http = grid
    r = http.post("/v1/workers/poll", json={"name": "x", "backend": "tpu", "device": "",
                                            "mem_total_mb": 1, "mem_free_mb": 1,
                                            "busy": False, "busy_reason": ""})
    assert r.status_code == 400


def test_worker_token_is_enforced_when_set():
    store = Store(":memory:")
    http = TestClient(build(settings(worker_token="s3cret"), store).http_app())
    body = {"name": "x", "backend": "cuda", "device": "", "mem_total_mb": 1,
            "mem_free_mb": 1, "busy": False, "busy_reason": ""}
    assert http.post("/v1/workers/poll", json=body).status_code == 401
    ok = http.post("/v1/workers/poll", json=body, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200


async def test_embed_youtube_without_transcript_server_is_invalid_input(grid):
    mcp, *_ = grid
    async with Client(mcp) as c:
        res = await c.call_tool("embed_youtube", {"videos": ["jw_o0xr8MWU"]})
    assert res.structured_content["code"] == "INVALID_INPUT"


async def test_embed_youtube_queues_and_returns_pending_when_no_gpu(monkeypatch):
    store = Store(":memory:")
    mcp = build(settings(youtube_mcp_url="http://transcripts/mcp"), store)

    async def fake_fetch(url, vid):
        return sources.Transcript(vid, "GTC", "[0:00] hello world\n[0:05] more words")

    monkeypatch.setattr(sources, "fetch_youtube", fake_fetch)
    async with Client(mcp) as c:
        res = await c.call_tool("embed_youtube", {
            "videos": ["https://www.youtube.com/watch?v=jw_o0xr8MWU", "not a video"],
            "corpus": "gtc", "wait_seconds": 0})
    data = res.structured_content["data"]
    assert data["status"] == "pending"
    ok, bad = data["videos"]
    assert ok["video_id"] == "jw_o0xr8MWU" and ok["status"] == "queued"
    assert bad["status"] == "failed"


async def test_search_unknown_corpus_is_not_found(grid):
    mcp, *_ = grid
    async with Client(mcp) as c:
        res = await c.call_tool("search_corpus", {"query": "anything", "corpus": "nope"})
    assert res.structured_content["code"] == "NOT_FOUND"


async def test_descriptions_carry_when_to_call_return_shape_and_example(grid):
    mcp, *_ = grid
    async with Client(mcp) as c:
        tools = {t.name: t for t in await c.list_tools()}
    assert sorted(tools) == ["embed_youtube", "get_job", "list_corpora", "list_nodes",
                             "search_corpus"]
    for t in tools.values():
        assert "Call this" in t.description, t.name
        assert '{"data"' in t.description, t.name
        assert "Example:" in t.description, t.name

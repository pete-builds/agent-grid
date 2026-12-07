"""SQLite state for the control plane: workers, jobs, and indexed corpora.

One process owns the database. Every public method takes the lock, so the MCP
tools (async, on the event loop) and the worker routes can share one connection.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

import numpy as np

from agent_grid.placement import WorkerView

# A claimed job whose worker goes quiet this long is put back in the queue.
LEASE_S = 600.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS workers (
    name TEXT PRIMARY KEY, backend TEXT NOT NULL, device TEXT NOT NULL,
    mem_total_mb INTEGER NOT NULL, mem_free_mb INTEGER NOT NULL,
    busy INTEGER NOT NULL, busy_reason TEXT NOT NULL, last_seen REAL NOT NULL,
    jobs_done INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL,
    payload TEXT NOT NULL, meta TEXT NOT NULL, mem_mb INTEGER NOT NULL,
    created REAL NOT NULL, claimed REAL, finished REAL, lease_until REAL,
    node TEXT, placement_reason TEXT, result TEXT, error TEXT, receipt TEXT
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, created);
CREATE TABLE IF NOT EXISTS docs (
    corpus TEXT NOT NULL, doc_id TEXT NOT NULL, title TEXT NOT NULL,
    url TEXT NOT NULL, model TEXT NOT NULL, n_chunks INTEGER NOT NULL,
    updated REAL NOT NULL, PRIMARY KEY (corpus, doc_id)
);
CREATE TABLE IF NOT EXISTS chunks (
    corpus TEXT NOT NULL, doc_id TEXT NOT NULL, idx INTEGER NOT NULL,
    start_seconds INTEGER NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL,
    PRIMARY KEY (corpus, doc_id, idx)
);
"""


class Store:
    def __init__(self, path: str, clock: Callable[[], float] = time.time) -> None:
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        self._lock = threading.Lock()
        self.clock = clock

    # workers -------------------------------------------------------------

    def upsert_worker(self, w: dict[str, Any]) -> None:
        with self._lock, self._db:
            self._db.execute(
                """INSERT INTO workers (name, backend, device, mem_total_mb, mem_free_mb,
                       busy, busy_reason, last_seen)
                   VALUES (:name, :backend, :device, :mem_total_mb, :mem_free_mb,
                       :busy, :busy_reason, :now)
                   ON CONFLICT(name) DO UPDATE SET backend=excluded.backend,
                       device=excluded.device, mem_total_mb=excluded.mem_total_mb,
                       mem_free_mb=excluded.mem_free_mb, busy=excluded.busy,
                       busy_reason=excluded.busy_reason, last_seen=excluded.last_seen""",
                {**w, "busy": int(bool(w["busy"])), "now": self.clock()},
            )

    def workers(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM workers ORDER BY name").fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def view(row: dict[str, Any]) -> WorkerView:
        return WorkerView(
            name=row["name"],
            backend=row["backend"],
            mem_free_mb=row["mem_free_mb"],
            busy=bool(row["busy"]),
            busy_reason=row["busy_reason"],
            last_seen=row["last_seen"],
        )

    # jobs ----------------------------------------------------------------

    def create_job(
        self, kind: str, payload: dict[str, Any], meta: dict[str, Any], mem_mb: int
    ) -> str:
        job_id = "job_" + uuid.uuid4().hex[:12]
        with self._lock, self._db:
            self._db.execute(
                """INSERT INTO jobs (id, kind, status, payload, meta, mem_mb, created)
                   VALUES (?, ?, 'queued', ?, ?, ?, ?)""",
                (job_id, kind, json.dumps(payload), json.dumps(meta), mem_mb, self.clock()),
            )
        return job_id

    def claim(
        self, worker: str, decide: Callable[[int], tuple[bool, str]]
    ) -> dict[str, Any] | None:
        """Give `worker` the oldest queued job that `decide(mem_mb)` lets it take."""
        now = self.clock()
        with self._lock, self._db:
            self._db.execute(
                """UPDATE jobs SET status='queued', node=NULL, claimed=NULL, lease_until=NULL
                   WHERE status='running' AND lease_until < ?""",
                (now,),
            )
            rows = self._db.execute(
                "SELECT id, mem_mb FROM jobs WHERE status='queued' ORDER BY created"
            ).fetchall()
            for row in rows:
                ok, reason = decide(row["mem_mb"])
                if not ok:
                    continue
                self._db.execute(
                    """UPDATE jobs SET status='running', node=?, placement_reason=?,
                           claimed=?, lease_until=? WHERE id=?""",
                    (worker, reason, now, now + LEASE_S, row["id"]),
                )
                job = self._db.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone()
                return _job(job)
        return None

    def finish(
        self,
        job_id: str,
        worker: str,
        ok: bool,
        result: dict[str, Any] | None,
        error: str | None,
        receipt: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Record a worker's answer. Returns the job, or None if it was not this worker's."""
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT * FROM jobs WHERE id=? AND status='running' AND node=?",
                (job_id, worker),
            ).fetchone()
            if row is None:
                return None
            self._db.execute(
                """UPDATE jobs SET status=?, finished=?, result=?, error=?, receipt=?,
                       lease_until=NULL WHERE id=?""",
                (
                    "done" if ok else "failed",
                    self.clock(),
                    json.dumps(result) if result is not None else None,
                    error,
                    json.dumps(receipt),
                    job_id,
                ),
            )
            self._db.execute(
                "UPDATE workers SET jobs_done = jobs_done + 1 WHERE name=?", (worker,)
            )
            return _job(self._db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return _job(row) if row else None

    # corpora -------------------------------------------------------------

    def replace_doc(
        self,
        corpus: str,
        doc_id: str,
        title: str,
        url: str,
        model: str,
        starts: list[int],
        texts: list[str],
        vectors: np.ndarray,
    ) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM chunks WHERE corpus=? AND doc_id=?", (corpus, doc_id))
            self._db.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (corpus, doc_id, i, starts[i], texts[i], vectors[i].astype("<f4").tobytes())
                    for i in range(len(texts))
                ],
            )
            self._db.execute(
                """INSERT OR REPLACE INTO docs VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (corpus, doc_id, title, url, model, len(texts), self.clock()),
            )

    def corpus(self, corpus: str) -> tuple[list[dict[str, Any]], np.ndarray, set[str]]:
        """Return (chunk rows, matrix of vectors, models used) for one corpus."""
        with self._lock:
            rows = self._db.execute(
                """SELECT c.doc_id, c.idx, c.start_seconds, c.text, c.vector,
                          d.title, d.url, d.model
                   FROM chunks c JOIN docs d USING (corpus, doc_id)
                   WHERE c.corpus=? ORDER BY c.doc_id, c.idx""",
                (corpus,),
            ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32), set()
        matrix = np.stack([np.frombuffer(r["vector"], dtype="<f4") for r in rows])
        meta = [{k: r[k] for k in r.keys() if k != "vector"} for r in rows]
        return meta, matrix, {r["model"] for r in rows}

    def corpora(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                """SELECT corpus, COUNT(*) AS docs, SUM(n_chunks) AS chunks,
                          GROUP_CONCAT(DISTINCT model) AS models, MAX(updated) AS updated
                   FROM docs GROUP BY corpus ORDER BY corpus"""
            ).fetchall()
            docs = self._db.execute(
                "SELECT corpus, doc_id, title, n_chunks FROM docs ORDER BY corpus, title"
            ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "corpus": r["corpus"],
                    "docs": r["docs"],
                    "chunks": r["chunks"],
                    "models": (r["models"] or "").split(","),
                    "updated_unix": r["updated"],
                    "titles": [
                        {"doc_id": d["doc_id"], "title": d["title"], "chunks": d["n_chunks"]}
                        for d in docs
                        if d["corpus"] == r["corpus"]
                    ],
                }
            )
        return out


def _job(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for key in ("payload", "meta", "result", "receipt"):
        if d.get(key):
            d[key] = json.loads(d[key])
    return d

"""Where a job runs, and why. Pure functions: no I/O, so every rule is unit-tested.

Workers pull. When a worker asks for work, the control plane decides whether this
worker should take a given job, or leave it for a better node. Preference order is
CUDA, then Apple Silicon (MPS), then CPU. A worker below the top of the order only
takes a job when every better node is offline, busy, or short of memory, and the
reason it was allowed to is recorded on the job's receipt.
"""

from __future__ import annotations

from dataclasses import dataclass

BACKEND_RANK = {"cuda": 0, "mps": 1, "cpu": 2}

# A worker that has not polled for this long is treated as offline.
OFFLINE_AFTER_S = 20.0


@dataclass(frozen=True)
class WorkerView:
    name: str
    backend: str
    mem_free_mb: int
    busy: bool
    busy_reason: str
    last_seen: float  # unix seconds


def _rank(backend: str) -> int:
    return BACKEND_RANK.get(backend, len(BACKEND_RANK))


def _ago(seconds: float) -> str:
    if seconds < 120:
        return f"{int(seconds)}s ago"
    if seconds < 7200:
        return f"{int(seconds // 60)}m ago"
    return f"{seconds / 3600:.1f}h ago"


def decide(
    job_mem_mb: int,
    me: WorkerView,
    others: list[WorkerView],
    now: float,
) -> tuple[bool, str]:
    """Return (claim, reason) for worker `me` and one queued job.

    `others` is every other registered worker. `reason` explains a claim in plain
    words for the receipt, or explains a refusal for the logs.
    """
    if me.busy:
        return False, f"{me.name} is busy ({me.busy_reason or 'in use'})"
    if job_mem_mb > me.mem_free_mb:
        return False, f"{me.name} has {me.mem_free_mb} MB free, job needs {job_mem_mb} MB"

    better = sorted(
        (w for w in others if _rank(w.backend) < _rank(me.backend)),
        key=lambda w: (_rank(w.backend), w.name),
    )
    why_not: list[str] = []
    for w in better:
        age = now - w.last_seen
        if age > OFFLINE_AFTER_S:
            why_not.append(f"{w.name} ({w.backend}) offline, last seen {_ago(age)}")
        elif w.busy:
            why_not.append(f"{w.name} ({w.backend}) busy: {w.busy_reason or 'in use'}")
        elif job_mem_mb > w.mem_free_mb:
            why_not.append(f"{w.name} ({w.backend}) short of memory ({w.mem_free_mb} MB free)")
        else:
            return False, f"left for {w.name} ({w.backend}), which is online and idle"

    if why_not:
        return True, "fallback to " + f"{me.name} ({me.backend}): " + "; ".join(why_not)
    if _rank(me.backend) == 0:
        return True, f"{me.name} ({me.backend}) is the preferred node and is idle"
    return True, f"{me.name} ({me.backend}) is the best node registered"

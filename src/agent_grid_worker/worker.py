"""Pull loop: report status, take a job if the control plane offers one, run it,
post the result with a receipt. Only job kinds and models on the fixed menu run.
"""

from __future__ import annotations

import base64
import logging
import os
import signal
import socket
import sys
import time
from typing import Any

import httpx
import numpy as np

from agent_grid.models import MODELS
from agent_grid_worker.device import Device, pick_backend

log = logging.getLogger("agent_grid_worker")

IDLE_POLL_S = 2.0
ERROR_BACKOFF_S = 5.0
BATCH = int(os.getenv("AGENT_GRID_BATCH", "64"))


class Embedder:
    def __init__(self, device: Device) -> None:
        self.device = device
        self._models: dict[str, Any] = {}

    def run(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        name = payload.get("model")
        if not isinstance(name, str) or name not in MODELS:
            raise ValueError(f"model {name!r} is not on this worker's menu")
        texts = payload.get("texts")
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise ValueError("payload.texts must be a list of strings")

        load_ms = 0.0
        if name not in self._models:
            from sentence_transformers import SentenceTransformer

            t0 = time.perf_counter()
            self._models[name] = SentenceTransformer(name, device=self.device.backend)
            load_ms = (time.perf_counter() - t0) * 1000
        model = self._models[name]

        self.device.reset_peak()
        t0 = time.perf_counter()
        vecs = model.encode(texts, batch_size=BATCH, convert_to_numpy=True,
                            normalize_embeddings=True, show_progress_bar=False)
        if self.device.backend == "cuda":
            import torch

            torch.cuda.synchronize()
        run_ms = (time.perf_counter() - t0) * 1000
        peak, note = self.device.peak()
        arr = np.ascontiguousarray(vecs, dtype="<f4")
        result = {"dim": int(arr.shape[1]),
                  "vectors_b64": base64.b64encode(arr.tobytes()).decode()}
        receipt = {"run_ms": round(run_ms, 1), "load_ms": round(load_ms, 1),
                   "peak_mem_mb": round(peak, 1) if peak is not None else None,
                   "mem_note": note}
        return result, receipt


class Worker:
    def __init__(self, url: str, name: str, token: str, device: Device) -> None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.http = httpx.Client(base_url=url.rstrip("/"), headers=headers, timeout=60)
        self.name = name
        self.device = device
        self.embedder = Embedder(device)
        self.stopping = False

    def once(self) -> bool:
        """Poll once. Returns True if a job ran."""
        status = self.device.status()
        r = self.http.post("/v1/workers/poll", json=status.as_dict(self.name))
        r.raise_for_status()
        job = r.json().get("job")
        if not job:
            return False
        base = {"backend": status.backend, "device": status.device}
        log.info("running %s (%s, %d items)", job["id"], job["kind"],
                 len(job["payload"].get("texts", [])))
        try:
            if job["kind"] != "embed":
                raise ValueError(f"job kind {job['kind']!r} is not on this worker's menu")
            result, receipt = self.embedder.run(job["payload"])
            body = {"worker": self.name, "ok": True, "result": result,
                    "receipt": {**base, **receipt}}
        except Exception as exc:  # report every failure instead of dying
            log.exception("job %s failed", job["id"])
            body = {"worker": self.name, "ok": False, "error": f"{type(exc).__name__}: {exc}",
                    "receipt": base}
        self.http.post(f"/v1/jobs/{job['id']}/result", json=body).raise_for_status()
        return True

    def loop(self) -> None:
        while not self.stopping:
            try:
                ran = self.once()
            except httpx.HTTPError as exc:
                log.warning("control plane unreachable: %s", exc)
                time.sleep(ERROR_BACKOFF_S)
                continue
            if not ran:
                time.sleep(IDLE_POLL_S)


def main() -> None:
    logging.basicConfig(level=os.getenv("AGENT_GRID_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    url = os.getenv("AGENT_GRID_URL", "").strip()
    if not url:
        sys.exit("set AGENT_GRID_URL to the control plane, e.g. http://controlplane:8765")
    name = os.getenv("AGENT_GRID_NODE", "").strip() or socket.gethostname().split(".")[0]
    device = Device(pick_backend())
    worker = Worker(url, name, os.getenv("AGENT_GRID_WORKER_TOKEN", "").strip(), device)

    def stop(*_: object) -> None:
        worker.stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    s = device.status()
    log.info("worker %s up: %s on %s, %d/%d MB free", name, s.backend, s.device,
             s.mem_free_mb, s.mem_total_mb)
    worker.loop()


if __name__ == "__main__":
    main()

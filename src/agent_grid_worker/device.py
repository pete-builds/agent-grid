"""What this machine's accelerator is, how much memory it has free, and whether a
person is using it. Torch is imported lazily so `--help` and tests stay light.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

import httpx

MB = 1024 * 1024


@dataclass
class Status:
    backend: str
    device: str
    mem_total_mb: int
    mem_free_mb: int
    busy: bool
    busy_reason: str

    def as_dict(self, name: str) -> dict[str, Any]:
        return {"name": name, **self.__dict__}


def pick_backend() -> str:
    forced = os.getenv("AGENT_GRID_BACKEND", "").strip()
    if forced:
        return forced
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _nvidia_foreign_apps() -> list[tuple[str, int]]:
    """Compute processes on the GPU that are not this worker: (name, used MB)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    me = os.getpid()
    apps = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3 or not parts[0].isdigit() or int(parts[0]) == me:
            continue
        used = int(parts[2]) if parts[2].isdigit() else 0
        apps.append((os.path.basename(parts[1]), used))
    return apps


def _nvidia_util() -> int | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip().splitlines()
        return int(out[0]) if out and out[0].isdigit() else None
    except (subprocess.SubprocessError, OSError):
        return None


def _ollama_vram_mb(url: str) -> int:
    """Metal memory held by models Ollama has loaded. Torch cannot see it."""
    try:
        r = httpx.get(f"{url.rstrip('/')}/api/ps", timeout=2)
        r.raise_for_status()
        return sum(int(m.get("size_vram", 0)) for m in r.json().get("models", [])) // MB
    except (httpx.HTTPError, ValueError):
        return 0


def _mac_chip() -> str:
    try:
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, timeout=3, check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return platform.machine()


class Device:
    def __init__(self, backend: str) -> None:
        self.backend = backend
        # A foreign process holding at least this much VRAM, or GPU load above
        # this percent while the worker is idle, means a person is using the PC.
        self.busy_mb = int(os.getenv("AGENT_GRID_BUSY_MB", "1024"))
        self.busy_util = int(os.getenv("AGENT_GRID_BUSY_UTIL", "50"))
        self.ollama_url = os.getenv("AGENT_GRID_OLLAMA_URL", "http://127.0.0.1:11434")

    def status(self) -> Status:
        if self.backend == "cuda":
            return self._cuda()
        if self.backend == "mps":
            return self._mps()
        return Status("cpu", platform.processor() or platform.machine(), 0, 8192, False, "")

    def _cuda(self) -> Status:
        import torch

        free, total = torch.cuda.mem_get_info()
        busy, reason = False, ""
        heavy = [(n, mb) for n, mb in _nvidia_foreign_apps() if mb >= self.busy_mb]
        if heavy:
            busy, reason = True, ", ".join(f"{n} using {mb} MB" for n, mb in heavy)
        else:
            util = _nvidia_util()
            if util is not None and util >= self.busy_util:
                busy, reason = True, f"GPU {util}% utilized by another process"
        return Status("cuda", torch.cuda.get_device_name(0), total // MB, free // MB, busy,
                      reason)

    def _mps(self) -> Status:
        import torch

        total = torch.mps.recommended_max_memory() // MB
        used = torch.mps.driver_allocated_memory() // MB + _ollama_vram_mb(self.ollama_url)
        return Status("mps", _mac_chip(), total, max(0, total - used), False, "")

    def reset_peak(self) -> None:
        if self.backend == "cuda":
            import torch

            torch.cuda.reset_peak_memory_stats()

    def peak(self) -> tuple[float | None, str]:
        """Peak memory for the last job, and what the number means on this backend."""
        import torch

        if self.backend == "cuda":
            return torch.cuda.max_memory_allocated() / MB, "torch peak allocated on the GPU"
        if self.backend == "mps":
            return (torch.mps.driver_allocated_memory() / MB,
                    "Metal driver allocation after the run (MPS has no peak counter)")
        return None, "not measured on CPU"

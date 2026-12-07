"""Docker HEALTHCHECK: GET /healthz. Never probes /mcp, which creates a transport per hit."""

from __future__ import annotations

import os
import sys
import urllib.request


def main() -> int:
    port = os.getenv("AGENT_GRID_PORT", "8765")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=4) as r:
            return 0 if r.status == 200 else 1
    except OSError:
        return 1


if __name__ == "__main__":
    sys.exit(main())

# The control plane only: no torch, no GPU. Workers run on the GPU machines.
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS builder

WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# Every transitive wheel is verified against the sha256 recorded in the lockfile.
# Regenerate with:
#   uv pip compile pyproject.toml -o requirements.lock --generate-hashes --universal --python-version 3.13
COPY requirements.lock ./
RUN pip install --require-hashes --prefix=/install -r requirements.lock

# The package itself, --no-deps: the lockfile already supplied the closure.
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN pip install --no-deps --prefix=/install .

FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

# The slim tag lags the Debian security archive. ADD keys the cache on that file's
# content, so the upgrade reruns whenever Debian publishes a security update.
ADD https://deb.debian.org/debian-security/dists/trixie-security/Release /tmp/debian-security-release
RUN apt-get update && apt-get upgrade -y \
    && rm -rf /tmp/debian-security-release /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    FASTMCP_CHECK_FOR_UPDATES=off \
    AGENT_GRID_DB=/data/agent-grid.db AGENT_GRID_PORT=8765

RUN groupadd --system --gid 1000 grid \
    && useradd --system --uid 1000 --gid 1000 --no-create-home --shell /usr/sbin/nologin grid \
    && mkdir /data && chown grid:grid /data

COPY --from=builder /install /usr/local

# pip is unused at runtime and its vendored packages trip scanners.
RUN python -m pip uninstall -y pip \
    && rm -rf /usr/local/lib/python3.*/site-packages/pip /usr/local/bin/pip*

USER grid
WORKDIR /data
VOLUME ["/data"]
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=10s \
    CMD ["python", "-m", "agent_grid.healthcheck"]

CMD ["agent-grid"]

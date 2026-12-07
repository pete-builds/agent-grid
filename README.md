# agent-grid

A mini datacenter for Claude. agent-grid is an MCP server that lets an agent hand heavy
work to the GPUs you already own, then tells you where each job ran and why.

- **CUDA first, Apple Silicon fallback.** Jobs go to an NVIDIA node when it is on and
  idle. When that machine is off, busy (someone is gaming on it), or short of memory,
  an Apple Silicon node takes the job instead, and the receipt says which reason applied.
- **Workers pull.** Each GPU machine runs a small worker that polls the control plane.
  No worker opens a port, so a desktop PC can sleep and wake without breaking anything.
- **A fixed menu.** Agents choose job types and models from a list; they never send
  code. A job that will not fit a node's memory is refused, never attempted.
- **Receipts.** Every finished job reports the node, the device, the placement reason,
  queue time, run time, model load time and peak GPU memory.

The first job type is text embedding, used to index YouTube talks and search them by
meaning ("what did the keynote say about memory bandwidth?"). Transcripts come from any
MCP server that exposes a `fetch_transcript(url_or_id)` tool, such as
[mcp-server-youtube-transcript-scraper](https://github.com/pete-builds/mcp-server-youtube-transcript-scraper);
agent-grid only adds the GPU half.

## Tools

| Tool | What it does |
|------|--------------|
| `embed_youtube(videos, corpus="default", wait_seconds=180)` | Fetch transcripts, split them into timestamped passages, embed them on the best GPU node. Re-running replaces a video's passages. |
| `search_corpus(query, corpus="default", top_k=5, wait_seconds=60)` | Embed the query on a GPU node and return the closest passages, each with a link to its moment in the video. |
| `get_job(job_id)` | Status and receipt of one job, for work that outlived the call that started it. |
| `list_nodes()` | Every worker: online, busy or offline, device, free memory. |
| `list_corpora()` | What has been indexed. |

Every tool returns `{"data": ...}` or `{"error", "code", "details"}`.

## Run the control plane

```bash
cp .env.example .env    # set AGENT_GRID_YOUTUBE_MCP_URL
docker compose up -d
claude mcp add agent-grid http://<host>:8765/mcp -t http -s user
```

| Variable | Default | Meaning |
|----------|---------|---------|
| `AGENT_GRID_PORT` | `8765` | HTTP port for MCP (`/mcp`), workers (`/v1/...`) and `/healthz` |
| `AGENT_GRID_DB` | `/data/agent-grid.db` in the image | SQLite file |
| `AGENT_GRID_YOUTUBE_MCP_URL` | empty | Transcript MCP server; empty disables `embed_youtube` |
| `AGENT_GRID_WORKER_TOKEN` | empty | If set, workers must send `Authorization: Bearer <token>` |

## Run a worker

On each GPU machine (Python 3.11+):

```bash
uv venv && uv pip install "agent-grid[worker] @ git+https://github.com/pete-builds/agent-grid"
AGENT_GRID_URL=http://<control-plane>:8765 AGENT_GRID_NODE=pc .venv/bin/agent-grid-worker
```

The worker detects CUDA, then Apple MPS, then CPU. Templates for running it as a
service live in `deploy/` (systemd user unit, launchd agent).

| Variable | Default | Meaning |
|----------|---------|---------|
| `AGENT_GRID_URL` | required | Control plane base URL |
| `AGENT_GRID_NODE` | hostname | Name shown in receipts |
| `AGENT_GRID_BUSY_MB` | `1024` | Another process holding this much VRAM marks the node busy |
| `AGENT_GRID_BUSY_UTIL` | `50` | GPU utilization (%) from another process that marks the node busy |
| `AGENT_GRID_OLLAMA_URL` | `http://127.0.0.1:11434` | On a Mac, Ollama's loaded models count against free memory |
| `AGENT_GRID_BACKEND` | auto | Force `cuda`, `mps` or `cpu` |

## Security model

The control plane is meant for a home or lab network. Workers run only the job kinds
and models compiled into them. Without `AGENT_GRID_WORKER_TOKEN`, any device on the
network can register a worker and answer jobs, so set a token on a shared network.
Vectors a worker returns are shape- and value-checked before they reach a corpus.

## Development

```bash
uv venv && uv pip install -e ".[dev]"
ruff check . && pytest
```

MIT licensed.

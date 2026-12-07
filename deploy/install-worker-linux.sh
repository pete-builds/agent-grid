#!/usr/bin/env bash
# Install or update the agent-grid worker on a Linux machine with an NVIDIA GPU,
# and run it as a systemd user service. Works on NixOS (needs programs.nix-ld)
# and on ordinary distros.
#
#   bash install-worker-linux.sh <control-plane-url> [node-name]
#
# Re-running upgrades the worker in place and restarts the service.
set -euo pipefail

url="${1:?usage: install-worker-linux.sh <control-plane-url> [node-name]}"
node="${2:-$(hostname -s)}"
dir="$HOME/agent-grid-worker"
unit="$HOME/.config/systemd/user/agent-grid-worker.service"
src="${AGENT_GRID_SRC:-git+https://github.com/pete-builds/agent-grid}"

command -v nvidia-smi > /dev/null || { echo "nvidia-smi not found: no NVIDIA driver?" >&2; exit 1; }
command -v uv > /dev/null || { echo "uv not found: install uv first (nix: pkgs.uv)" >&2; exit 1; }

# NixOS keeps the driver's libcuda in /run/opengl-driver/lib, outside the
# loader path that pip-installed torch searches.
ld_path=""
if [ -d /run/opengl-driver/lib ]; then
  ld_path="/run/opengl-driver/lib"
  [ -n "${NIX_LD:-}" ] || echo "warning: NIX_LD is unset; torch wheels need programs.nix-ld.enable = true" >&2
fi

mkdir -p "$dir"
cd "$dir"
[ -d .venv ] || uv venv -p 3.13 .venv
VIRTUAL_ENV="$dir/.venv" uv pip install --upgrade "agent-grid[worker] @ $src"

echo "== checking CUDA from the worker's Python"
LD_LIBRARY_PATH="$ld_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" .venv/bin/python -c '
import torch
assert torch.cuda.is_available(), "torch cannot see the GPU"
free, total = torch.cuda.mem_get_info()
print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}, {free >> 20}/{total >> 20} MB free")
'

mkdir -p "$(dirname "$unit")"
cat > "$unit" << UNIT
[Unit]
Description=agent-grid GPU worker
After=network-online.target

[Service]
Environment=AGENT_GRID_URL=$url
Environment=AGENT_GRID_NODE=$node
Environment=LD_LIBRARY_PATH=$ld_path
Environment=PATH=/run/current-system/sw/bin:/usr/bin:/bin
ExecStart=$dir/.venv/bin/agent-grid-worker
Restart=always
RestartSec=10

[Install]
WantedBy=default.target
UNIT

systemctl --user daemon-reload
systemctl --user enable agent-grid-worker > /dev/null
systemctl --user restart agent-grid-worker
sleep 5
systemctl --user --no-pager status agent-grid-worker | head -5
journalctl --user -u agent-grid-worker --no-pager -n 5 -o cat
echo "== installed. Keep it running while logged out with: loginctl enable-linger $USER"

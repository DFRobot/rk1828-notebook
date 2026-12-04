#!/bin/bash
# Start Jupyter Lab from this directory (LAN, no token — board bring-up).
# Open: http://<board-ip>:8888/lab
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Ignore ~/.jupyter old NotebookApp settings (wrong root_dir / port / token).
export JUPYTER_CONFIG_DIR="${JUPYTER_CONFIG_DIR:-/tmp/rk1828-notebook-jupyter-config}"
mkdir -p "$JUPYTER_CONFIG_DIR"

exec jupyter lab \
  --ip=0.0.0.0 \
  --port=8888 \
  --no-browser \
  --ServerApp.root_dir="$ROOT" \
  --IdentityProvider.token='' \
  --ServerApp.password='' \
  "$@"

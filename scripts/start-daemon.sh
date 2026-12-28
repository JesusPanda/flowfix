#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

export PYTORCH_ENABLE_MPS_FALLBACK=1
DEVICE="${FLOWFIX_DEVICE:-auto}"
PORT="${FLOWFIX_PORT:-8765}"

echo "Starting FlowFix daemon on http://127.0.0.1:${PORT} (device=${DEVICE}, auto-detects CUDA / Apple Silicon MPS / CPU)..."
exec "$PYTHON" "${REPO_ROOT}/engine/daemon.py" --device "$DEVICE" --port "$PORT" "$@"

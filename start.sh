#!/usr/bin/env sh
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "[1/3] Creating the Python environment..."; python3 -m venv .venv; }
.venv/bin/python -c "import fastapi, uvicorn, httpx, numpy" 2>/dev/null || {
  echo "[2/3] Installing packages..."; .venv/bin/python -m pip install -q -r requirements.txt; }
[ -f models/persian-g2p-tiny/model.safetensors ] || {
  echo "[3/3] Downloading the Persian pronunciation model (33 MB)..."; .venv/bin/python -m hamava.download g2p; }
exec .venv/bin/python -m hamava "$@"

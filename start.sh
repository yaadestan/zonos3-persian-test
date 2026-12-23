#!/usr/bin/env sh
set -e
cd "$(dirname "$0")"
python=python3
for name in python3.14 python3.13 python3.12; do command -v $name >/dev/null && { python=$name; break; }; done
$python -c "import sys; sys.exit(sys.version_info < (3, 12))" 2>/dev/null || {
  echo "Python 3.12 or newer is needed: https://www.python.org/downloads/"; exit 1; }
.venv/bin/python -m pip --version >/dev/null 2>&1 || {
  echo "[1/3] Creating the Python environment..."
  $python -m venv .venv || { echo "On Debian and Ubuntu, first run: sudo apt install python3-venv"; exit 1; }; }
.venv/bin/python -c "import fastapi, uvicorn, httpx, numpy" 2>/dev/null || {
  echo "[2/3] Installing packages..."; .venv/bin/python -m pip install -q -r requirements.txt; }
[ -f models/persian-g2p-tiny/model.safetensors ] || {
  echo "[3/3] Downloading the Persian pronunciation model (33 MB)..."; .venv/bin/python -m hamava.download g2p; }
exec .venv/bin/python -m hamava "$@"

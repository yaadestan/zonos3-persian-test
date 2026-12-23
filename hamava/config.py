"""Where things are, and the settings: those saved in the studio, then environment variables, then ``.env``."""

from __future__ import annotations

import json
import os
import ssl
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
SETTINGS = DATA / "settings.json"
LEXICON = DATA / "lexicon.json"
SPACE_URL = "https://zyphra-zonos3-small.hf.space"

DEFAULTS = {
    "backend": "auto", "server_url": "http://localhost:8000", "server_key": "", "hf_token": "", "auto_download": "on", "repo": "",
}  # fmt: skip
_ENV = {
    "backend": "HAMAVA_BACKEND", "server_url": "HAMAVA_SERVER_URL", "server_key": "HAMAVA_SERVER_KEY", "hf_token": "HF_TOKEN",
    "auto_download": "HAMAVA_AUTO_DOWNLOAD", "repo": "HAMAVA_REPO",
}  # fmt: skip


def _dotenv() -> dict[str, str]:
    path = ROOT / ".env"
    values = {}
    if path.exists():
        for line in path.read_text("utf-8-sig").splitlines():
            key, separator, value = line.partition("=")
            if separator and not key.strip().startswith("#"):
                values[key.strip()] = value.strip().strip("\"'")
    return values


def read_json(path: Path) -> dict:
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")
    temporary.replace(path)


def settings() -> dict[str, str]:
    dotenv, saved = _dotenv(), read_json(SETTINGS)
    out = {}
    for name, default in DEFAULTS.items():
        variable = _ENV[name]
        out[name] = saved.get(name) or os.environ.get(variable) or dotenv.get(variable) or default
    return out


def hf_token() -> str:
    return settings()["hf_token"]


def tls() -> ssl.SSLContext:
    """Trust the system's certificates, which include those of a company proxy or an antivirus, and certifi's."""
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    return context

"""A short benchmark, and the GitHub issue that shares it."""

from __future__ import annotations

import base64
import io
import json
import re
import subprocess
import time
import wave
from urllib.parse import urlencode

from . import __version__, config, hardware
from .backends import Speech
from .fa import similarity

SENTENCES = {
    "fa": "سلامِ من به همه‌ی دوستانِ خوبم. امروز هوا آفتابی است.",
    "en": "Hello to all of my good friends. The weather is sunny today.",
}


async def run(backend) -> dict:
    results = {}
    for language, sentence in SENTENCES.items():
        began = time.perf_counter()
        speech = await backend.speech(Speech(sentence, sampling={"seed": 7}))
        took = time.perf_counter() - began
        with wave.open(io.BytesIO(speech.audio)) as file:
            seconds = file.getnframes() / file.getframerate()
        began = time.perf_counter()
        heard = await backend.transcribe(base64.b64encode(speech.audio).decode(), "", False, False)
        results[language] = {
            "speech_s": round(took, 1),
            "audio_s": round(seconds, 1),
            "rtf": round(took / max(seconds, 0.1), 2),
            "transcribe_s": round(time.perf_counter() - began, 1),
            "match": round(similarity(sentence, heard.text), 3),
        }
    return {
        "hamava": __version__,
        "date": time.strftime("%Y-%m-%d"),
        "backend": backend.name,
        "hardware": hardware.detect(),
        "results": results,
    }


HOME_REPO = "yaadestan/zonos3-persian-test"


def repository() -> str:
    """``owner/name`` on GitHub, from the settings or the clone's origin; "" if there is none."""
    if name := config.settings()["repo"]:
        return name if re.fullmatch(r"[\w.-]+/[\w.-]+", name) else ""
    try:
        origin = subprocess.run(
            ["git", "-C", str(config.ROOT), "remote", "get-url", "origin"], capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        origin = ""
    if not origin and not (config.ROOT / ".git").exists():
        return HOME_REPO  # downloaded as a ZIP file
    match = re.search(r"github\.com[:/]([\w.-]+/[\w.-]+?)(?:\.git)?/?$", origin)
    return match[1] if match else ""


def issue_url(report: dict, repo: str) -> str:
    gpus = ", ".join(g["name"] for g in report["hardware"]["gpus"]) or "no NVIDIA GPU"
    body = (
        "Press **Submit new issue** to add this result to the README. It holds only what is shown here.\n\n"
        f"```json\n{json.dumps(report, ensure_ascii=False, indent=1)}\n```\n"
    )
    title = f"[benchmark] {report['hardware']['cpu']} / {gpus}"
    return f"https://github.com/{repo}/issues/new?" + urlencode({"title": title, "body": body})

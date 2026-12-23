"""Where ZONOS3-Small runs. Every backend takes the same calls and returns :class:`Result`.

``space``   Zyphra's public Hugging Face Space (ZeroGPU): nothing to install, a daily quota per user
``local``   this computer, with the experts read from the SSD: needs no quota and no network, but is slow
``server``  a ``zonos3-serve`` server (https://github.com/Zyphra/ZONOS3-Small) on an H100, yours or rented
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import wave
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx

from .config import SPACE_URL, tls
from .download import model_ready, packages_ready

MODEL = "Zyphra/ZONOS3-Small"
RATE = 44100
TIMEOUT = httpx.Timeout(600, connect=30)


class BackendError(Exception):
    """A failure whose message is fit for the user."""


@dataclass
class Clip:
    data: str  # base64
    text: str = ""
    speaker: int = 1


@dataclass
class Speech:
    text: str
    clips: list[Clip] = field(default_factory=list)
    description: str = ""
    pauses: bool = False
    guidance: dict[str, float] = field(default_factory=dict)
    sampling: dict[str, float] = field(default_factory=dict)


@dataclass
class Result:
    text: str = ""
    audio: bytes | None = None  # a WAV file


def wav(pcm: bytes, rate: int = RATE) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(pcm)
    return out.getvalue()


def _audio_part(data: str) -> dict:
    return {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}


def _message(body: bytes, status: int) -> str:
    try:
        value = json.loads(body)
        error = value.get("error") or value.get("detail") or value
        return str(error.get("message", error) if isinstance(error, dict) else error)
    except (ValueError, AttributeError):
        return f"HTTP {status}"


class Space:
    """The Space's OpenAI-style route. It is streamed: the Space sends pings while a GPU loads the model."""

    name = "space"
    features = ("speech", "transcribe", "translate", "chat")

    def __init__(self, token: str = "", url: str = SPACE_URL, client: httpx.AsyncClient | None = None):
        host = urlsplit(url).hostname or ""
        self.url = url
        self.headers = {"Authorization": f"Bearer {token}"} if token and host.endswith(".hf.space") else {}
        self.client = client or httpx.AsyncClient(timeout=TIMEOUT, verify=tls())

    async def _run(self, task: str, messages: list[dict], options: dict | None = None, **body) -> Result:
        body |= {
            "model": MODEL,
            "messages": messages,
            "stream": True,
            "stage_params": {"preprocessing": {"task": task, **(options or {})}},
        }
        return await self._send(body)

    async def _send(self, body: dict) -> Result:
        text, pcm, ended = [], bytearray(), False
        try:
            async with self.client.stream("POST", f"{self.url}/v1/chat/completions", json=body, headers=self.headers) as response:
                if response.status_code != 200:
                    raise BackendError(_message(await response.aread(), response.status_code))
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    if line == "data: [DONE]":
                        break
                    event = json.loads(line[6:])
                    if error := event.get("error"):
                        raise BackendError(error.get("message", "the generation failed"))
                    for choice in event.get("choices", []):
                        delta = choice.get("delta", {})
                        text.append(delta.get("content") or "")
                        if audio := delta.get("audio"):
                            pcm += base64.b64decode(audio["data"])
                        ended = ended or bool(choice.get("finish_reason"))
        except httpx.HTTPError as exc:
            raise BackendError(f"cannot reach {self.url}: {type(exc).__name__}") from exc
        if not ended:
            raise BackendError("the answer was cut off; please try again")
        return Result("".join(text).strip(), wav(bytes(pcm)) if pcm else None)

    async def speech(self, job: Speech) -> Result:
        options = {
            "references": [{"data": c.data, "text": c.text, "speaker": c.speaker} for c in job.clips],
            "descriptions": [job.description] if job.description else [],
            "pauses": job.pauses,
            **job.guidance,
        }
        return await self._run("tts", [{"role": "user", "content": job.text}], options, **job.sampling)

    async def transcribe(self, audio: str, instructions: str, speaker_labels: bool, pauses: bool) -> Result:
        content = [_audio_part(audio)] + ([{"type": "text", "text": instructions}] if instructions else [])
        options = {"speaker_labels": speaker_labels, "pauses": pauses}
        return await self._run("asr", [{"role": "user", "content": content}], options)

    async def translate(self, audio: str, language: str) -> Result:
        return await self._run("translate", [{"role": "user", "content": [_audio_part(audio)]}], {"target_language": language})

    async def chat(self, messages: list[dict], max_tokens: int) -> Result:
        return await self._run("chat", messages, max_tokens=max_tokens)


class Local(Space):
    """The Space's own runtime in this process: the same requests, without the network."""

    name = "local"
    _runtime = None
    _busy = asyncio.Lock()

    def __init__(self):
        self.url, self.headers = "", {}

    async def _send(self, body: dict) -> Result:
        async with self._busy:
            return await asyncio.to_thread(self._generate, body)

    @classmethod
    def _generate(cls, body: dict) -> Result:
        from .local import engine

        if cls._runtime is None:
            cls._runtime = engine.load()
        text, audio = engine.generate(cls._runtime, body)
        return Result(text.strip(), wav(audio) if audio else None)


class Server:
    """``zonos3-serve``."""

    name = "server"
    features = ("speech", "transcribe", "translate", "chat", "sound", "continue")

    def __init__(self, url: str, key: str = "", client: httpx.AsyncClient | None = None):
        self.url = url.rstrip("/").removesuffix("/v1")
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.client = client or httpx.AsyncClient(timeout=TIMEOUT, verify=tls())

    async def _post(self, path: str, **request) -> httpx.Response:
        try:
            response = await self.client.post(self.url + path, headers=self.headers, **request)
        except httpx.HTTPError as exc:
            raise BackendError(f"cannot reach {self.url}: {type(exc).__name__}") from exc
        if response.status_code != 200:
            raise BackendError(_message(response.content, response.status_code))
        return response

    async def speech(self, job: Speech) -> Result:
        body = {"input": job.text, "response_format": "wav", "stream": False, "pauses": job.pauses}
        # The server takes one clip per speaker.
        first = {c.speaker: c for c in reversed(job.clips)}
        if first:
            body["references"] = [{"audio": c.data, **({"text": c.text} if c.text else {})} for _, c in sorted(first.items())]
        if job.description:
            body["instructions"] = job.description
        return Result(audio=(await self._post("/v1/audio/speech", json=body | job.guidance | job.sampling)).content)

    async def transcribe(self, audio: str, instructions: str, speaker_labels: bool, pauses: bool) -> Result:
        data = {"speaker_labels": str(speaker_labels).lower(), "pauses": str(pauses).lower()}
        if instructions:
            data["instructions"] = instructions
        files = {"file": ("audio", base64.b64decode(audio))}
        return Result((await self._post("/v1/audio/transcriptions", data=data, files=files)).json()["text"].strip())

    async def translate(self, audio: str, language: str) -> Result:
        files = {"file": ("audio", base64.b64decode(audio))}
        response = await self._post("/v1/audio/translations", data={"language": language}, files=files)
        return Result(response.json()["text"].strip())

    async def chat(self, messages: list[dict], max_tokens: int) -> Result:
        response = await self._post("/v1/chat/completions", json={"messages": messages, "max_tokens": max_tokens})
        return Result((response.json()["choices"][0]["message"]["content"] or "").strip())

    async def sound(self, prompt: str, seconds: float, seed: int | None) -> Result:
        body = {"prompt": prompt, "max_seconds": seconds, "response_format": "wav", "stream": False}
        if seed is not None:
            body["seed"] = seed
        return Result(audio=(await self._post("/v1/audio/generations", json=body)).content)

    async def continue_audio(self, audio: str, seconds: float) -> Result:
        data = {"max_seconds": str(seconds), "response_format": "wav", "stream": "false"}
        files = {"file": ("audio", base64.b64decode(audio))}
        return Result(audio=(await self._post("/v1/audio/continuations", data=data, files=files)).content)


def local_ready() -> bool:
    return model_ready() and packages_ready()


def create(settings: dict[str, str], client: httpx.AsyncClient | None = None) -> Space | Server:
    """``auto`` is this computer once its model is here, and the Space until then."""
    chosen = settings["backend"]
    if chosen == "server":
        return Server(settings["server_url"], settings["server_key"], client)
    if chosen == "local" and not local_ready():
        raise BackendError("the model is still being downloaded; its progress is in the Settings tab")
    if chosen == "local" or (chosen == "auto" and local_ready()):
        return Local()
    return Space(settings["hf_token"], client=client)

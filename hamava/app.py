"""The studio's web server: the page, the Persian front end and calls to the chosen backend."""

from __future__ import annotations

import asyncio
import base64
import binascii
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, backends, benchmark, config, download, hardware, pokka
from .download import EZAFE_REPOS, G2P_PATH, ezafe_ready
from .fa import prepare, pronounce, similarity, split_words
from .fa.ezafe import Ezafe
from .fa.g2p import G2P
from .loudness import level_wav

WEB = Path(__file__).parent / "web"
WHOAMI = "https://huggingface.co/api/whoami-v2"
QUOTA = "https://huggingface.co/api/spaces/zero-gpu/quota"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
Level = Literal["off", "normalize", "ezafe", "smart", "full"]


class ModelDownload:
    """``python -m hamava.download <task>`` beside the studio. It ends with the studio; ZONOS3's goes on at the next start."""

    def __init__(self, task: str = "local", log: str = "download.log", ready=None):
        self.process: subprocess.Popen | None = None
        self.task, self.log, self.ready = task, config.DATA / log, ready or backends.local_ready

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self) -> None:
        if self.running or self.ready():
            return
        config.DATA.mkdir(exist_ok=True)
        with self.log.open("w", encoding="utf-8") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-u", "-m", "hamava.download", self.task], cwd=config.ROOT, stdout=log, stderr=log
            )

    def stop(self) -> None:
        if self.running:
            if sys.platform == "win32":  # with the pip it may be running
                subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"], capture_output=True)
            else:
                self.process.terminate()
            self.process.wait(10)

    def follow_settings(self) -> None:
        """Download by itself if the hardware fits, unless the user turned it off or runs the model elsewhere."""
        current = config.settings()
        wanted = current["auto_download"].lower() not in ("off", "0", "false", "no") and current["backend"] in ("auto", "local")
        if wanted and _plan()["mode"] == "local":
            self.start()
        else:
            self.stop()

    def state(self) -> dict:
        lines = self.log.read_text("utf-8", "replace").strip().splitlines() if self.log.exists() else []
        return {
            "running": self.running,
            "ready": backends.local_ready(),
            "done_gb": round(download.downloaded_gb(), 2),
            "total_gb": hardware.LOCAL_GB,
            "message": lines[-1][:300] if lines and self.process else "",
        }


def _plan() -> dict:
    return hardware.plan(hardware.detect(), hardware.free_gb(), download.downloaded_gb())


@asynccontextmanager
async def _lifespan(app: FastAPI):
    app.state.download = ModelDownload()
    app.state.pokka = ModelDownload("pokka", "pokka.log", pokka.ready)
    await asyncio.to_thread(app.state.download.follow_settings)
    async with httpx.AsyncClient(timeout=backends.TIMEOUT, verify=config.tls()) as client:
        app.state.client = client
        yield
    app.state.download.stop()
    app.state.pokka.stop()


app = FastAPI(title="HamAva", version=__version__, lifespan=_lifespan)
app.state.hosts = LOCAL_HOSTS


@app.middleware("http")
async def same_origin(request: Request, call_next):
    """Other web pages must not use the studio (and the tokens it holds) through the user's browser."""
    hosts = request.app.state.hosts
    origin = request.headers.get("origin")
    if hosts is not None and request.url.hostname not in hosts:
        return JSONResponse({"error": "unknown host"}, 403)
    if origin and urlsplit(origin).netloc != request.headers.get("host"):
        return JSONResponse({"error": "cross-origin request"}, 403)
    return await call_next(request)


@app.exception_handler(backends.BackendError)
async def backend_error(request: Request, exc: backends.BackendError):
    return JSONResponse({"error": str(exc)}, 502)


@app.exception_handler(ValueError)
async def value_error(request: Request, exc: ValueError):
    return JSONResponse({"error": str(exc)}, 400)


# --------------------------------------------------------------------------------------------------------- requests
class ClipIn(BaseModel):
    data: str
    text: str = ""
    speaker: int = Field(1, ge=1, le=16)


class PrepareIn(BaseModel):
    text: str = Field(max_length=20000)
    level: Level = "smart"


class SpeechIn(PrepareIn):
    clips: list[ClipIn] = []
    description: str = ""
    pauses: bool = False
    reference_cfg: float = Field(1, ge=1, le=5)
    instruction_cfg: float = Field(1, ge=1, le=5)
    tag_cfg: float = Field(1, ge=1, le=5)
    temperature: float | None = Field(None, ge=0, le=5)
    top_p: float | None = Field(None, gt=0, le=1)
    top_k: int | None = Field(None, ge=1)
    repetition_penalty: float | None = Field(None, ge=1, le=10)
    seed: int | None = Field(None, ge=0)


class PokkaIn(PrepareIn):
    clip: str = ""
    clips: list[ClipIn] = []  # the voices of [speaker:n]
    temperature: float = Field(0.2, ge=0, le=1)
    pause: float = Field(0.11, ge=0, le=2)
    seed: int = Field(1, ge=0, le=2**31)


class AudioIn(BaseModel):
    audio: str


class TranscribeIn(AudioIn):
    instructions: str = ""
    speaker_labels: bool = False
    pauses: bool = False
    expected: str = ""  # with it, the answer has the similarity of the transcript to this text


class TranslateIn(AudioIn):
    language: str = "Persian"


class ChatIn(BaseModel):
    messages: list[dict]
    max_tokens: int = Field(600, ge=1, le=4096)


class SoundIn(BaseModel):
    prompt: str = Field(min_length=1)
    seconds: float = Field(8, gt=0, le=60)
    seed: int | None = None


class ContinueIn(AudioIn):
    seconds: float = Field(8, gt=0, le=60)


class SettingsIn(BaseModel):
    backend: Literal["auto", "local", "space", "server"] | None = None
    auto_download: Literal["on", "off"] | None = None
    server_url: str | None = None
    server_key: str | None = None
    hf_token: str | None = None


class TokenIn(BaseModel):
    token: str = Field(max_length=300)  # empty: forget the saved one


# ---------------------------------------------------------------------------------------------------------- helpers
@lru_cache(maxsize=1)
def _g2p() -> G2P:
    if not G2P_PATH.exists():
        raise ValueError("the Persian pronunciation model is missing; run: python -m hamava.download g2p")
    return G2P(G2P_PATH)


@lru_cache(maxsize=1)
def _ezafe() -> Ezafe:
    return Ezafe(list(EZAFE_REPOS.values()))


def _prepare(text: str, level: str) -> str:
    needs_model = level in ("ezafe", "smart", "full")
    if not needs_model:
        return prepare(text, level, config.read_json(config.LEXICON))
    return prepare(text, level, config.read_json(config.LEXICON), _g2p(), _ezafe() if ezafe_ready() else None)


def _backend(request: Request):
    return backends.create(config.settings(), request.app.state.client)


def _data(value: str) -> str:
    """Checked base64 without its ``data:`` prefix."""
    value = value.partition(",")[2] if value.startswith("data:") else value
    try:
        base64.b64decode(value, validate=True)
    except binascii.Error as exc:
        raise ValueError("the audio is not valid base64") from exc
    return value


def _saved(result: backends.Result, kind: str) -> dict:
    if not result.audio:
        raise backends.BackendError("the model returned no audio; try another seed or a longer text")
    config.OUTPUTS.mkdir(exist_ok=True)
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() // 1_000_000 % 1000:03d}-{kind}.wav"
    (config.OUTPUTS / name).write_bytes(result.audio)
    return {"file": name, "url": f"/outputs/{name}"}


# ------------------------------------------------------------------------------------------------------------ routes
@app.get("/api/state")
async def state(request: Request):
    current = config.settings()
    try:
        backend = _backend(request)
    except backends.BackendError:  # the local model was chosen and is not here yet
        backend = backends.Local
    return {
        "version": __version__,
        "chosen": current["backend"],
        "backend": backend.name,
        "features": backend.features,
        "auto_download": current["auto_download"],
        "hardware": await run_in_threadpool(hardware.detect),
        "plan": await run_in_threadpool(_plan),
        "download": request.app.state.download.state(),
        "server_url": current["server_url"],
        "has_hf_token": bool(current["hf_token"]),
        "has_server_key": bool(current["server_key"]),
        "has_g2p": G2P_PATH.exists(),
        "outputs": str(config.OUTPUTS),
    }


@app.post("/api/settings")
async def save_settings(body: SettingsIn, request: Request):
    if body.server_url and urlsplit(body.server_url).scheme not in ("http", "https"):
        raise ValueError("the server address must start with http:// or https://")
    config.write_json(config.SETTINGS, config.read_json(config.SETTINGS) | body.model_dump(exclude_none=True))
    await run_in_threadpool(request.app.state.download.follow_settings)
    return await state(request)


@app.post("/api/token")
async def save_token(body: TokenIn, request: Request):
    """Save the Hugging Face token after asking Hugging Face whether it is valid."""
    token, check, account = body.token.strip(), "removed", ""
    if token:
        if not (token.isascii() and token.isprintable()) or " " in token:
            return {"check": "refused"}
        try:
            answer = await request.app.state.client.get(WHOAMI, headers={"Authorization": f"Bearer {token}"}, timeout=15)
        except httpx.HTTPError:
            check = "unchecked"
        else:
            if answer.status_code in (401, 403):
                return {"check": "refused"}
            check = "valid" if answer.status_code == 200 else "unchecked"
            account = answer.json().get("name", "") if check == "valid" else ""
    config.write_json(config.SETTINGS, config.read_json(config.SETTINGS) | {"hf_token": token})
    return {"check": check, "account": account, "state": await state(request)}


@app.get("/api/quota")
async def quota(request: Request):
    """What is left of the user's daily quota on Hugging Face's Spaces, or the reason why it is not known."""
    token = config.hf_token()
    if not token:
        return {"reason": "noToken"}
    try:
        answer = await request.app.state.client.get(QUOTA, headers={"Authorization": f"Bearer {token}"}, timeout=15)
        if answer.status_code in (401, 403):
            return {"reason": "forbidden"}  # a fine-grained token may not read it
        answer.raise_for_status()
        found = answer.json()
        limits = {"seconds": {"left": max(0, found["current"]), "total": found["base"], "resets": found["resetsAt"]}}
        if runs := found.get("runs"):
            limits["runs"] = {"left": max(0, runs["remaining"]), "total": runs["limit"], "resets": runs["resetsAt"]}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return {"reason": "unknown"}
    return limits


@app.post("/api/benchmark")
async def run_benchmark(request: Request):
    report = await benchmark.run(_backend(request))
    repo = await run_in_threadpool(benchmark.repository)
    shareable = report["backend"] == "local" and bool(repo)
    return {"report": report, "repo": repo, "url": benchmark.issue_url(report, repo) if shareable else ""}


@app.get("/api/lexicon")
async def get_lexicon():
    return config.read_json(config.LEXICON)


@app.put("/api/lexicon")
async def put_lexicon(body: dict[str, str]):
    clean = {k.strip(): v.strip() for k, v in body.items() if k.strip() and v.strip()}
    config.write_json(config.LEXICON, clean)
    return clean


@app.post("/api/prepare")
async def prepare_text(body: PrepareIn):
    return {"text": await run_in_threadpool(_prepare, body.text, body.level)}


@app.post("/api/words")
async def words(body: PrepareIn):
    spoken = await run_in_threadpool(_prepare, body.text, body.level)
    return {"text": spoken, "pieces": await run_in_threadpool(split_words, spoken)}


@app.post("/api/speech")
async def speech(body: SpeechIn, request: Request):
    spoken = (await run_in_threadpool(_prepare, body.text, body.level)).strip()
    if not spoken:
        raise ValueError("there is no text to speak")
    if len(spoken) > 4000:
        raise ValueError(f"the text has {len(spoken)} characters; the model takes 4000 at a time")
    names = ("temperature", "top_p", "top_k", "repetition_penalty", "seed")
    guidance = ("reference_cfg", "instruction_cfg", "tag_cfg")
    job = backends.Speech(
        text=spoken if body.level == "off" else pronounce(spoken),  # the page shows the text without these tags
        clips=[backends.Clip(_data(c.data), c.text.strip(), c.speaker) for c in body.clips],
        description=body.description.strip(),
        pauses=body.pauses,
        guidance={n: getattr(body, n) for n in guidance if getattr(body, n) > 1},
        sampling={n: getattr(body, n) for n in names if getattr(body, n) is not None},
    )
    speakers = sorted({c.speaker for c in job.clips})
    if speakers != list(range(1, len(speakers) + 1)):
        raise ValueError("give a clip to every speaker up to the last one that has one")
    result = await _backend(request).speech(job)
    if result.audio:
        result.audio = await run_in_threadpool(level_wav, result.audio)
    return {"text": spoken, **_saved(result, "speech")}


def _pokka_state(request: Request) -> dict:
    job = request.app.state.pokka
    lines = job.log.read_text("utf-8", "replace").strip().splitlines() if job.process and job.log.exists() else []
    return {"ready": pokka.ready(), "running": job.running, "message": lines[-1][:300] if lines else ""}


@app.get("/api/pokka")
async def pokka_state(request: Request):
    return await run_in_threadpool(_pokka_state, request)


@app.post("/api/pokka/install")
async def pokka_install(request: Request):
    await run_in_threadpool(request.app.state.pokka.start)
    return await run_in_threadpool(_pokka_state, request)


@app.post("/api/pokka/speech")
async def pokka_speech(body: PokkaIn):
    """The same text, spoken by Pokka on this computer. It gets the vowel marks, but not ZONOS3's pronunciation tags."""
    spoken = (await run_in_threadpool(_prepare, body.text, body.level)).strip()
    clip = _data(body.clip) if body.clip else ""
    cast = {c.speaker: _data(c.data) for c in body.clips}
    audio, timing = await run_in_threadpool(pokka.speak, spoken, clip, body.temperature, body.pause, body.seed, cast)
    result = backends.Result(audio=await run_in_threadpool(level_wav, audio))
    return {"text": spoken, **timing, **_saved(result, "pokka")}


@app.post("/api/transcribe")
async def transcribe(body: TranscribeIn, request: Request):
    if body.speaker_labels and body.pauses:
        raise ValueError("speaker labels and pause marks cannot be combined")
    result = await _backend(request).transcribe(_data(body.audio), body.instructions.strip(), body.speaker_labels, body.pauses)
    answer = {"text": result.text}
    if body.expected:
        answer["similarity"] = similarity(body.expected, result.text)
    return answer


@app.post("/api/translate")
async def translate(body: TranslateIn, request: Request):
    return {"text": (await _backend(request).translate(_data(body.audio), body.language)).text}


@app.post("/api/chat")
async def chat(body: ChatIn, request: Request):
    return {"text": (await _backend(request).chat(body.messages, body.max_tokens)).text}


def _needs(backend, feature: str) -> None:
    if feature not in backend.features:
        raise ValueError("this needs a zonos3-serve server; the public Space does not offer it")


@app.post("/api/sound")
async def sound(body: SoundIn, request: Request):
    backend = _backend(request)
    _needs(backend, "sound")
    return _saved(await backend.sound(body.prompt, body.seconds, body.seed), "sound")


@app.post("/api/continue")
async def continue_audio(body: ContinueIn, request: Request):
    backend = _backend(request)
    _needs(backend, "continue")
    return _saved(await backend.continue_audio(_data(body.audio), body.seconds), "continue")


@app.get("/api/voices")
async def voices(request: Request):
    """Sample voices published with the Space; none of them is Persian, but a voice can speak any language."""
    try:
        response = await request.app.state.client.get(f"{config.SPACE_URL}/api/voices", timeout=20)
        response.raise_for_status()
        listed = response.json()["voices"]
    except (httpx.HTTPError, ValueError, KeyError):
        return {"voices": []}
    return {"voices": [{k: v[k] for k in ("id", "name", "group", "description")} for v in listed]}


@app.get("/api/voices/{voice_id}")
async def voice(voice_id: str, request: Request):
    if not voice_id.replace("-", "").isalnum():
        raise ValueError("unknown voice")
    try:
        response = await request.app.state.client.get(f"{config.SPACE_URL}/voices/{voice_id}")
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise backends.BackendError("the sample voice could not be downloaded") from exc
    return {"data": base64.b64encode(response.content).decode()}


@app.get("/api/outputs")
async def outputs():
    files = sorted(config.OUTPUTS.glob("*.wav"), reverse=True)[:50] if config.OUTPUTS.exists() else []
    return {"files": [{"file": f.name, "url": f"/outputs/{f.name}"} for f in files]}


@app.get("/outputs/{name}")
async def output(name: str):
    path = config.OUTPUTS / name
    if Path(name).name != name or path.suffix != ".wav" or not path.is_file():
        return JSONResponse({"error": "not found"}, 404)
    return FileResponse(path, media_type="audio/wav")


app.mount("/", StaticFiles(directory=WEB, html=True))

"""Perform a play: python tools/make_story.py stories/kadoo.txt --server http://localhost:8000

A line is ``name: text``, ``~ seconds`` (a pause) or ``* description | seconds`` (a sound of the scene). Each character
gets one voice, made once from its description and then used as the reference of all its lines. Every line is made
several times and transcribed, and the take closest to the text and to the character's own pitch is kept. Finished lines stay in
outputs/, so running the command again goes on where it stopped. Needs a zonos3-serve server and PyAV.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import re
import sys
import wave
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from hamava.backends import wav  # noqa: E402
from hamava.fa import prepare, similarity  # noqa: E402
from hamava.loudness import level  # noqa: E402
from tools.foley import SOUNDS  # noqa: E402
from tools.make_samples import mp3  # noqa: E402

RATE = 44100
ACTING = (
    " Performing in a children's audio play, casual Tehrani Persian. Lively and very expressive: real questions rise, surprises jump, "
    "secrets are whispered. Natural conversational melody, never reading aloud."
)
# name: (description, the pitch in Hz its lines should be near)
CAST = {
    "راوی": ("An Iranian actress in her thirties performing a bedtime story for small children, casual Tehrani Persian. Lively, playful "
             "and very expressive: real questions rise, surprises jump, secrets are whispered. Natural conversational melody, never "
             "reading aloud.", 225),
    "پیرزن": ("An Iranian grandmother of seventy-five with an aged, husky, slightly creaky, low voice, warm, clever and mischievous." + ACTING, 185),
    "دختر": ("A sweet, energetic Iranian woman in her early twenties with a bright, high, youthful, affectionate voice." + ACTING, 270),
    "گرگ": ("A middle-aged Iranian man with a deep, rough, gravelly voice as a hungry wolf, sly but silly and funny." + ACTING, 130),
    "پلنگ": ("An Iranian woman with a smooth, silky, haughty, theatrical voice as a vain lady leopard who stretches her words." + ACTING, 215),
    "شیر": ("An old Iranian man with a very deep, booming, majestic bass voice as a pompous but good-hearted lion king, slow speech." + ACTING, 105),
}  # fmt: skip


def parse(text: str) -> list[tuple]:
    parts = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("~"):
            parts.append(("pause", float(line[1:])))
        elif line.startswith("*"):
            prompt, seconds = line[1:].rsplit("|", 1)
            parts.append(("sound", prompt.strip(), float(seconds)))
        else:
            name, separator, words = line.partition(": ")
            if not separator or name not in CAST:
                raise SystemExit(f"line {number}: no such character: {line[:40]}")
            parts.append(("line", name, words.strip()))
    return parts


def read(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data)) as file:
        assert (file.getnchannels(), file.getsampwidth(), file.getframerate()) == (1, 2, RATE)
        return np.frombuffer(file.readframes(file.getnframes()), "<i2") / 32768.0


def pack(x: np.ndarray) -> bytes:
    return wav(np.round(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def trim(x: np.ndarray, keep: float = 0.06) -> np.ndarray:
    """Without the silence at both ends."""
    hop = RATE // 100
    blocks = np.sqrt((x[: len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1))
    loud = np.flatnonzero(blocks > max(blocks.max() * 0.02, 1e-4))
    if not len(loud):
        return x
    return x[max(0, int(loud[0] * hop - keep * RATE)) : int((loud[-1] + 1) * hop + 2 * keep * RATE)]


def fade(x: np.ndarray, start: float, end: float) -> np.ndarray:
    x = x.copy()
    a, b = min(len(x), int(start * RATE)), min(len(x), int(end * RATE))
    if a:
        x[:a] *= np.linspace(0, 1, a)
    if b:
        x[-b:] *= np.linspace(1, 0, b)
    return x


def pitch(x: np.ndarray) -> float:
    """The median pitch in Hz of the voiced parts, by autocorrelation."""
    y = x[: len(x) // 4 * 4].reshape(-1, 4).mean(1)
    rate, size, found = RATE // 4, 512, []
    power = np.sqrt((y**2).mean()) if len(y) else 0
    for i in range(0, len(y) - size, size):
        block = y[i : i + size] - y[i : i + size].mean()
        if np.sqrt((block**2).mean()) < power * 0.6:
            continue
        r = np.correlate(block, block, "full")[size - 1 :]
        low, high = rate // 450, rate // 60
        best = low + int(np.argmax(r[low:high]))
        if r[best] > 0.45 * r[0]:
            found.append(rate / best)
    return float(np.median(found)) if found else 0.0


def timbre(x: np.ndarray) -> list[float]:
    """The average shape of the spectrum, which tells one voice from another."""
    size, hop = 2048, 1024
    if len(x) < size:
        return [0.0] * 12
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::hop] * np.hanning(size)
    power = np.abs(np.fft.rfft(frames)) ** 2
    loud = power.sum(1) > np.median(power.sum(1))
    edges = np.geomspace(5, 370, 21).astype(int)  # 100 Hz to 8 kHz
    bands = np.log(np.stack([power[:, a:b].mean(1) for a, b in zip(edges, edges[1:])], 1) + 1e-9)[loud]
    n = np.arange(20)
    shape = bands.mean(0) if len(bands) else np.zeros(20)
    return [round(float((shape * np.cos(np.pi * k * (n + 0.5) / 20)).sum()), 2) for k in range(1, 13)]


def rise(x: np.ndarray) -> float:
    """How much higher the end is than the rest, in octaves: a question should go up."""
    end = min(len(x) // 2, int(0.45 * RATE))
    rest, last = pitch(x[:-end]), pitch(x[-end:])
    return float(np.log2(last / rest)) if rest and last else 0.0


def choose(lines: list[list[dict]], want: float) -> list[dict]:
    """The best take of each line of one character: the right words, in the voice that most of its takes have."""
    good = [t for line in lines for t in line if t["match"] >= 0.85 and t["hz"]] or [t for line in lines for t in line]
    centre, usual = np.median([t["timbre"] for t in good], 0), np.median([t["hz"] for t in good])
    spread = np.median(np.abs(np.array([t["timbre"] for t in good]) - centre), 0) + 0.5
    goal = np.sqrt(usual * want)  # between what the character usually has and what it should have

    def score(t: dict) -> float:
        off = abs(np.log2(t["hz"] / goal)) if t["hz"] else 0.5
        strange = float(np.mean(np.abs(np.array(t["timbre"]) - centre) / spread))
        odd = 0.15 if t["slow"] > 0.24 or t["slow"] < 0.035 else 0
        return t["match"] - 0.15 * max(0, off - 0.15) - 0.05 * max(0, strange - 1) - odd + 0.08 * float(np.clip(t["rise"], -0.5, 0.5))

    return [max(line, key=score) for line in lines]


def spoken(text: str) -> str:
    return " ".join(re.sub(r"\[[^\]]*\]", " ", text).split())


class Studio:
    def __init__(self, client: httpx.AsyncClient, server: str, folder: Path):
        self.client, self.server, self.folder = client, server.rstrip("/"), folder
        self.slots = asyncio.Semaphore(26)

    async def post(self, path: str, **body) -> httpx.Response:
        async with self.slots:
            for attempt in range(4):
                response = await self.client.post(self.server + path, **body)
                if response.status_code not in (429, 503):
                    break
                await asyncio.sleep(2 * (attempt + 1))
            if response.status_code != 200:
                raise SystemExit(f"{path}: HTTP {response.status_code}: {response.text[:300]}")
            return response

    async def speech(self, text: str, seed: int, **more) -> np.ndarray:
        body = {"input": text, "response_format": "wav", "stream": False, "sample_rate": RATE, "seed": seed}
        return read((await self.post("/v1/audio/speech", json=body | more)).content)

    async def hear(self, x: np.ndarray) -> str:
        answer = await self.post("/v1/audio/transcriptions", files={"file": ("a.wav", pack(x))}, data={"response_format": "json"})
        return spoken(answer.json()["text"])

    async def take(self, name: str, text: str, seed: int) -> dict:
        body = {"instructions": CAST[name][0], "instruction_cfg": 1.8, "tag_cfg": 1.5}
        x = trim(await self.speech(text, seed, **body))
        words = spoken(text)
        heard = await self.hear(x)
        slow = len(x) / RATE / max(1, len(words.replace(" ", "")))  # seconds per letter
        return {"x": x, "heard": heard, "match": round(similarity(words, heard), 3), "hz": round(pitch(x)), "seed": seed, "slow": slow,
                "timbre": timbre(x), "rise": rise(x) if text.rstrip().endswith("؟") else 0.0}  # fmt: skip

    async def takes(self, name: str, text: str, count: int) -> list[dict]:
        """Every take of a line, kept on disk: choosing needs those of the character's other lines."""
        text = prepare(text, "normalize")
        key = hashlib.sha256(f"{CAST[name][0]}|{text}".encode()).hexdigest()[:16]
        notes = self.folder / f"{key}.json"
        if not notes.exists():
            made = await asyncio.gather(*(self.take(name, text, seed) for seed in range(1, count + 1)))
            for one in made:
                (self.folder / f"{key}-{one['seed']}.wav").write_bytes(pack(one.pop("x")))
            notes.write_text(json.dumps(made, ensure_ascii=False), "utf-8")
        return [one | {"file": self.folder / f"{key}-{one['seed']}.wav"} for one in json.loads(notes.read_text("utf-8"))]


def mix(parts: list[tuple], sounds: list) -> np.ndarray:
    """One after the other; a sound of the scene goes on softly under the first words after it."""
    out, at, before = np.zeros(int(RATE * 60 * 45)), RATE // 2, None
    for part, x in zip(parts, sounds, strict=True):
        if part[0] == "pause":
            at += int(part[1] * RATE)
            continue
        if part[0] == "sound":
            x = x - x.mean()
            x = fade(x * min(10 ** (-25 / 20) / max(np.sqrt((x**2).mean()), 1e-6), 0.8 / max(np.abs(x).max(), 1e-6)), 0.15, min(1.5, len(x) / RATE / 2))
            step = int(len(x) * 0.72)
        else:
            x = fade(level(x, RATE), 0.01, 0.03)
            at += int(RATE * (0.55 if before == part[1] else 0.4))
            step = len(x)
        out[at : at + len(x)] += x
        at, before = at + step, part[1]
    out = out[: at + RATE * 3]
    return out * min(1, 0.89 / np.abs(out).max())


async def main(path: Path, server: str, takes: int) -> None:
    parts = parse(path.read_text("utf-8"))
    folder = ROOT / "outputs" / f"story-{path.stem}"
    folder.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=30)) as client:
        studio = Studio(client, server, folder)
        lines = [p for p in parts if p[0] == "line"]
        made = await asyncio.gather(*(studio.takes(p[1], p[2], takes) for p in lines))
        kept = {}
        for name in CAST:
            mine = [i for i, p in enumerate(lines) if p[1] == name]
            if mine:
                kept |= dict(zip(mine, choose([made[i] for i in mine], CAST[name][1]), strict=True))
                print(f"{name}: {len(mine)} lines, {np.median([kept[i]['hz'] for i in mine]):.0f} Hz", flush=True)
        order = iter(range(len(lines)))
        sounds = [SOUNDS.get(p[1]) for p in parts if p[0] == "sound"]
        if None in sounds:
            raise SystemExit("no such scene sound")
    made = []
    for part in parts:
        if part[0] == "line":
            one = kept[next(order)]
            made.append((read(one["file"].read_bytes()), one))
        else:
            made.append((SOUNDS[part[1]](part[2]) if part[0] == "sound" else None, {}))
    report = []
    for part, (_, notes) in zip(parts, made, strict=True):
        if part[0] == "line":
            report.append(notes["match"])
            if notes["match"] < 0.9:
                print(f"{notes['match']:.0%} {part[1]}: {spoken(part[2])}\n      heard: {notes['heard']}")
    play = mix(parts, [x for x, _ in made])
    (folder / "play.wav").write_bytes(pack(play))
    mp3(pack(play), path.with_suffix(".mp3"))
    print(f"{path.with_suffix('.mp3')}: {len(play) / RATE / 60:.1f} minutes, {len(report)} lines, mean match {np.mean(report):.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("story", type=Path)
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--takes", type=int, default=6)
    options = parser.parse_args()
    asyncio.run(main(options.story, options.server, options.takes))

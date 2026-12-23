"""Does a model read Persian vowel marks? python tools/test_marks.py zonos|pokka [--server URL] [--seeds 3]

Transcripts cannot tell: گُل and گِل are written alike. So the vowel is measured in the sound itself. Each word ends a
sentence, its vowel is described by its spectrum, and it is named by the nearest of three vowels learned, in the same
voice, from words that have only one reading. The score of those words, each left out in turn, says how far to trust it.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import re
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

# Words with one well-known reading, by their vowel.
KNOWN = {
    "a": ["سنگ", "دست", "هفت", "سرد", "تخت", "برف", "صد", "سبز"],
    "e": ["فکر", "خرس", "جشن", "اسم", "چشم", "شش", "سه", "زشت"],
    "o": ["گرگ", "صبح", "پشت", "بز", "ترش", "خشک", "سرخ", "شتر"],
}
# bare spelling: {marked spelling: Latin}
WORDS = {
    "گل": {"گُل": "gol", "گِل": "gel"}, "مرد": {"مَرد": "mard", "مُرد": "mord"}, "مهر": {"مِهر": "mehr", "مُهر": "mohr"},
    "پر": {"پَر": "par", "پُر": "por"}, "دم": {"دَم": "dam", "دُم": "dom"}, "سم": {"سَم": "sam", "سُم": "som"},
    "گرد": {"گِرد": "gerd", "گَرد": "gard"}, "ملک": {"مِلک": "melk", "مُلک": "molk"}, "در": {"دَر": "dar", "دُر": "dor"},
    "کرم": {"کِرم": "kerm"}, "شکر": {"شُکر": "shokr"},
}  # fmt: skip
WAYS = {
    "bare": lambda bare, marked, latin: bare,
    "marks": lambda bare, marked, latin: marked,
    "marks+sukun": lambda bare, marked, latin: re.sub(r"(?<=[^\u064b-\u0652])([\u0621-\u06cc])", "\\1\u0652", marked[:2] + marked[2:]),
    "marks+tag": lambda bare, marked, latin: f"{marked} [{marked} pronounced {latin}]",
    "tag": lambda bare, marked, latin: f"{bare} [{bare} pronounced {latin}]",
}
CARRIER = "کلمه‌ی بعدی اینه: {}."
VOICE = "An Iranian man in his thirties speaking clear, casual Tehrani Persian. Clean studio recording."
RATE = 16000


def items(engine: str, seeds: int) -> list[dict]:
    todo = [{"kind": "known", "vowel": v, "word": w, "say": w} for v, words in KNOWN.items() for w in words]
    for way, spell in WAYS.items():
        if engine == "pokka" and "tag" in way:
            continue
        for bare, readings in WORDS.items():
            for marked, latin in readings.items():
                vowel = re.search("[aeo]", latin)[0]
                todo.append({"kind": way, "vowel": vowel, "word": marked, "say": spell(bare, marked, latin)})
    return [one | {"seed": s, "name": f"{i:03d}-{s}"} for i, one in enumerate(todo) for s in range(1, seeds + 1)]


async def record(engine: str, server: str, seeds: int, folder: Path) -> list[dict]:
    import httpx

    folder.mkdir(parents=True, exist_ok=True)
    todo, slots = items(engine, seeds), asyncio.Semaphore(24)
    if engine == "pokka":
        from hamava import pokka

        for one in todo:
            path = folder / f"{one['name']}.wav"
            if not path.exists():
                path.write_bytes(pokka.speak(CARRIER.format(one["say"]), seed=one["seed"])[0])
        return todo
    async with httpx.AsyncClient(timeout=300, base_url=server) as client:

        async def make(one: dict, voice: str) -> None:
            path = folder / f"{one['name']}.wav"
            if path.exists():
                return
            body = {"input": CARRIER.format(one["say"]), "response_format": "wav", "stream": False, "seed": one["seed"]}
            body |= {"references": [{"audio": voice, "text": CARRIER.format("سنگ")}]} if voice else {"instructions": VOICE}
            async with slots:
                answer = await client.post("/v1/audio/speech", json=body | ({"tag_cfg": 1.5} if "tag" in one["kind"] else {}))
            answer.raise_for_status()
            path.write_bytes(answer.content)

        first = {"name": "voice", "kind": "voice", "say": "سنگ", "seed": 1}
        await make(first, "")
        voice = base64.b64encode((folder / "voice.wav").read_bytes()).decode()
        await asyncio.gather(*(make(one, voice) for one in todo))
    return todo


def load(path: Path) -> np.ndarray:
    from scipy.signal import resample_poly

    with wave.open(io.BytesIO(path.read_bytes())) as file:
        x, rate = np.frombuffer(file.readframes(file.getnframes()), "<i2") / 32768, file.getframerate()
    step = np.gcd(rate, RATE)
    return resample_poly(x, RATE // step, rate // step)


def spectrum(x: np.ndarray) -> np.ndarray | None:
    """The shape (mel cepstrum) of the last vowel: the loudest voiced frames after the last pause of the sentence."""
    size, hop = 400, 80
    frames = np.lib.stride_tricks.sliding_window_view(np.append(x[0], x[1:] - 0.97 * x[:-1]), size)[::hop] * np.hamming(size)
    power = np.abs(np.fft.rfft(frames, 1024)) ** 2
    low = 10 * np.log10(power[:, 6:64].sum(1) + 1e-9)  # 100-1000 Hz: vowels are loud here, s and sh are not
    loud = np.flatnonzero(low > low.max() - 30)
    if not len(loud):
        return None
    end = loud[-1]
    begin = max(0, end - 90)  # the last 0.45 s of voice
    quiet = np.flatnonzero(low[begin:end] < low.max() - 32)
    begin = begin + quiet[-1] + 1 if len(quiet) and end - begin - quiet[-1] > 12 else begin
    part = low[begin : end + 1]
    peak = begin + int(np.argmax(np.convolve(part, np.ones(5) / 5, "same")))
    points = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + 5500 / 700), 26) / 2595) - 1) / RATE * 1024
    bins = np.arange(power.shape[1])
    bank = np.array([np.interp(bins, points[i : i + 3], [0, 1, 0]) for i in range(24)])
    mel = np.log(power[max(begin, peak - 3) : peak + 4] @ bank.T + 1e-9).mean(0)
    n = np.arange(24)
    return np.array([(mel * np.cos(np.pi * k * (n + 0.5) / 24)).sum() for k in range(1, 11)])


def name(vector: np.ndarray, known: list[tuple[str, np.ndarray]]) -> str:
    """Linear discriminant: the nearest vowel, with the spread within the vowels taken into account."""
    centres = {v: np.mean([x for u, x in known if u == v], 0) for v in "aeo"}
    rest = np.array([x - centres[v] for v, x in known])
    inverse = np.linalg.inv(rest.T @ rest / len(rest) + np.eye(len(vector)) * 0.3)
    return min(centres, key=lambda v: (vector - centres[v]) @ inverse @ (vector - centres[v]))


def judge(todo: list[dict], folder: Path) -> dict:
    for one in todo:
        one["shape"] = spectrum(load(folder / f"{one['name']}.wav"))
    todo = [one for one in todo if one["shape"] is not None]
    known = [one for one in todo if one["kind"] == "known"]
    for one in todo:  # a known word is judged without its own recordings
        learn = [(k["vowel"], k["shape"]) for k in known if one["kind"] != "known" or k["word"] != one["word"]]
        one["heard"] = name(one.pop("shape") if one["kind"] != "known" else one["shape"], learn)
    summary = {}
    for one in todo:
        score = summary.setdefault(one["kind"], {"right": 0, "of": 0})
        score["right"] += one["heard"] == one["vowel"]
        score["of"] += 1
    rows = [{k: one[k] for k in ("kind", "word", "vowel", "heard", "seed")} for one in todo]
    return {"summary": summary, "rows": rows}


def main(engine: str, server: str, seeds: int) -> None:
    folder = ROOT / "outputs" / f"marks-{engine}"
    result = judge(asyncio.run(record(engine, server, seeds, folder)), folder)
    for way, score in result["summary"].items():
        print(f"{'words with one reading' if way == 'known' else way:24} {score['right']}/{score['of']} = {score['right'] / score['of']:.0%}")
    for word in dict.fromkeys(r["word"] for r in result["rows"] if r["kind"] != "known"):
        print(word, {way: "".join(r["heard"] for r in result["rows"] if r["kind"] == way and r["word"] == word) for way in WAYS})
    store = ROOT / "benchmarks" / "marks.json"
    scores = json.loads(store.read_text("utf-8")) if store.exists() else {}
    scores[engine] = result["summary"]
    store.write_text(json.dumps(scores, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine", choices=("zonos", "pokka"))
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--seeds", type=int, default=3)
    options = parser.parse_args()
    main(options.engine, options.server, options.seeds)

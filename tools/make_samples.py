"""Make the README's samples: python tools/make_samples.py [--takes 2] [--only story,...] [--server URL] [--dry-run]

Every take is transcribed and the closest to the text is kept in samples/. A take costs two requests on the Space and
none on the local model or on your own server. Needs PyAV for the MP3 files (it is in requirements-local.txt).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import sys
import wave
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from hamava import backends, config  # noqa: E402
from hamava.app import _prepare  # noqa: E402
from hamava.fa import similarity  # noqa: E402
from hamava.loudness import level_wav  # noqa: E402

FOLDER = ROOT / "samples"
START, END = "<!-- samples -->", "<!-- /samples -->"
WOMAN = (
    "A seventy-eight-year-old Iranian woman speaking casual, modern, everyday Tehrani Persian. Low-pitched, husky, slightly "
    "hoarse voice that has clearly aged. Unhurried and intimate, as if chatting with family in her living room."
)
CASUAL = "An Iranian man in his thirties speaking casual, everyday Tehrani Persian, relaxed and friendly, like talking to a friend."
STORY = (
    "[warm] بیا عزیزم، بیا بشین پیش خودم. [pause:0.5] یه چیزی برات تعریف کنم، مالِ وقتیه که خودم هم‌سن تو بودم. [pause:0.7] "
    "یه شب زمستون بود، برف تا زانو نشسته بود. [pause:0.4] همهْ خواب بودن، که یهو... [gasps] یکی محکم زد به در! [pause:0.6] "
    "[quietly, worried] مادرم یواش گفت: این وقت شب، کی می‌تونه باشه؟ [pause:0.6] [surprised] در رو که باز کردیم، دیدیم "
    "یه بچه‌گربه‌ی کوچولو، خیسِ خیس، داره می‌لرزه! [pause:0.5] [laughs warmly] الهی بمیرم! آوردیمش کنار بخاری، "
    "یه کاسهْ شیر هم گذاشتیم جلوش. [pause:0.5] [tender] از اون شب به بعد، دیگه مالِ خودمون بود."
)
WORM = "کرم خاکی رو تو باغچه دیدم، ولی گل سرخ خوشگله تو گلدون خونه‌ست."
GUIDED = {"instruction_cfg": 1.8}

# name: (Persian title, English title, text, diacritics level, voice, pauses, guidance)
SAMPLES = {
    "story": ("خاطرهٔ مادربزرگ، با احساس", "A grandmother's memory, with emotion", STORY, "smart", WOMAN, True, {**GUIDED, "tag_cfg": 1.3}),
    "chat": (
        "گپ دوستانه", "Casual chat",
        "سلام! چطوری؟ کجایی تو، پیدات نیست؟ [laughs] امروز هوا خیلی خوبه، بیا بریم بیرون یه قهوه بخوریم. مهمونِ من!",
        "smart", CASUAL, False, GUIDED,
    ),
    "vowels": (
        "آیا مدل اعراب را می‌خواند؟", "Does the model read vowel marks?",
        "این گُله، اون گِله. این کِرمه، اون کَرَمه. اون مَرد، دیشب مُرد. این شِکَره، اون شُکره.",
        "normalize", CASUAL, False, GUIDED,
    ),
    "marks-off": ("بدون اعراب", "No marks", WORM, "off", CASUAL, False, GUIDED),
    "marks-smart": ("کلمات چندخوانشی (پیش‌فرض)", "Ezafe and homographs (default)", WORM, "smart", CASUAL, False, GUIDED),
    "marks-full": ("اعراب کامل", "Every vowel", WORM, "full", CASUAL, False, GUIDED),
}  # fmt: skip


def mp3(data: bytes, path: Path) -> None:
    import av

    with wave.open(io.BytesIO(data)) as source:
        rate, pcm = source.getframerate(), np.frombuffer(source.readframes(source.getnframes()), "<i2")
    frame = av.AudioFrame.from_ndarray(pcm[None].copy(), format="s16", layout="mono")
    frame.sample_rate = rate
    resampler = av.AudioResampler("s16p", "mono", rate, frame_size=1152)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libmp3lame", rate=rate, layout="mono")
        stream.codec_context.bit_rate = 128_000
        for piece in [*resampler.resample(frame), *resampler.resample(None), None]:
            out.mux(stream.encode(piece))


def table(results: dict[str, dict], persian: bool) -> str:
    head = "| نمونه | متن فرستاده‌شده به مدل | تطابق |" if persian else "| Sample | Text sent to the model | Match |"
    rows = [
        f"| [▶ {SAMPLES[name][0 if persian else 1]}](samples/{name}.mp3?raw=true) | {r['text']} | {r['match']:.0%} |"
        for name, r in results.items()
    ]
    return "\n".join([START, "", head, "|---|---|---|", *rows, "", END])


def write_readmes(results: dict[str, dict], root: Path = ROOT) -> None:
    for name in ("README.md", "README.en.md"):
        page = (root / name).read_text("utf-8")
        before, rest = page.split(START)
        after = rest.split(END)[1]
        (root / name).write_text(before + table(results, name == "README.md") + after, "utf-8", newline="\n")


async def main(names: list[str], takes: int, dry: bool, server: str = "") -> None:
    store = FOLDER / "samples.json"
    results = json.loads(store.read_text("utf-8")) if store.exists() else {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=30), verify=config.tls()) as client:
        backend = None if dry else backends.create(config.settings() | ({"backend": "server", "server_url": server} if server else {}), client)
        for name in names:
            _, _, written, level, voice, pauses, guidance = SAMPLES[name]
            text = _prepare(written, level)
            print(f"{name}: {text}", flush=True)
            for seed in range(1, takes + 1) if backend else ():
                job = backends.Speech(text=text, clips=[], description=voice, pauses=pauses, guidance=guidance, sampling={"seed": seed})
                audio = (await backend.speech(job)).audio
                if not audio:
                    continue
                audio = level_wav(audio)
                config.OUTPUTS.mkdir(exist_ok=True)
                (config.OUTPUTS / f"sample-{name}-{seed}.wav").write_bytes(audio)
                heard = (await backend.transcribe(base64.b64encode(audio).decode(), "", False, False)).text
                match = similarity(written, heard)
                print(f"  seed {seed}: {match:.0%} {heard}", flush=True)
                if seed == 1 or name not in results or match > results[name]["match"]:
                    FOLDER.mkdir(exist_ok=True)
                    mp3(audio, FOLDER / f"{name}.mp3")
                    results[name] = {"text": text, "match": round(match, 3), "seed": seed}
                    ordered = {n: results[n] for n in SAMPLES if n in results}
                    store.write_text(json.dumps(ordered, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
                    write_readmes(ordered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--takes", type=int, default=2)
    parser.add_argument("--only", default=",".join(SAMPLES))
    parser.add_argument("--server", default="", help="a zonos3-serve server, instead of the backend in the settings")
    parser.add_argument("--dry-run", action="store_true", help="show the texts without using the model")
    options = parser.parse_args()
    try:
        asyncio.run(main(options.only.split(","), options.takes, options.dry_run, options.server))
    except backends.BackendError as error:
        raise SystemExit(f"stopped: {error}") from None

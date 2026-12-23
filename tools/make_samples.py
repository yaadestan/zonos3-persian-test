"""Make the README's samples: python tools/make_samples.py [--takes 2] [--only story,...] [--server URL] [--dry-run]

Every take is transcribed and the closest to the text is kept in docs/samples/. A take costs two requests on the Space
and none on the local model or on your own server. Needs PyAV for the MP3 files (it is in requirements-local.txt).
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
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from hamava import backends, config  # noqa: E402
from hamava.app import _prepare  # noqa: E402
from hamava.fa import pronounce, similarity  # noqa: E402
from hamava.loudness import level_wav  # noqa: E402

FOLDER = ROOT / "docs" / "samples"
PAGE = "https://yaadestan.github.io/zonos3-persian-test/"
START, END = "<!-- samples -->", "<!-- /samples -->"
WOMAN = (
    "A seventy-eight-year-old Iranian woman speaking casual, modern, everyday Tehrani Persian. Low-pitched, husky, slightly "
    "hoarse voice that has clearly aged. Unhurried and intimate, as if chatting with family in her living room."
)
CASUAL = "An Iranian man in his thirties speaking casual, everyday Tehrani Persian, relaxed and friendly, like talking to a friend."
STORY = (
    "[warm] بیا عزیزم، بیا بشین پیش خودم. [pause:0.5] یه چیزی برات تعریف کنم، مالِ وقتیه که خودمم قدِ تو بودم. [pause:0.7] "
    "یه شب زمستون بود، برف اومده بود تا زانو. [pause:0.4] همهْ خواب بودن، که یهو... [gasps] یکی محکم زد به در! [pause:0.6] "
    "مامانم یواش گفت: [whispering, worried, asking] این وقت شب کیه آخه؟ [pause:0.6] [surprised] در رو که باز کردیم، دیدیم "
    "یه بچه‌گربه‌ی کوچولو، خیسِ خیس، داره می‌لرزه! [pause:0.5] [tender, with pity] الهی بمیرم! آوردیمش بغلِ بخاری، "
    "یه کاسهْ شیر هم گذاشتیم جلوش. [pause:0.5] [warm, smiling] از اون شب به بعد، دیگه مالِ خودمون بود."
)
WORM = "[amazed, telling a friend] یه کرم خاکی تو باغچه دیدم، انقد گنده بود! [cheerful, casual] گل سرخ خونه‌مونم گذاشتم تو گلدون."
GUIDED = {"instruction_cfg": 1.8}
TAGGED = {"instruction_cfg": 1.8, "tag_cfg": 1.5}


@dataclass
class Sample:
    title: tuple[str, str]  # Persian, English
    shows: tuple[str, str]
    text: str
    voice: str = CASUAL
    level: str = "smart"
    pauses: bool = False
    guidance: dict = field(default_factory=lambda: GUIDED)
    clone: str = ""  # the sample whose voice it borrows
    seconds: float = 0  # a sound, not speech


SAMPLES = {
    "story": Sample(
        ("خاطرهٔ مادربزرگ", "A grandmother's memory"),
        ("احساس‌های پشت‌سرهم، خنده، نفسِ حبس‌شده و مکث", "Changing emotions, a laugh, a gasp and timed pauses"),
        STORY, WOMAN, pauses=True, guidance={"instruction_cfg": 1.8, "tag_cfg": 1.3},
    ),
    "emotions": Sample(
        ("یک جمله، چهار حس", "One sentence, four moods"),
        ("همان کلمات با شادی، بغض، عصبانیت و پچ‌پچ", "The same words happy, tearful, angry and whispered"),
        "[overjoyed, laughing] وای، بالاخره اومدی! [pause:0.9] [crying, voice breaking] وای... بالاخره اومدی... [pause:0.9] "
        "[furious, shouting] وای! بالاخره اومدی؟! [pause:0.9] [whispering secretly] وای، بالاخره اومدی.",
        "A young Iranian actress with a very expressive voice, speaking casual Tehrani Persian. Clean studio recording.",
        pauses=True, guidance=TAGGED,
    ),
    "reactions": Sample(
        ("صداهای غیرکلامی", "Sounds between the words"),
        ("خمیازه، آه، نفسِ حبس‌شده و خنده", "A yawn, a sigh, a gasp and a laugh"),
        "[yawns] وای، دیشب اصلاً نخوابیدم. [sighs] همسایه‌مون تا صبح مهمونی داشت! [gasps] وای، ساعت هشت شد؟! [laughs] بدو که دیرم شد!",
        level="normalize", guidance=TAGGED,
    ),
    "dialogue": Sample(
        ("گفتگوی دو نفر", "Two people talking"),
        ("دو گوینده در یک بار ساخت", "Two speakers made in one go"),
        "[speaker:1] الو، سلام! کجایی تو؟ نیم ساعته این‌جا وایسادم! [speaker:2] [laughs nervously] ببخشید، تو ترافیک گیر کردم. "
        "پنج دقیقه دیگه می‌رسم. [speaker:1] [annoyed] نیم ساعت پیش هم همینو گفتی! [speaker:2] خب این دفعه دیگه راست می‌گم، به جونِ خودم!",
        "[speaker:1] A young Iranian woman speaking casual Tehrani Persian, impatient. "
        "[speaker:2] A young Iranian man speaking casual Tehrani Persian, embarrassed and funny.",
        level="normalize",
    ),
    "commentator": Sample(
        ("گزارشگر فوتبال", "A football commentator"),
        ("ساخت صدا فقط از روی توصیف، با هیجانِ رو به اوج", "A voice made from a description only, with rising excitement"),
        "[fast, excited] توپ رو می‌گیره، از یکی رد می‌شه، از دومی هم رد می‌شه! [building up] حالا خودشه و دروازه‌بان... شوت می‌زنه... "
        "[screaming with joy] تویِ دروازه! گُل! گُل! چه گُلی زد!",
        "An Iranian football commentator on live television, a man with a powerful, hoarse voice, very fast and extremely excited, casual Persian.",
        level="off",
        guidance=TAGGED,
    ),
    "chat": Sample(
        ("گپ دوستانه", "Casual chat"),
        ("فارسیِ محاوره‌ایِ روزمره", "Everyday spoken Persian"),
        "[cheerful, greeting a close friend] سلام! چطوری؟ [teasing] کجایی تو، پیدات نیست؟ [laughs] [casual, inviting] هوا امروز خیلی خوبه، پاشو بیا بریم بیرون یه قهوه بزنیم. [playful] مهمونِ من!",
        guidance=TAGGED,
    ),
    "clone": Sample(
        ("همان صدا، به انگلیسی", "The same voice, in English"),
        ("تقلید صدای «گپ دوستانه» به یک زبان دیگر", "The voice of “Casual chat” cloned into another language"),
        "Hey, it's me again! Same voice, but now I'm speaking English. [laughs] Pretty cool, right?",
        voice="", level="off", guidance={"reference_cfg": 1.5}, clone="chat",
    ),
    "mixed": Sample(
        ("فارسی و انگلیسی قاطی", "Persian and English mixed"),
        ("کلمه‌های انگلیسی وسط جملهٔ فارسی", "English words inside a Persian sentence"),
        "[casual, a bit rushed] ببین، اون file رو برات email کردم. یه نگاه بهش بنداز، تا شب بهم feedback بده که فردا deadline داریم!",
        guidance=TAGGED,
    ),
    "numbers": Sample(
        ("ساعت، مبلغ و درصد", "Time, money and percent"),
        ("تبدیل عدد به گفتارِ خودمونی، پیش از رسیدن به مدل", "Numbers written out as speech before the model sees them"),
        "[casual, excited about a bargain] بلیتش ۲۵۰٬۰۰۰ تومنه، ولی با ۲۰٪ تخفیف می‌شه ۲۰۰٬۰۰۰ تومن. [reminding a friend] شنبه ساعت ۷:۳۰ دَمِ در باش!",
        guidance=TAGGED,
    ),
    "twister": Sample(
        ("زبون‌گیر", "A tongue twister"),
        ("تلفظ «س» و «ش» پشت‌سرهم، اول آروم و بعد تند", "Alternating s and sh, first slowly and then fast"),
        "[slowly, carefully] شیش سیخ جیگر، سیخی شیش هزار! [pause:0.6] [very fast] شیش سیخ جیگر، سیخی شیش هزار! شیش سیخ جیگر، سیخی شیش هزار! "
        "[laughs] وای، زبونم گِره خورد!",
        level="normalize", pauses=True, guidance=TAGGED,
    ),
    "vowels": Sample(
        ("آیا مدل اعراب را می‌خواند؟", "Does the model read vowel marks?"),
        ("کلمه‌هایی با یک املا و دو تلفظ", "Words with one spelling and two pronunciations"),
        "این گُله [گُله pronounced gole]، اون گِله [گِله pronounced gele]. این کِرمه [کِرمه pronounced kerme]، اون کَرَمه [کَرَمه pronounced karame]. "
        "اون مَرده [مَرده pronounced marde]، دیشب مُرد [مُرد pronounced mord]. این شِکَره [شِکَره pronounced shekare]، اون شُکره [شُکره pronounced shokre].",
        level="normalize", guidance=TAGGED,
    ),
    "marks-off": Sample(
        ("بدون اعراب", "No marks"), ("مدل خودش مصوت‌ها را حدس می‌زند", "The model guesses the vowels"), WORM, level="off", guidance=TAGGED
    ),
    "marks-smart": Sample(
        ("اعراب هوشمند (پیش‌فرض)", "Smart marks (default)"),
        ("همان جمله، با کسرهٔ اضافه و اعراب کلمه‌های چندخوانشی", "The same sentence with ezafe and homographs marked"), WORM, guidance=TAGGED,
    ),
    "sound": Sample(
        ("بارون روی شیروونی", "Rain on a tin roof"),
        ("ساخت صدای محیط از روی توصیف (فقط با سرور رسمی)", "A sound made from a description (official server only)"),
        "Heavy rain falling on a tin roof with distant rolling thunder", voice="", level="off", seconds=10,
    ),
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
    side = 0 if persian else 1
    head = "| نمونه | چه چیزی را نشان می‌دهد | متن فرستاده‌شده به مدل | تطابق (ماشینی) |" if persian else "| Sample | What it shows | Text sent to the model | Match (automatic) |"
    rows = [
        f"| [▶ {SAMPLES[name].title[side]}]({PAGE}#{name}) | {SAMPLES[name].shows[side]} | {r['text']} | "
        f"{'–' if r['match'] is None else format(r['match'], '.0%')} |"
        for name, r in results.items()
    ]
    return "\n".join([START, "", head, "|---|---|---|---|", *rows, "", END])


def write(results: dict[str, dict], root: Path = ROOT) -> None:
    """samples.json, which the samples page reads, and the tables of the READMEs."""
    ordered = {n: results[n] | {"title": s.title, "shows": s.shows} for n, s in SAMPLES.items() if n in results}
    (FOLDER / "samples.json").write_text(json.dumps(ordered, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    for name in ("README.md", "README.en.md"):
        page = (root / name).read_text("utf-8")
        before, rest = page.split(START)
        after = rest.split(END)[1]
        (root / name).write_text(before + table(ordered, name == "README.md") + after, "utf-8", newline="\n")


async def make(backend, name: str, takes: int, results: dict[str, dict]) -> None:
    sample = SAMPLES[name]
    text = _prepare(sample.text, sample.level)
    text = text if sample.level == "off" else pronounce(text)
    clips = []
    if sample.clone:
        source = SAMPLES[sample.clone]
        voice = config.OUTPUTS / f"sample-{sample.clone}-{results[sample.clone]['seed']}.wav"
        clips = [backends.Clip(base64.b64encode(voice.read_bytes()).decode(), _prepare(source.text, source.level))]

    async def take(seed: int) -> tuple[float | None, int, bytes, str]:
        if sample.seconds:
            result = await backend.sound(text, sample.seconds, seed)
        else:
            job = backends.Speech(text, clips, sample.voice, sample.pauses, sample.guidance, {"seed": seed})
            result = await backend.speech(job)
        if not result.audio:
            return 0, seed, b"", ""
        audio = level_wav(result.audio)
        (config.OUTPUTS / f"sample-{name}-{seed}.wav").write_bytes(audio)
        if sample.seconds:
            return None, seed, audio, ""
        heard = (await backend.transcribe(base64.b64encode(audio).decode(), "", False, False)).text
        return round(similarity(text, re.sub(r"(ه[اه]?){3,}|\bHa(ha)+\b", " ", heard)), 3), seed, audio, heard

    made = await asyncio.gather(*(take(seed) for seed in range(1, takes + 1)))
    lines = [f"  seed {seed}: {'-' if match is None else format(match, '.0%')} {heard}" for match, seed, _, heard in made]
    print("\n".join([f"{name}: {text}", *lines]), flush=True)
    match, seed, audio, _ = max(made, key=lambda m: m[0] or 0)
    mp3(audio, FOLDER / f"{name}.mp3")
    results[name] = {"text": text, "match": match, "seed": seed}
    write(results)


async def main(names: list[str], takes: int, dry: bool, server: str = "") -> None:
    if dry:
        for name in names:
            text = _prepare(SAMPLES[name].text, SAMPLES[name].level)
            print(f"{name}: {text if SAMPLES[name].level == 'off' else pronounce(text)}")
        return
    store = FOLDER / "samples.json"
    results = json.loads(store.read_text("utf-8")) if store.exists() else {}
    FOLDER.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS.mkdir(exist_ok=True)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=30), verify=config.tls()) as client:
        backend = backends.create(config.settings() | ({"backend": "server", "server_url": server} if server else {}), client)
        names = [n for n in names if not SAMPLES[n].seconds or "sound" in backend.features]
        # A clone needs the sample it borrows from, so it comes last.
        for group in ([n for n in names if not SAMPLES[n].clone], [n for n in names if SAMPLES[n].clone]):
            if server:
                await asyncio.gather(*(make(backend, n, takes, results) for n in group))
            else:
                for n in group:
                    await make(backend, n, takes, results)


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

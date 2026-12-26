"""Pokka 1.0 (https://huggingface.co/bgub/pokka) on this computer's processor: a small speech model to compare ZONOS3 with.

It speaks 25 languages, Persian among them, and copies a voice from a clip of 3-5 seconds. It has no tags, descriptions or
transcription, and takes one language at a time.
"""

from __future__ import annotations

import base64
import importlib
import importlib.util
import io
import re
import threading

import numpy as np

from .backends import BackendError, wav
from .download import POKKA_DIR, POKKA_FILES

RATE = 24000
_busy = threading.Lock()
_model = None
_PAUSE = re.compile(r"\[pause:(\d+(?:\.\d+)?)\]")
_SPEAKER = re.compile(r"\[speaker:(\d+)\]")
_TAG = re.compile(r"\[[^\]]*\]")
_PERSIAN = re.compile(r"[\u0600-\u06ff]")
TURN = 0.35  # seconds between two speakers
PACE = 12  # letters a second, roughly, in either script
TAKES = 6
BANDS = (150, 300, 600, 1200, 2400, 4500, 8000)  # Hz
LIMITS = np.array([3, 4, 6, 8, 10, 12, 12])  # dB; the lowest bands carry the pitch, which belongs to the voice
NARRATOR = 1


def ready() -> bool:
    importlib.invalidate_caches()
    return bool(importlib.util.find_spec("pokka")) and all((POKKA_DIR / name).exists() for name in POKKA_FILES)


def pieces(text: str) -> list[tuple[str, float]]:
    """(text, silence after it in seconds): ``[pause:x]`` becomes a real silence and the other tags, which would be read out, go."""
    parts = _PAUSE.split(text)
    said = [re.sub(r"\s+", " ", _TAG.sub(" ", part)).strip() for part in parts[::2]]
    return [(words, float(silence)) for words, silence in zip(said, [*parts[1::2], 0], strict=True) if words or float(silence)]


def turns(text: str) -> list[tuple[int, str]]:
    """(speaker, words) in order; what stands before the first ``[speaker:n]`` belongs to speaker 1."""
    parts = _SPEAKER.split(text)
    return [(int(who), words) for who, words in zip(["1", *parts[1::2]], parts[::2], strict=True) if words.strip()]


def _trim(sound: np.ndarray) -> np.ndarray:
    loud = np.flatnonzero(np.abs(sound) > 0.01)
    return sound[max(0, loud[0] - RATE // 40) : loud[-1] + RATE // 12] if len(loud) else sound


def _hisses(sound: np.ndarray) -> bool:
    """Whether the level stays the same for about 0.7 s. In speech it moves by many dB from one syllable to the next."""
    size = RATE // 20
    blocks = sound[: len(sound) // size * size].reshape(-1, size)
    if len(blocks) < 13:
        return False
    level = 20 * np.log10(np.sqrt((blocks**2).mean(1)) + 1e-6)
    near = np.lib.stride_tricks.sliding_window_view(level, 8)
    steady = (np.ptp(near, axis=1) < 5) & (near.mean(1) > -45)
    return bool(np.lib.stride_tricks.sliding_window_view(steady, 6).all(1).any())


def _take(model, words: str, lang: str, seed: int, **options) -> tuple[np.ndarray, float]:
    """One sentence group. Now and then Pokka drags a sentence out, drops its end or goes on with seconds of hiss, so such a take is
    made again with the next seed; if none is right, the closest one without hiss stays."""
    expected = max(0.5, sum(c.isalnum() for c in words) / PACE)
    takes, spent = [], 0.0
    for shift in range(TAKES):
        audio, info = model.generate(words, lang, seed=seed + shift, **options)
        spent += info["elapsed_s"]
        takes.append(_trim(audio))
        if 0.6 * expected < len(takes[-1]) / RATE < 1.6 * expected + 0.5 and not _hisses(takes[-1]):
            break
    return min(takes, key=lambda take: (_hisses(take), abs(len(take) / RATE - expected))), spent


def _tone(sound: np.ndarray) -> np.ndarray:
    """The average spectrum of the speech in dB, at the centres of ``BANDS``, without its loudness."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(sound, (0, max(0, 2048 - len(sound)))), 2048)[::512] * np.hanning(
        2048
    )
    power = np.abs(np.fft.rfft(frames)) ** 2
    energy = power.sum(1)
    power = power[energy >= np.percentile(energy, 95) / 100].mean(0) + 1e-12
    hertz = np.fft.rfftfreq(2048, 1 / RATE)
    tone = np.array([10 * np.log10(power[(hertz >= c / 1.4) & (hertz < c * 1.4)].mean()) for c in BANDS])
    return tone - tone[1:5].mean()


def one_room(sounds: list[tuple[int, np.ndarray]]) -> np.ndarray:
    """Joins the turns of a scene as if its characters stood in one room. Pokka copies the room of each clip too: one is bright and
    close, the next dull and far. Their voices move toward the tone they have in common. The narrator, speaker 1, stays as is,
    outside the scene."""
    tones = {who: _tone(np.concatenate([s for w, s in sounds if w == who])) for who, _ in sounds if who != NARRATOR}
    common = np.mean(list(tones.values()), axis=0)
    parts = []
    for who, sound in sounds:
        if who == NARRATOR:
            parts.append(sound)
            continue
        gain = np.clip(common - tones[who], -LIMITS, LIMITS)
        size = len(sound) + RATE // 10
        hertz = np.fft.rfftfreq(size, 1 / RATE)
        curve = 10 ** (np.interp(np.log(hertz + 1), np.log(np.array(BANDS) + 1.0), gain) / 20)
        parts.append(np.fft.irfft(np.fft.rfft(sound, size) * curve, size)[: len(sound)])
    return np.concatenate(parts).astype("f4")


def _load():
    global _model
    if _model is None:
        from pokka import PokkaTTS

        _model = PokkaTTS.from_pretrained(str(POKKA_DIR), backend="cpu")
    return _model


def _voice(model, clip: str):
    import av

    try:
        with av.open(io.BytesIO(base64.b64decode(clip))) as source:
            resampler = av.AudioResampler("flt", "mono", RATE)
            frames = [f.to_ndarray()[0] for frame in source.decode(audio=0) for f in resampler.resample(frame)]
            frames += [f.to_ndarray()[0] for f in resampler.resample(None)]
    except (av.FFmpegError, IndexError) as exc:
        raise ValueError("the clip could not be read as audio") from exc
    return model.encode_voice(np.concatenate(frames), sample_rate=RATE)


def speak(
    text: str, clip: str = "", temperature: float = 0.2, pause: float = 0.11, seed: int = 1, cast: dict[int, str] | None = None
) -> tuple[bytes, dict]:
    """A WAV file and its timing. ``cast`` has the clip of each ``[speaker:n]``; ``clip`` is the voice of all the others."""
    if not ready():
        raise BackendError("Pokka is not installed yet; press its install button")
    todo = [(who, pieces(words)) for who, words in turns(text)]
    if not any(words for _, turn in todo for words, _ in turn):
        raise ValueError("there is no text to speak")
    with _busy:
        model = _load()
        clips = {who: (cast or {}).get(who, clip) for who, _ in todo}
        voices = {who: _voice(model, data) if data else None for who, data in clips.items()}
        sound, spent = [], 0.0  # sound: (speaker, samples)
        for index, (who, turn) in enumerate(todo):
            if index and who != todo[index - 1][0]:
                sound.append((who, np.zeros(int(TURN * RATE), "f4")))
            for words, silence in turn:
                if words:
                    lang = "fa" if _PERSIAN.search(words) else "en"
                    audio, took = _take(model, words, lang, seed, voice=voices[who], temp=temperature, pause_seconds=pause)
                    sound.append((who, audio))
                    spent += took
                sound.append((who, np.zeros(int(silence * RATE), "f4")))
    joined = (
        one_room(sound)
        if len({clips[who] for who, _ in todo if who != NARRATOR}) > 1
        else np.concatenate([samples for _, samples in sound])
    )
    return wav((np.clip(joined, -1, 1) * 32767).astype("<i2").tobytes(), RATE), {
        "seconds": round(len(joined) / RATE, 2), "elapsed": round(spent, 2),
    }  # fmt: skip

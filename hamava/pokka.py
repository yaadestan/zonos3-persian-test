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
_TAG = re.compile(r"\[[^\]]*\]")
_PERSIAN = re.compile(r"[\u0600-\u06ff]")


def ready() -> bool:
    importlib.invalidate_caches()
    return bool(importlib.util.find_spec("pokka")) and all((POKKA_DIR / name).exists() for name in POKKA_FILES)


def pieces(text: str) -> list[tuple[str, float]]:
    """(text, silence after it in seconds): ``[pause:x]`` becomes a real silence and the other tags, which would be read out, go."""
    parts = _PAUSE.split(text)
    said = [re.sub(r"\s+", " ", _TAG.sub(" ", part)).strip() for part in parts[::2]]
    return [(words, float(silence)) for words, silence in zip(said, [*parts[1::2], 0], strict=True) if words or float(silence)]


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


def speak(text: str, clip: str = "", temperature: float = 0.2, pause: float = 0.11, seed: int = 1) -> tuple[bytes, dict]:
    """A WAV file and its timing."""
    if not ready():
        raise BackendError("Pokka is not installed yet; press its install button")
    todo = pieces(text)
    if not any(words for words, _ in todo):
        raise ValueError("there is no text to speak")
    with _busy:
        model = _load()
        voice = _voice(model, clip) if clip else None
        sound, spent = [], 0.0
        for words, silence in todo:
            if words:
                lang = "fa" if _PERSIAN.search(words) else "en"
                audio, info = model.generate(words, lang, voice=voice, temp=temperature, seed=seed, pause_seconds=pause)
                sound.append(audio)
                spent += info["elapsed_s"]
            sound.append(np.zeros(int(silence * RATE), "f4"))
    joined = np.concatenate(sound)
    return wav((np.clip(joined, -1, 1) * 32767).astype("<i2").tobytes(), RATE), {
        "seconds": round(len(joined) / RATE, 2), "elapsed": round(spent, 2),
    }  # fmt: skip

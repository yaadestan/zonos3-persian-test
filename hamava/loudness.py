"""Evens out the level of generated speech, which can drop by 20 dB inside one clip (soft voices most of all)."""

from __future__ import annotations

import io
import wave

import numpy as np

TARGET_DB = -20.0  # RMS of speech
CEILING = 0.89  # -1 dBFS
KEEP_DB = 4.0  # how far a phrase may stay above or below the target, so that a whisper is still a whisper
MAX_GAIN_DB = 30.0
HOP_S, SMOOTH_S = 0.05, 0.6


def _smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    reach = int(4 * sigma) + 1
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    return np.convolve(np.pad(x, reach, mode="edge"), kernel / kernel.sum(), mode="valid")


def level(x: np.ndarray, rate: int) -> np.ndarray:
    """Mono samples in -1..1 with each phrase near ``TARGET_DB`` and no peak above ``CEILING``."""
    hop = int(rate * HOP_S)
    count = -(-len(x) // hop)
    if count < 2:
        return x
    blocks = np.pad(x, (0, count * hop - len(x))).reshape(count, hop)
    db = 10 * np.log10((blocks**2).mean(1) + 1e-12)
    # Speech stands out from its own surroundings: compare with the loudest block within one second.
    near = int(1 / HOP_S)
    loudest = np.lib.stride_tricks.sliding_window_view(np.pad(db, near, mode="edge"), 2 * near + 1).max(1)
    speech = (db > -65) & (db > loudest - 15) & (db > np.percentile(db, 95) - 35)
    if not speech.any():
        return x
    where = np.flatnonzero(speech)
    local = _smooth(np.interp(np.arange(count), where, db[where]), SMOOTH_S / HOP_S)
    middle = np.median(local[where])
    gain = TARGET_DB + np.clip(local - middle, -KEEP_DB, KEEP_DB) - local
    gain = np.minimum(gain, MAX_GAIN_DB)
    centres = (np.arange(count) + 0.5) * hop
    y = x * 10 ** (np.interp(np.arange(len(x)), centres, gain) / 20)
    # Limiter: the gain each 5 ms needs, held over its neighbours, then smoothed.
    step = max(1, int(rate * 0.005))
    n = -(-len(y) // step)
    peaks = np.abs(np.pad(y, (0, n * step - len(y)))).reshape(n, step).max(1)
    need = np.minimum(1, CEILING / np.maximum(peaks, 1e-9))
    held = np.lib.stride_tricks.sliding_window_view(np.pad(need, 4, mode="edge"), 9).min(1)
    held = np.convolve(np.pad(held, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    return np.clip(y * np.interp(np.arange(len(y)), (np.arange(n) + 0.5) * step, held), -CEILING, CEILING)


def level_wav(data: bytes) -> bytes:
    """The same for a WAV file; anything but 16-bit mono comes back as it is."""
    try:
        with wave.open(io.BytesIO(data)) as source:
            if source.getsampwidth() != 2 or source.getnchannels() != 1:
                return data
            rate, raw = source.getframerate(), source.readframes(source.getnframes())
    except (wave.Error, EOFError):
        return data
    y = level(np.frombuffer(raw, "<i2") / 32768.0, rate)
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(np.round(y * 32767).astype("<i2").tobytes())
    return out.getvalue()

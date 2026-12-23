"""The music and scene sounds of the plays. ZONOS3-Small rarely makes the sound that was asked for, so only animals and
nature come from it (stories/sounds, each checked); the rest is computed here."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np

RATE = 44100
FOLDER = Path(__file__).resolve().parent.parent / "stories" / "sounds"


def _time(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * RATE)) / RATE


def _add(out: np.ndarray, x: np.ndarray, at: float) -> None:
    i = int(at * RATE)
    n = min(len(x), len(out) - i)
    if n > 0:
        out[i : i + n] += x[:n]


def _band(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """Keep the frequencies between ``low`` and ``high`` Hz, with soft edges."""
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    gain = 1 / (1 + (low / np.maximum(f, 1)) ** 4) / (1 + (f / high) ** 4)
    return np.fft.irfft(np.fft.rfft(x) * gain, len(x))


def _room(x: np.ndarray, seconds: float = 1.2, wet: float = 0.25) -> np.ndarray:
    """A soft reverberation."""
    t = _time(seconds)
    tail = _band(np.random.default_rng(1).standard_normal(len(t)) * np.exp(-5 * t / seconds), 200, 5000)
    size = len(x) + len(tail)
    echo = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(tail / np.sqrt((tail**2).sum()), size), size)[: len(x)]
    return x + wet * echo


def _pluck(midi: float, seconds: float = 2.6, soft: float = 1.0) -> np.ndarray:
    """A tooth of a music box: a pure tone with two quickly fading, slightly inharmonic partials."""
    f, t = 440 * 2 ** ((midi - 69) / 12), _time(seconds)
    tone = np.sin(2 * np.pi * f * t) * np.exp(-2.4 * t) + 0.28 * np.sin(2 * np.pi * 2.76 * f * t) * np.exp(-9 * t)
    tone += 0.12 * np.sin(2 * np.pi * 5.4 * f * t) * np.exp(-22 * t)
    return soft * tone * np.minimum(1, t / 0.003)


def lullaby(seconds: float) -> np.ndarray:
    """A small lullaby of our own in three-four time, for a music box."""
    out, beat = np.zeros(int(seconds * RATE)), 0.46
    melody = [(76, 2), (79, 1), (77, 2), (74, 1), (76, 1), (74, 1), (72, 1), (74, 3), (72, 2), (76, 1), (79, 2), (81, 1), (79, 1), (77, 1),
              (76, 1), (74, 2), (71, 1), (72, 3), (81, 2), (79, 1), (77, 2), (76, 1), (74, 1), (76, 1), (77, 1), (79, 3), (76, 2), (74, 1),
              (72, 2), (69, 1), (71, 1), (74, 1), (71, 1), (72, 6)]  # fmt: skip
    chords = [(48, 64, 67), (53, 65, 69), (55, 62, 65), (55, 62, 67), (48, 64, 67), (53, 65, 69), (55, 62, 65), (48, 64, 67),
              (53, 65, 69), (48, 64, 67), (50, 65, 69), (55, 62, 67), (48, 64, 67), (45, 60, 64), (55, 62, 65), (48, 64, 67)]  # fmt: skip
    at = 0.1
    while at < seconds:
        start = at
        for note, length in melody:
            _add(out, _pluck(note, soft=0.9), at)
            at += length * beat
        for bar, (bass, *upper) in enumerate(chords):
            _add(out, _pluck(bass + 12, soft=0.45), start + bar * 3 * beat)
            for k, note in enumerate(upper, 1):
                _add(out, _pluck(note, soft=0.26), start + (bar * 3 + k) * beat)
        at += beat
    return _room(out, 1.6, 0.35)


def chimes(seconds: float) -> np.ndarray:
    out = np.zeros(int(seconds * RATE))
    for k, note in enumerate([72, 76, 79, 84, 86, 88, 91, 96, 98, 100, 103, 108]):
        _add(out, _pluck(note, 2.2, 0.5), 0.1 + 0.085 * k)
    return _room(out, 1.8, 0.4)


def _thump(low: float, high: float, seconds: float, seed: int) -> np.ndarray:
    t, noise = _time(seconds), np.random.default_rng(seed)
    body = sum(np.sin(2 * np.pi * f * t + p) * np.exp(-t * d) for f, p, d in ((low, 0, 38), (low * 2.3, 1, 55), (low * 3.9, 2, 80)))
    return (body + 0.5 * _band(noise.standard_normal(len(t)), low, high) * np.exp(-t * 160)) * np.minimum(1, t / 0.001)


def knocks(seconds: float) -> np.ndarray:
    out = np.zeros(int(seconds * RATE))
    for k, at in enumerate((0.2, 0.62, 1.04)):
        _add(out, _thump(170 + 6 * k, 2500, 0.35, k), at)
    return _room(out, 0.5, 0.25)


def rolling(seconds: float) -> np.ndarray:
    """A big hollow pumpkin: bumps that come round and round, with a rumble between them."""
    rng, t = np.random.default_rng(5), _time(seconds)
    turn = 3.4 + 0.8 * np.sin(np.pi * t / seconds)
    phase = np.cumsum(turn) / RATE
    out = 0.35 * _band(rng.standard_normal(len(t)), 60, 260) * (1.2 + np.sin(2 * np.pi * phase)) * 3
    for k in range(int(phase[-1] * 2)):
        at = np.searchsorted(phase, k / 2 + 0.05 * rng.random()) / RATE
        _add(out, (0.9 if k % 2 else 0.5) * _thump(95 + 25 * rng.random(), 700, 0.3, k), at)
    return _room(out, 0.5, 0.2)


def scraping(seconds: float) -> np.ndarray:
    rng, out = np.random.default_rng(7), np.zeros(int(seconds * RATE))
    at = 0.15
    while at < seconds - 0.4:
        t = _time(0.26 + 0.12 * rng.random())
        grain = np.repeat(rng.random(len(t) // 180 + 1), 180)[: len(t)] ** 2
        _add(out, _band(rng.standard_normal(len(t)), 500, 2600) * grain * np.abs(np.sin(np.pi * t / t[-1])) ** 0.7, at)
        at += 0.42 + 0.12 * rng.random()
    return _room(out, 0.3, 0.3)


def _bubble(rng, low: float, high: float) -> np.ndarray:
    t, f = _time(0.05 + 0.08 * rng.random()), low + (high - low) * rng.random()
    return np.sin(2 * np.pi * np.cumsum(f * (1 + 6 * t)) / RATE) * np.exp(-t * 32) * np.minimum(1, t / 0.004)


def bubbling(seconds: float) -> np.ndarray:
    rng, out = np.random.default_rng(9), np.zeros(int(seconds * RATE))
    for at in np.sort(rng.random(int(seconds * 13))) * seconds:
        _add(out, (0.3 + 0.7 * rng.random()) * _bubble(rng, 150, 520), at)
    return _room(out + 0.02 * _band(rng.standard_normal(len(out)), 200, 900), 0.4, 0.2)


def splash(seconds: float) -> np.ndarray:
    rng, out = np.random.default_rng(11), np.zeros(int(seconds * RATE))
    t = _time(min(seconds, 1.6))
    _add(out, 1.4 * _band(rng.standard_normal(len(t)), 350, 5200) * np.minimum(1, t / 0.02) * np.exp(-3.4 * t), 0.1)
    _add(out, _thump(80, 500, 0.4, 3), 0.1)
    for at in 0.35 + rng.random(34) ** 1.6 * (seconds - 0.6):
        _add(out, 0.35 * _bubble(rng, 500, 1700), at)
    return _room(out, 0.6, 0.2)


def pop(seconds: float) -> np.ndarray:
    out, t = np.zeros(int(seconds * RATE)), _time(0.16)
    _add(out, np.sin(2 * np.pi * np.cumsum(240 + 700 * np.minimum(1, t / 0.05)) / RATE) * np.exp(-t * 30) * np.minimum(1, t / 0.002), 0.2)
    return _room(out, 0.4, 0.3)


def bumps(seconds: float) -> np.ndarray:
    """Comical bumps: each one is followed by a short falling spring."""
    out = np.zeros(int(seconds * RATE))
    for k, at in enumerate((0.15, 0.95, 1.6, 2.5)):
        _add(out, 1.3 * _thump(110 + 40 * (k % 3), 900, 0.4, k), at)
        t = _time(0.5)
        f = (520 - 60 * k) * np.exp(-1.6 * t) * (1 + 0.12 * np.sin(2 * np.pi * 17 * t))
        _add(out, 0.35 * np.sin(2 * np.pi * np.cumsum(f) / RATE) * np.exp(-6 * t), at + 0.04)
    return _room(out, 0.5, 0.25)


def creak(seconds: float) -> np.ndarray:
    """A wooden door: a creak that speeds up and slows down, then the door shuts."""
    out, t = np.zeros(int(seconds * RATE)), _time(1.3)
    ticks = np.diff(np.floor(np.cumsum(38 + 60 * np.sin(np.pi * t / 1.3) ** 2) / RATE), prepend=0)
    ring = _time(0.02)
    voice = np.convolve(ticks, sum(np.sin(2 * np.pi * f * ring) for f in (640, 1130, 1870)) * np.exp(-ring * 260))[: len(t)]
    _add(out, 0.5 * voice * np.abs(np.sin(np.pi * t / 1.3)) ** 0.5, 0.15)
    _add(out, 1.2 * _thump(105, 1200, 0.4, 2), 1.75)
    return _room(out, 0.5, 0.3)


def crickets(seconds: float) -> np.ndarray:
    """Three crickets, each with its own pitch and its own slow rhythm of trills."""
    t, rng = _time(seconds), np.random.default_rng(5)
    out = np.zeros(len(t))
    for tone, every, loud in ((4350, 0.62, 1.0), (4800, 0.81, 0.5), (4050, 1.07, 0.35)):
        at = rng.uniform(0, every)
        while at < seconds:
            for pulse in range(3):
                u = _time(0.022)
                _add(out, loud * np.sin(2 * np.pi * tone * u) * np.sin(np.pi * u / 0.022) ** 2, at + pulse * 0.036)
            at += every * rng.uniform(0.92, 1.1)
    return _room(out, 1.4, 0.35)


def birds(seconds: float) -> np.ndarray:
    """Morning birds: short whistled phrases that glide up or down, near and far."""
    rng = np.random.default_rng(11)
    out, at = np.zeros(len(_time(seconds))), 0.1
    while at < seconds:
        base, loud, down = rng.uniform(2300, 3900), rng.uniform(0.3, 1), rng.choice((-1, 1))
        for note in range(rng.integers(2, 6)):
            long = rng.uniform(0.06, 0.15)
            u = _time(long)
            tone = base * (1 + 0.05 * note * down) * (1 + down * 0.22 * u / long + 0.02 * np.sin(2 * np.pi * 28 * u))
            _add(out, loud * np.sin(2 * np.pi * np.cumsum(tone) / RATE) * np.sin(np.pi * u / long) ** 1.5, at)
            at += long + rng.uniform(0.03, 0.08)
        at += rng.uniform(0.15, 0.7)
    return _room(out, 1.6, 0.35)


def leopard(seconds: float) -> np.ndarray:
    """A smaller, sharper throat than the lion's: its growl, half again as high."""
    x = recorded("lion")(99)
    return np.interp(np.arange(0, len(x), 1.5), np.arange(len(x)), x)[: int(seconds * RATE)]


def recorded(name: str):
    def play(seconds: float) -> np.ndarray:
        with wave.open(io.BytesIO((FOLDER / f"{name}.wav").read_bytes())) as file:
            return (np.frombuffer(file.readframes(file.getnframes()), "<i2") / 32768.0)[: int(seconds * RATE)]

    return play


SOUNDS = {
    "lullaby": lullaby, "chimes": chimes, "knocks": knocks, "rolling": rolling, "scraping": scraping, "bubbling": bubbling,
    "splash": splash, "pop": pop, "bumps": bumps, "door": creak,
    "crickets": crickets, "birds": birds, "leopard": leopard,
    **{name: recorded(name) for name in ("hen", "wolf", "lion")},
}  # fmt: skip

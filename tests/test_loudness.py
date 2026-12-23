import numpy as np

from hamava import backends, loudness

RATE = 44100


def db(x):
    return 10 * np.log10((x**2).mean())


def test_a_quiet_phrase_is_brought_up_and_stays_softer():
    t = np.arange(4 * RATE) / RATE
    loud, soft = 0.3 * np.sin(2 * np.pi * 220 * t), 0.01 * np.sin(2 * np.pi * 220 * t)
    y = loudness.level(np.concatenate([loud, soft]), RATE)
    first, second = db(y[RATE : 3 * RATE]), db(y[6 * RATE : 7 * RATE])
    assert -25 < second < first < -15
    assert 3 < first - second < 9
    assert np.abs(y).max() <= loudness.CEILING


def test_peaks_silence_and_other_files():
    x = np.random.default_rng(0).normal(0, 0.02, 2 * RATE)
    x[RATE] = 1.0
    assert np.abs(loudness.level(x, RATE)).max() <= loudness.CEILING
    assert not loudness.level(np.zeros(RATE), RATE).any()
    assert loudness.level_wav(b"not a wav") == b"not a wav"
    silent = backends.wav(b"\x00\x00" * RATE)
    assert len(loudness.level_wav(silent)) == len(silent)

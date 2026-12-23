"""Products with 4-bit (NVFP4) matrices, compiled for this CPU by numba."""

from __future__ import annotations

import numba
import numpy as np


_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]  # e2m1
_VALUES = np.array(_MAGNITUDES + [-m for m in _MAGNITUDES], np.float32)
LOW = _VALUES[np.arange(256) & 15]  # the two numbers of every packed byte
HIGH = _VALUES[np.arange(256) >> 4]


@numba.njit(fastmath=True, nogil=True, cache=True, boundscheck=False)
def _rows(packed, scales, x, out, low_of, high_of):
    """out[n, r] = sum over columns c of value(r, c) * x[n, c]. Every 16 columns of a row share a scale.

    Decoding, scaling and the product are loops of their own: each then compiles to vector instructions."""
    rows, half = packed.shape
    low = np.empty(half, np.float32)
    high = np.empty(half, np.float32)
    for r in range(rows):
        row = packed[r]
        for c in range(half):
            low[c] = low_of[row[c]]
            high[c] = high_of[row[c]]
        for b in range(half // 8):
            scale = scales[r, b]
            for c in range(8 * b, 8 * b + 8):
                low[c] *= scale
                high[c] *= scale
        for n in range(x.shape[0]):
            first, second = x[n, :half], x[n, half:]
            total = np.float32(0)
            for c in range(half):
                total += low[c] * first[c] + high[c] * second[c]
            out[n, r] = total


@numba.njit(fastmath=True, nogil=True, cache=True)
def _gate(h, out):
    """SwiGLU over interleaved pairs: out[n, i] = h[n, 2i] * silu(h[n, 2i + 1])."""
    for n in range(out.shape[0]):
        for i in range(out.shape[1]):
            gate = h[n, 2 * i + 1]
            out[n, i] = h[n, 2 * i] * gate / (np.float32(1) + np.exp(-gate))


def _split(x: np.ndarray) -> np.ndarray:
    """The even columns, then the odd ones: the order the nibbles are read in."""
    return np.ascontiguousarray(np.concatenate((x[:, 0::2], x[:, 1::2]), axis=1))


def product(packed: np.ndarray, scales: np.ndarray, x: np.ndarray) -> np.ndarray:
    """fp32 [n, rows] for x fp32 [n, columns]."""
    out = np.empty((x.shape[0], packed.shape[0]), np.float32)
    _rows(packed, scales, _split(x), out, LOW, HIGH)
    return out


def expert(data: list[np.ndarray], table: np.ndarray, scale13: float, scale2: float, x: np.ndarray) -> np.ndarray:
    """One expert on x fp32 [n, latent]. Releases the GIL, so experts run side by side on threads."""
    h = product(data[0], table[data[1]], x) * np.float32(scale13)
    gated = np.empty((x.shape[0], h.shape[1] // 2), np.float32)
    _gate(h, gated)
    return product(data[2], table[data[3]], gated) * np.float32(scale2)

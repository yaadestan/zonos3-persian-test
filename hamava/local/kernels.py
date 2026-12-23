"""Products with 4-bit (NVFP4) matrices, compiled for this CPU by numba."""

from __future__ import annotations

import numba
import numpy as np


@numba.njit(fastmath=True, nogil=True, cache=True)
def _rows(packed, scales, x, out, lo, hi):
    """out[n, r] = sum over columns c of value(r, c) * x[n, c], for the matrix rows lo..hi.

    A byte holds two e2m1 numbers, low nibble first; every 16 columns share a scale. The magnitudes 0, .5, 1, 1.5, 2, 3,
    4, 6 are computed, not looked up, so that the loop over a row compiles to vector instructions."""
    half = packed.shape[1]
    count = x.shape[0]
    low = np.empty(half, np.float32)
    high = np.empty(half, np.float32)
    for r in range(lo, hi):
        for c in range(half):
            byte = np.int32(packed[r, c])
            scale = scales[r, c >> 3]
            m = byte & 7
            e = m >> 1
            value = np.int32(m if e == 0 else (2 + (m & 1)) << (e - 1))
            low[c] = np.float32(-value if byte & 8 else value) * scale
            m = (byte >> 4) & 7
            e = m >> 1
            value = np.int32(m if e == 0 else (2 + (m & 1)) << (e - 1))
            high[c] = np.float32(-value if byte & 128 else value) * scale
        for n in range(count):
            total = np.float32(0)
            for c in range(half):
                total += low[c] * x[n, c] + high[c] * x[n, half + c]
            out[n, r] = np.float32(0.5) * total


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
    _rows(packed, scales, _split(x), out, 0, packed.shape[0])
    return out


def expert(data: list[np.ndarray], table: np.ndarray, scale13: float, scale2: float, x: np.ndarray) -> np.ndarray:
    """One expert on x fp32 [n, latent]. Releases the GIL, so experts run side by side on threads."""
    h = product(data[0], table[data[1]], x) * np.float32(scale13)
    gated = np.empty((x.shape[0], h.shape[1] // 2), np.float32)
    _gate(h, gated)
    return product(data[2], table[data[3]], gated) * np.float32(scale2)

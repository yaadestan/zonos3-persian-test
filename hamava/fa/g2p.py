"""persian-g2p-tiny (T5, 8.3M parameters, MIT) in plain numpy, so that the studio needs no PyTorch.

Input is UTF-8 bytes; output is a romanization with explicit short vowels and ezafe, e.g.
``کتاب من`` -> ``ketAb-e man``. https://huggingface.co/mehdi-hf/persian-g2p-tiny
"""

from __future__ import annotations

import json
import math
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

PAD, EOS, OFFSET = 0, 1, 3
LAYERS, HEADS, HEAD, BUCKETS, MAX_DISTANCE = 2, 6, 64, 32, 128
MAX_INPUT_BYTES = 511


def _read_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + size])
    header.pop("__metadata__", None)
    out = {}
    for name, info in header.items():
        if info["dtype"] != "F32":
            raise ValueError(f"{path.name}: {name} is {info['dtype']}, expected F32")
        start, end = info["data_offsets"]
        out[name] = np.frombuffer(raw, "<f4", (end - start) // 4, 8 + size + start).reshape(info["shape"])
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def _buckets(relative: np.ndarray, bidirectional: bool) -> np.ndarray:
    count, result = BUCKETS, np.zeros_like(relative)
    if bidirectional:
        count //= 2
        result = (relative > 0) * count
        distance = np.abs(relative)
    else:
        distance = np.maximum(-relative, 0)
    exact = count // 2
    far = exact + (np.log(np.maximum(distance, 1) / exact) / math.log(MAX_DISTANCE / exact) * (count - exact)).astype(np.int64)
    return result + np.where(distance < exact, distance, np.minimum(far, count - 1))


class G2P:
    def __init__(self, path: Path):
        self.w = _read_safetensors(path)
        self.embedding = self.w["shared.weight"]
        self.head = self.w.get("lm_head.weight", self.embedding)

    def _norm(self, x, name):
        return x / np.sqrt(np.square(x).mean(-1, keepdims=True) + 1e-6) * self.w[name + ".layer_norm.weight"]

    def _split(self, x):  # [B, T, H * D] -> [B, H, T, D]
        return x.reshape(*x.shape[:2], HEADS, HEAD).transpose(0, 2, 1, 3)

    def _attend(self, q, k, v, bias, name):
        scores = q @ k.transpose(0, 1, 3, 2)  # T5 does not scale by sqrt(HEAD)
        if bias is not None:
            scores = scores + bias
        out = (_softmax(scores) @ v).transpose(0, 2, 1, 3)
        return out.reshape(*out.shape[:2], HEADS * HEAD) @ self.w[name + ".o.weight"].T

    def _feed_forward(self, x, name):
        h, w, p = self._norm(x, name), self.w, name + ".DenseReluDense."
        return x + (_gelu(h @ w[p + "wi_0.weight"].T) * (h @ w[p + "wi_1.weight"].T)) @ w[p + "wo.weight"].T

    def _encode(self, ids):
        x = self.embedding[ids][None]
        at = np.arange(len(ids))
        table = self.w["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"]
        bias = table[_buckets(at[None] - at[:, None], True)].transpose(2, 0, 1)[None]
        for i in range(LAYERS):
            name = f"encoder.block.{i}.layer.0"
            h, p = self._norm(x, name), name + ".SelfAttention"
            q, k, v = (self._split(h @ self.w[f"{p}.{c}.weight"].T) for c in "qkv")
            x = self._feed_forward(x + self._attend(q, k, v, bias, p), f"encoder.block.{i}.layer.1")
        return x / np.sqrt(np.square(x).mean(-1, keepdims=True) + 1e-6) * self.w["encoder.final_layer_norm.weight"]

    def _step(self, tokens, cache, cross):
        """Logits [B, V] after one more token per beam; ``cache`` holds each layer's keys and values."""
        x = self.embedding[tokens][:, None]
        length = cache[0][0].shape[2] + 1
        table = self.w["decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"]
        bias = table[_buckets(np.arange(length) - (length - 1), False)].T[None, :, None]
        for i in range(LAYERS):
            name = f"decoder.block.{i}.layer.0"
            h, p = self._norm(x, name), name + ".SelfAttention"
            q, k, v = (self._split(h @ self.w[f"{p}.{c}.weight"].T) for c in "qkv")
            k, v = np.concatenate((cache[i][0], k), 2), np.concatenate((cache[i][1], v), 2)
            cache[i] = (k, v)
            x = x + self._attend(q, k, v, bias, p)
            name = f"decoder.block.{i}.layer.1"
            p = name + ".EncDecAttention"
            q = self._split(self._norm(x, name) @ self.w[p + ".q.weight"].T)
            x = self._feed_forward(x + self._attend(q, *cross[i], None, p), f"decoder.block.{i}.layer.2")
        x = x / np.sqrt(np.square(x).mean(-1, keepdims=True) + 1e-6) * self.w["decoder.final_layer_norm.weight"]
        return x[:, 0] @ self.head.T

    @lru_cache(maxsize=512)
    def __call__(self, text: str, beams: int = 4) -> str:
        data = text.encode("utf-8")
        if len(data) > MAX_INPUT_BYTES:
            raise ValueError("the phrase is too long")
        encoded = self._encode(np.array([b + OFFSET for b in data] + [EOS]))
        cross = []
        for i in range(LAYERS):
            p = f"decoder.block.{i}.layer.1.EncDecAttention"
            cross.append(tuple(self._split(encoded @ self.w[f"{p}.{c}.weight"].T) for c in "kv"))
        empty = np.zeros((1, HEADS, 0, HEAD), np.float32)
        cache = [(empty, empty) for _ in range(LAYERS)]
        sequences, scores, tokens, done = [[]], np.zeros(1), np.array([PAD]), []
        for length in range(1, 2 * len(data) + 16):
            logp = _log_softmax(self._step(tokens, cache, cross)) + scores[:, None]
            size = logp.shape[1]
            best = np.argsort(-logp, axis=None)[: 2 * beams]
            parents, kept, chosen, values = [], [], [], []
            for rank, flat in enumerate(best):
                parent, token = divmod(int(flat), size)
                if token == EOS:
                    if rank < beams:  # an ending counts only while it is among the best continuations
                        done.append((logp[parent, token] / length, sequences[parent]))
                elif len(kept) < beams:
                    parents.append(parent)
                    kept.append(sequences[parent] + [token])
                    chosen.append(token)
                    values.append(logp[parent, token])
            if len(done) >= beams and max(values) / length <= sorted(d[0] for d in done)[-beams]:
                break
            sequences, scores, tokens = kept, np.array(values), np.array(chosen)
            cache = [(k[parents], v[parents]) for k, v in cache]
        result = max(done, key=lambda d: d[0])[1] if done else sequences[0]
        return bytes(t - OFFSET for t in result if OFFSET <= t < 256 + OFFSET).decode("utf-8", "ignore").strip()

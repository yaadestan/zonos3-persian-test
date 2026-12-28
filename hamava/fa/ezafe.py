"""Which words take an ezafe: the mean of two Persian token classifiers, in plain numpy.

On 20 new sentences a listener preferred the marks of this pair to the unmarked text 13 : 1. Each model alone adds or
misses more: https://huggingface.co/abreza/persian-ezafe-albert, https://huggingface.co/Nimruz/Persian-Ezafe-ParsBERT
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .g2p import _read_safetensors, _softmax
from .normalize import MARKS, ZWNJ

HEADS, THRESHOLD, MAX_TOKENS = 12, 0.5, 200
TOKEN = re.compile(rf"[\w{MARKS}{ZWNJ}]+|[^\w\s]")
# Said with an ezafe by themselves: a written mark would only disturb.
_ALWAYS = {"توی", "روی", "برای"}
# After these «در» is the door, not "in". The classifiers know the door only by its other spelling, «درب».
_BEFORE_DOOR = {"جلوی", "پشت", "دم", "کنار"}
_ALBERT = {
    "self.query": "attention.query", "self.key": "attention.key", "self.value": "attention.value", "mix": "attention.dense",
    "mix_norm": "attention.LayerNorm", "up": "ffn", "down": "ffn_output", "norm": "full_layer_layer_norm",
}  # fmt: skip
_BERT = {
    "self.query": "attention.self.query", "self.key": "attention.self.key", "self.value": "attention.self.value",
    "mix": "attention.output.dense", "mix_norm": "attention.output.LayerNorm", "up": "intermediate.dense",
    "down": "output.dense", "norm": "output.LayerNorm",
}  # fmt: skip


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def _gelu(x: np.ndarray) -> np.ndarray:
    """With the exact error function, by Abramowitz and Stegun 7.1.26 (error below 2e-7)."""
    z = np.abs(x) / math.sqrt(2)
    t = 1 / (1 + 0.3275911 * z)
    series = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return 0.5 * x * (1 + np.sign(x) * (1 - series * np.exp(-z * z)))


class Tagger:
    """A BERT or ALBERT token classifier with two classes; the second one is the ezafe."""

    def __init__(self, folder: Path):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.w = _read_safetensors(folder / "model.safetensors")
        self.albert = any(name.startswith("albert.") for name in self.w)
        self.kind = "albert" if self.albert else "bert"

    def _linear(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def _norm(self, x, name):
        x = x - x.mean(-1, keepdims=True)
        return x / np.sqrt(np.square(x).mean(-1, keepdims=True) + 1e-12) * self.w[name + ".weight"] + self.w[name + ".bias"]

    def _layer(self, x, i):
        shared = "albert.encoder.albert_layer_groups.0.albert_layers.0."
        prefix, names = (shared, _ALBERT) if self.albert else (f"bert.encoder.layer.{i}.", _BERT)
        length, width = x.shape
        q, k, v = (
            self._linear(x, prefix + names[f"self.{part}"]).reshape(length, HEADS, -1).transpose(1, 0, 2)
            for part in ("query", "key", "value")
        )
        seen = _softmax(q @ k.transpose(0, 2, 1) / math.sqrt(width // HEADS)) @ v
        x = self._norm(
            x + self._linear(seen.transpose(1, 0, 2).reshape(length, width), prefix + names["mix"]), prefix + names["mix_norm"]
        )
        up = (_gelu_tanh if self.albert else _gelu)(self._linear(x, prefix + names["up"]))
        return self._norm(x + self._linear(up, prefix + names["down"]), prefix + names["norm"])

    def __call__(self, words: list[str]) -> list[float]:
        """The probability of an ezafe after each word."""
        encoded = self.tokenizer.encode(words, is_pretokenized=True)
        at = f"{self.kind}.embeddings."
        x = self.w[at + "word_embeddings.weight"][encoded.ids] + self.w[at + "position_embeddings.weight"][: len(encoded.ids)]
        x = self._norm(x + self.w[at + "token_type_embeddings.weight"][0], at + "LayerNorm")
        if self.albert:
            x = self._linear(x, "albert.encoder.embedding_hidden_mapping_in")
        for i in range(12):
            x = self._layer(x, i)
        chance = _softmax(self._linear(x, "classifier"))[:, 1]
        out: dict[int, float] = {}
        for word, value in zip(encoded.word_ids, chance, strict=True):
            if word is not None:
                out.setdefault(word, float(value))
        return [out.get(i, 0.0) for i in range(len(words))]


class Ezafe:
    def __init__(self, folders: list[Path]):
        self.taggers = [Tagger(folder) for folder in folders]

    @lru_cache(maxsize=512)
    def __call__(self, text: str) -> dict[int, bool]:
        """For every word of ``text``, by the place where it starts, whether an ezafe follows it."""
        found = list(TOKEN.finditer(text))
        out = {}
        for start in range(0, len(found), MAX_TOKENS):
            group = found[start : start + MAX_TOKENS]
            words = [re.sub(f"[{MARKS}]", "", m[0]) or m[0] for m in group]
            words = ["درب" if w == "در" and before in _BEFORE_DOOR else w for before, w in zip(["", *words], words, strict=False)]
            chances = np.mean([tagger(words) for tagger in self.taggers], axis=0)
            out |= {m.start(): bool(c >= THRESHOLD) and w not in _ALWAYS for m, w, c in zip(group, words, chances, strict=True)}
        return out

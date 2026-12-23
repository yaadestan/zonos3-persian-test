"""Build hamava/fa/words.txt from HomoRich (CC0), 529,000 Persian sentences with their pronunciation:

python tools/make_words.py train-01.parquet   (needs pyarrow; the file is in the data folder of
https://huggingface.co/datasets/MahtaFetrat/HomoRich-G2P-Persian)

A word with one reading nearly everywhere gets that one. A homograph gets all of its readings: the G2P model picks one
from the context, and the studio offers the others.
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hamava.fa.diacritics import MARKS, align, split_ezafe  # noqa: E402
from hamava.fa.normalize import normalize  # noqa: E402

LEAST, SHARE = 4, 0.9


@lru_cache(None)
def reading(word: str, phonemes: str) -> str | None:
    """The word's phonemes without an ezafe, or ``None`` if they are not of this word."""
    if word[-1] == "ه" and phonemes.endswith("eye"):
        phonemes = phonemes[:-2]
    stem, ezafe = split_ezafe(phonemes, word)
    glide = "y" if ezafe == "ye" and word[-1] == "ی" and not stem.endswith("i") else ""
    return stem if align(word, stem + glide) is not None else None


def main(path: str) -> None:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["Grapheme", "Phoneme"])
    seen: dict[str, Counter] = defaultdict(Counter)
    for text, phonemes in zip(table["Grapheme"].to_pylist(), table["Phoneme"].to_pylist()):
        if not text or not phonemes:
            continue
        text = "".join(c for c in normalize(text) if c not in MARKS)
        words, spoken = re.sub(r"[^\w\u200c]+", " ", text).split(), phonemes.split()
        if len(words) == len(spoken):
            for word, sound in zip(words, spoken):
                seen[word][sound] += 1
    lines = []
    for word, sounds in seen.items():
        if len(word) < 2 or not re.fullmatch(r"[\u0621-\u06cc\u200c]+", word):
            continue
        readings: Counter = Counter()
        for sound, count in sounds.items():
            if stem := reading(word, sound):
                readings[stem] += count
        if readings:
            stem, count = readings.most_common(1)[0]
            if count >= LEAST and count >= SHARE * readings.total():
                lines.append(f"{word} {stem}")
            elif count >= LEAST:  # a homograph: its readings, for the user to choose from
                several = [r for r, n in readings.most_common(5) if n >= LEAST and n >= 0.05 * readings.total()]
                if len(several) > 1:
                    lines.append(" ".join([word, *several]))
    (ROOT / "hamava/fa/words.txt").write_text("\n".join(sorted(lines)) + "\n", "utf-8", newline="\n")
    print(len(lines), "words")


if __name__ == "__main__":
    main(sys.argv[1])

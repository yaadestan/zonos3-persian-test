"""Put the short vowels of a romanization back on the Persian letters.

Each word is aligned with its phonemes by dynamic programming. A word that does not align well stays as written: a
missing vowel is what the TTS model is used to, a wrong one is an audible mistake.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from .words import WORDS

ZWNJ = "\u200c"
FATHA, KASRA, DAMMA, SHADDA, HAMZA = "\u064e", "\u0650", "\u064f", "\u0651", "\u0654"
TANVIN = "\u064b"
MARKS = set("\u064b\u064c\u064d\u0652\u0670") | {FATHA, KASRA, DAMMA, SHADDA, HAMZA}
NO_EZAFE_BEFORE = set(
    "را رو یه که و است بود نبود شد نشد هست نیست گفت رفت نرفت داشت نداشت زد نزد داد نداد آمد اومد نیومد گرفت نگرفت"
    " گذاشت افتاد شکفت خواند خوند خوابید بودند بودن شدند کردند کردن".split()
)
NO_EZAFE_AFTER = {"بود", "نبود", "است", "هست", "نیست", "شد", "نشد", "گفت", "رفت", "داشت"}
VOWEL = {"a": FATHA, "e": KASRA, "o": DAMMA}
CARRIED = "<"
KNOWN = {"".join(c for c in w if c not in MARKS): w for w in WORDS}
MAX_COST = 1.5  # a word whose alignment costs more is left alone

_SAME = {
    "b": "ب", "p": "پ", "t": "تط", "s": "ثسص", "j": "ج", "C": "چ", "h": "حه", "x": "خ", "d": "د", "z": "ذزضظ",
    "r": "ر", "Z": "ژ", "S": "ش", "?": "عءئأؤاإ", "q": "غق", "f": "ف", "k": "ک", "g": "گ", "l": "ل", "m": "م", "n": "ن",
    "v": "و", "u": "و", "i": "یئ", "y": "یئ", "A": "اآ",
}  # fmt: skip


def _options(word: str, i: int) -> list[tuple[str, float]]:
    """The phonemes letter ``i`` may stand for, each with a cost."""
    c = word[i]
    last = i + 1 == len(word) or word[i + 1] == ZWNJ
    options = [(p, 0.0) for p, letters in _SAME.items() if c in letters]
    if c in (ZWNJ, TANVIN):
        return [("", 0.0)]
    if c == "ا" and word[i + 1 : i + 2] == TANVIN:
        return [("an", 0.0)]
    if c == "آ":
        options.append(("?A", 0.0))
    elif c == "ا":
        options.append(("", 0.4 if i == 0 or word[i - 1] in ZWNJ + "و" else 1.0))
    elif c == "و":
        options += [("o", 0.1), ("ow", 0.1), ("", 0.2 if i and word[i - 1] == "خ" else 2.0)]
    elif c == "ی":
        options += [("iy", 0.1), ("A", 0.5 if last else 3.0)]
    elif c == "ه" and last:
        options += [("e", 0.0), ("", 0.3)]
    elif c in "عءئأؤ":
        options.append(("", 0.3))
    elif c == "ن":
        options.append(("m", 0.2))
    if c not in "اآوی" and len(options):
        options += [(p + p, 0.1) for p, _ in options if len(p) == 1 and p not in "e?"]
    return options


def align(word: str, phonemes: str) -> list[str] | None:
    """The mark of every letter ("" for none), or ``None`` if the word and its phonemes do not match."""

    @cache
    def best(i: int, j: int) -> tuple[float, tuple]:
        if i == len(word):
            return (0.0, ()) if j == len(phonemes) else (99.0, ())
        result = (99.0, ())
        for sound, cost in _options(word, i):
            if not phonemes.startswith(sound, j):
                continue
            end = j + len(sound)
            shadda = SHADDA if len(sound) == 2 and sound[0] == sound[1] else ""
            rest, marks = best(i + 1, end)
            # A final ه or a و that is itself the vowel: the mark goes on the letter before it (خانِه، خُوش).
            carried = CARRIED + VOWEL[sound] if sound in VOWEL and i else ""
            result = min(result, (cost + rest, (carried or shadda, *marks)), key=lambda r: r[0])
            if end < len(phonemes) and phonemes[end] in VOWEL and word[i] not in (ZWNJ, TANVIN) and sound not in VOWEL:
                rest, marks = best(i + 1, end + 1)
                total = 0.05 + cost + rest
                result = min(result, (total, (shadda + VOWEL[phonemes[end]], *marks)), key=lambda r: r[0])
        return result

    cost, marks = best(0, 0)
    if cost > MAX_COST:
        return None
    marks = list(marks)
    for i, mark in enumerate(marks):
        if mark.startswith(CARRIED):
            marks[i] = ""
            marks[i - 1] += mark[1:]
    return marks


def split_ezafe(phonemes: str, word: str = "") -> tuple[str, str]:
    if word.endswith("ی") and phonemes.endswith(("Aye", "uye")):  # کتاب‌های, sometimes given without its hyphen
        return phonemes[:-2].replace("-", ""), "ye"
    for suffix in ("-ye", "-e"):
        if phonemes.endswith(suffix):
            return phonemes[: -len(suffix)].replace("-", ""), suffix[1:]
    if len(word) > 1 and phonemes.endswith("e") and word[-1] not in "هاآوی" and word[-1] not in MARKS:
        return phonemes[:-1].replace("-", ""), "e"  # شعر as Se?re: an ezafe without its hyphen
    return phonemes.replace("-", ""), ""


def add_ezafe(word: str, stem: str, ezafe: str) -> str:
    """``word`` (with or without vowels) followed by the ezafe the phonemes ask for."""
    if not ezafe or word[-1] in MARKS or word.endswith(ZWNJ + "ی"):
        return word
    if word[-1] == "ه" and ezafe == "ye":
        return word + ZWNJ + "ی"
    if word[-1] in "اآو" and ezafe == "ye":
        return word  # its ezafe is a written ی: without one the prediction is wrong
    return word + KASRA


@cache
def readings() -> dict[str, list[str]]:
    """The phonemes each common word may have, the most usual first (tools/make_words.py)."""
    path = Path(__file__).with_name("words.txt")
    lines = path.read_text("utf-8").splitlines() if path.exists() else []
    return {word: sounds for word, *sounds in map(str.split, lines)}


def choices(word: str) -> list[str]:
    """The ways to read ``word`` (no marks, no ezafe), written with vowels."""
    found = [KNOWN[word]] if word in KNOWN else []
    for sound in readings().get(word, []):
        marks = align(word, sound)
        if marks is not None:
            found.append("".join(c + m for c, m in zip(word, marks)))
    return list(dict.fromkeys(found))


def ezafe_fits(word: str, following: str) -> bool:
    """False where Persian grammar rules an ezafe out, whatever the G2P model says."""
    return not (word in NO_EZAFE_AFTER or following in NO_EZAFE_BEFORE or following.startswith(("می" + ZWNJ, "نمی" + ZWNJ)))


def vocalize(
    word: str, phonemes: str | None, vowels: bool, following: str = "", chosen: str = "", linked: bool | None = None
) -> str:
    """``chosen`` is the user's own way to write the word: it is used as it is, with an ezafe where one belongs.
    ``linked`` says whether it takes an ezafe; without it the phonemes decide."""
    if word in ("و", "تو") or any(c in MARKS and c != TANVIN for c in word):
        return word  # «و» is o or va, «تو» is to or tu; and the writer's own marks win
    stem, ezafe = split_ezafe(phonemes or "", word)
    if len(sure := readings().get(word, [])) == 1:  # one usual reading: surer than the G2P model's
        stem = sure[0]
    if not stem:
        out = chosen or (KNOWN.get(word, word) if vowels else word)
        return add_ezafe(out, "", "ye" if word[-1] in "هاآو" else "e") if linked and ezafe_fits(word, following) else out
    # کتاب‌های: the final ی is the ezafe's own glide.
    glide = "y" if ezafe == "ye" and word[-1] == "ی" and not stem.endswith("i") else ""
    marks = align(word, stem + glide)
    if linked is not None:
        ezafe = ("ye" if stem[-1] in "aeoAiu" else "e") if linked else ""
    if marks is None and word not in KNOWN and not chosen:
        return add_ezafe(word, stem, ezafe) if linked and ezafe_fits(word, following) else word
    out = chosen or (KNOWN.get(word) or "".join(c + m for c, m in zip(word, marks)) if vowels else word)
    return add_ezafe(out, stem, ezafe) if ezafe_fits(word, following) else out


def match_words(words: list[str], spoken: list[str]) -> list[str | None]:
    """The phonemes of each word. The model may split a word in two; a word it lost gets ``None``."""

    @cache
    def best(i: int, j: int) -> tuple[int, tuple]:
        if i == len(words):
            return 0, ()
        score, rest = best(i + 1, j)
        result = (score, (None, *rest))
        for size in (1, 2, 3):
            if j + size > len(spoken):
                break
            joined = "".join(p.replace("-", "") for p in spoken[j : j + size - 1]) + spoken[j + size - 1]
            stem, ezafe = split_ezafe(joined, words[i])
            glide = "y" if ezafe == "ye" and words[i][-1] == "ی" and not stem.endswith("i") else ""
            bare = "".join(c for c in words[i] if c not in MARKS or c == TANVIN)
            if align(bare, stem + glide) is not None:
                score, rest = best(i + 1, j + size)
                result = max(result, (score + 10 - size, (joined, *rest)), key=lambda r: r[0])
        if j < len(spoken):
            score, rest = best(i, j + 1)
            result = max(result, (score, rest), key=lambda r: r[0])
        return result

    return list(best(0, 0)[1])

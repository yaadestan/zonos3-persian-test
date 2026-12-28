"""The whole Persian front end: normalize, apply the user's pronunciations, add ezafe and vowels."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from functools import partial

from .diacritics import MARKS as MARK_SET
from .diacritics import choices, match_words, vocalize
from .normalize import LETTER, MARKS, TAG, ZWNJ, has_persian, normalize

LEVELS = ("off", "normalize", "ezafe", "smart", "full")

# Common words with more than one reading; "smart" writes the vowels of these only.
HOMOGRAPHS = set(
    [
        "کرم",
        "گل",
        "مرد",
        "سر",
        "شکر",
        "ملک",
        "مهر",
        "پر",
        "سم",
        "قدر",
        "عمر",
        "کشت",
        "برد",
        "خرد",
        "گرد",
        "کره",
        "شش",
        "بعد",
        "دم",
        "جو",
        "سحر",
        "علم",
        "حکم",
        "خلق",
        "نشست",
        "شست",
        "گرم",
        "ترک",
        "درک",
        "کند",
        "برنده",
        "کشنده",
        "کشته",
        "درد",
        "دو",
        "تن",
        "خم",
        "رب",
        "کرد",
        "جرم",
        "حسن",
        "محرم",
        "مسلم",
        "معین",
        "مقدم",
        "منکر",
        "مشک",
        "نقل",
        "ولی",
        "سیر",
        "اعمال",
        "اشکال",
        "اعلام",
        "صرف",
        "مثل",
        "ملکه",
        "ده",
        "نقلی",
        "برم",
        "بریم",
        "بشم",
        "الهی",
    ]
)
_WORD = re.compile(rf"[{LETTER}{MARKS}]+(?:{ZWNJ}[{LETTER}{MARKS}]+)*")
_PHRASE = re.compile(rf"(?:[{LETTER}{MARKS}{ZWNJ}]+ ?)+")
MAX_WORDS = 24  # words given to the model at a time


# So common that the model reads them right: a tag would only disturb the sentence.
_SAFE = set("سر بعد ولی دو کرد نشست مثل ده این بود".split())


def _bare(text: str) -> str:
    return "".join(c for c in text if c not in MARK_SET)


def _apply_lexicon(text: str, lexicon: Mapping[str, str]) -> str:
    if not lexicon:
        return text
    keys = "|".join(re.escape(k) for k in sorted(lexicon, key=len, reverse=True))
    edge = rf"\w{MARKS}{ZWNJ}"
    return re.sub(rf"(?<![{edge}])(?:{keys})(?![{edge}])", lambda m: lexicon[m[0]], text)


def _vocalize_phrase(
    phrase: str, level: str, g2p: Callable[[str], str], chosen: Mapping[str, str], linked: Mapping[int, bool], at: int
) -> str:
    """``linked`` tells which words of the text take an ezafe; the phrase starts at ``at``."""
    matches = list(_WORD.finditer(phrase))
    out, end = [], 0
    for start in range(0, len(matches), MAX_WORDS):
        group = matches[start : start + MAX_WORDS]
        words = [m[0] for m in group]
        try:
            spoken = match_words(words, g2p(" ".join(words)).split())
        except ValueError:
            spoken = [None] * len(words)
        for match, phonemes, following in zip(group, spoken, [*words[1:], ""]):
            out.append(phrase[end : match.start()])
            vowels = level == "full" or (level == "smart" and _bare(match[0]) in HOMOGRAPHS)
            out.append(vocalize(match[0], phonemes, vowels, following, chosen.get(match[0], ""), linked.get(at + match.start())))
            end = match.end()
    return "".join(out) + phrase[end:]


def _marked(match: re.Match, *, level, g2p, chosen, linked) -> str:
    return _vocalize_phrase(match[0], level, g2p, chosen, linked, match.start())


def prepare(
    text: str,
    level: str = "smart",
    lexicon: Mapping[str, str] | None = None,
    g2p: Callable[[str], str] | None = None,
    ezafe: Callable[[str], Mapping[int, bool]] | None = None,
) -> str:
    """Persian ``text`` as it should be sent to the TTS model. English text and [tags] pass through.
    ``ezafe`` finds the words with an ezafe better than ``g2p``, which decides without it."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {', '.join(LEVELS)}")
    if level == "off" or not has_persian(text):
        return text
    lexicon = lexicon or {}
    # Entries that only add vowels wait for the ezafe step, so that the word can still get an ezafe.
    chosen = {k: v for k, v in lexicon.items() if _bare(v) == k} if level != "normalize" else {}
    replaced = {k: v for k, v in lexicon.items() if k not in chosen}
    pieces = []
    for piece in TAG.split(normalize(text)):
        if not TAG.fullmatch(piece):
            piece = _apply_lexicon(piece, replaced)
            if level != "normalize":
                if g2p is None:
                    raise ValueError(f"level {level!r} needs the G2P model")
                linked = ezafe(piece) if ezafe and has_persian(piece) else {}
                piece = _PHRASE.sub(partial(_marked, level=level, g2p=g2p, chosen=chosen, linked=linked), piece)
        pieces.append(piece)
    return "".join(pieces)


_LETTERS = dict(zip("بپتطثسصجچحهخدذزضظرژشغقفکگلمنوی", "b p t t s s s j ch h h kh d z z z z r zh sh gh gh f k g l m n v y".split(), strict=True))
_SHORT = {"\u064e": "a", "\u0650": "e", "\u064f": "o"}


def latin(word: str) -> str:
    """A word written with its vowels in Latin letters: مُرده is morde."""
    out = ""
    for i, c in enumerate(word):
        before, after = word[i - 1 : i], word[i + 1 : i + 2]
        if c in _SHORT:
            out += _SHORT[c]
        elif c == "\u0651":
            out += out[-1:]
        elif c in "اآ":
            out += "" if after in _SHORT and after else "a"
        elif c in "وی" and before and before not in _SHORT and after not in _SHORT:
            out += "u" if c == "و" else "i"
        elif c == "ه" and not after and before:
            out += "" if before == "\u0650" else "e"
        else:
            out += _LETTERS.get(c, "")
    return out


def pronounce(text: str) -> str:
    """Add ZONOS3's own pronunciation tag, [گُل pronounced gol], after the words whose letters have several readings and
    whose vowels are written. In tools/test_marks.py it raised the right vowels from 60% (marks alone) to 80%."""
    parts = TAG.split(text)

    def tagged(match: re.Match) -> str:
        word = match[0]
        base = word[:-2] if word.endswith("ه" + ZWNJ + "ی") else word.removesuffix("\u0650")
        bare = _bare(base)
        many = bare in HOMOGRAPHS or (len(bare) > 2 and bare[-1] in "هشم" and bare[:-1] in HOMOGRAPHS)
        if not many or bare in _SAFE or not any(v in base for v in _SHORT):
            return word
        return f"{word} [{base} pronounced {latin(base)}]"

    for i in range(0, len(parts), 2):
        following = parts[i + 1] if i + 1 < len(parts) else ""
        done = _WORD.sub(tagged, parts[i])
        if " pronounced " in following and done.rstrip().endswith("]"):  # the last word already has the writer's own tag
            done = done.rstrip()[: done.rstrip().rindex(" [")] + parts[i][len(parts[i].rstrip()) :]
        parts[i] = done
    return "".join(parts)


def split_words(text: str) -> list[dict]:
    """Prepared text in pieces for the pronunciation editor. A Persian word also has its form without marks and ezafe,
    whether it has an ezafe, and the readings to choose from."""
    pieces = []
    for part in TAG.split(text):
        end = 0
        for match in [] if TAG.fullmatch(part) else _WORD.finditer(part):
            if match.start() > end:
                pieces.append({"text": part[end : match.start()]})
            word, end = match[0], match.end()
            base, ezafe = word, False
            if word.endswith("ه" + ZWNJ + "ی"):
                base, ezafe = word[:-2], True
            elif word.endswith("\u0650"):
                base, ezafe = word[:-1], True
            bare = _bare(base)
            pieces.append({"text": word, "base": base, "bare": bare, "ezafe": ezafe, "choices": choices(bare)})
        if part[end:]:
            pieces.append({"text": part[end:]})
    return pieces


def _comparable(text: str) -> str:
    text = _bare(TAG.sub(" ", normalize(text))).lower().replace(ZWNJ, "")
    return re.sub(r"[\W_]+", "", text)


def similarity(expected: str, heard: str) -> float:
    """0..1: how much of ``expected`` a transcript kept, ignoring vowels, spaces and punctuation (1 - CER)."""
    a, b = _comparable(expected), _comparable(heard)
    if not a:
        return 1.0 if not b else 0.0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return max(0.0, 1 - row[-1] / len(a))

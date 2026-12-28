"""English inside a Persian text: known words in Persian letters, abbreviations letter by letter.

Whole English phrases stay as they are, for the model speaks English itself."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from .formula import LETTERS
from .numbers import cardinal

ZWNJ = "\u200c"
_WORD = r"[A-Za-z]+(?:[-'’][A-Za-z]+)*"
_RUN = re.compile(rf"(?<![A-Za-z\d@./_-]){_WORD}(?:[ ,]+{_WORD})*(?![A-Za-z\d@/_]|\.[A-Za-z])")
_CODE = re.compile(r"(?<![A-Za-z\d@./_-])([A-Z]{1,5})-?(\d{1,4})([A-Z]?)(?![A-Za-z\d@/_-]|\.[A-Za-z])")
# Words that only stand in an English phrase, never as a loan in a Persian sentence.
_GRAMMAR = set(
    "a an the i you he she it we they is are am was were will would can could do does did have has had not to of in at "
    "and or but for with my your this that".split()
)

_SENTENCE_START, _SENTENCE_END = re.compile(r"(?:^|[.!?؟…\n\]])\s*$"), re.compile(r"\s*(?:$|[.!?؟…\n\[])")


@lru_cache(maxsize=1)
def words() -> dict[str, str]:
    lines = Path(__file__).with_suffix(".txt").read_text("utf-8").splitlines()
    return dict(line.split("\t") for line in lines if line and not line.startswith("#"))


def spell(letters: str) -> str:
    return ZWNJ.join(LETTERS[c] for c in letters.lower())


def _word(word: str) -> str:
    known, lower = words(), word.lower()
    if lower in known:
        return known[lower]
    if lower.endswith("s") and lower[:-1] in known:
        return known[lower[:-1]] + ZWNJ + "ها"
    if len(word) == 1 or (word.isupper() and len(word) <= 5):
        return spell(word)
    return word


def _is_phrase(run: list[str]) -> bool:
    return len(run) > 2 and any(w.lower() in _GRAMMAR or "'" in w or "’" in w for w in run)


def _is_sentence(match: re.Match) -> bool:
    """English that is a whole sentence, such as "Hello!", and not a loan inside a Persian one."""
    return bool(_SENTENCE_START.search(match.string[: match.start()]) and _SENTENCE_END.match(match.string, match.end()))


def speak_english(text: str) -> str:
    """``text`` with its English words as Iranians say them; unknown words and whole phrases are left to the model."""

    def run(match: re.Match) -> str:
        if _is_sentence(match) or _is_phrase(re.findall(_WORD, match[0])):
            return match[0]
        spoken = re.sub(_WORD, lambda m: _word(m[0]), match[0])
        return spoken + ZWNJ if spoken != match[0] and text.startswith("ها", match.end()) else spoken

    def code(match: re.Match) -> str:
        number = cardinal(int(match[2])) if match[2][0] != "0" else " ".join(cardinal(int(d)) for d in match[2])
        return " ".join(filter(None, (spell(match[1]), number, spell(match[3]))))

    return _RUN.sub(run, _CODE.sub(code, text))

"""Written Persian to spoken Persian: characters, half-spaces, numbers, dates, units.

Text inside [square brackets] is a ZONOS3 tag and is never changed.
"""

from __future__ import annotations

import re

from .english import speak_english
from .formula import speak_formulas
from .numbers import cardinal, decimal, digits, ordinal

ZWNJ = "\u200c"
MARKS = "\u064b-\u0652\u0654\u0670"
LETTER = "\u0621-\u063a\u0641-\u064a\u066e-\u06d3"
TAG = re.compile(r"(\[[^\[\]\n]*\])")

_CHARS = str.maketrans(
    {
        "ي": "ی", "ى": "ی", "ك": "ک", "ە": "ه", "ہ": "ه", "ھ": "ه", "ۀ": "ه\u0654", "ة": "ه",
        "ـ": "", "\u200d": "", "\u200e": "", "\u200f": "", "\ufeff": "", "\u00a0": " ", "\u00ad": "",
        "٪": "%", "٫": ".", "٬": ",",
        **{chr(0x06F0 + i): str(i) for i in range(10)},
        **{chr(0x0660 + i): str(i) for i in range(10)},
    }
)  # fmt: skip

_JALALI = ["فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور", "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند"]
_GREGORIAN = ["ژانویه", "فوریه", "مارس", "آوریل", "مه", "ژوئن", "ژوئیه", "اوت", "سپتامبر", "اکتبر", "نوامبر", "دسامبر"]
_UNITS = {
    "km/h": "کیلومتر بر ساعت", "km": "کیلومتر", "cm": "سانتی‌متر", "mm": "میلی‌متر", "m": "متر",
    "kg": "کیلوگرم", "mg": "میلی‌گرم", "g": "گرم", "ml": "میلی‌لیتر", "l": "لیتر",
    "°C": "درجهٔ سانتی‌گراد", "GB": "گیگابایت", "MB": "مگابایت", "TB": "ترابایت", "KB": "کیلوبایت",
    "%": "درصد",
}  # fmt: skip
_MONEY = {"$": "دلار", "€": "یورو", "£": "پوند"}
_ABBREVIATIONS = {
    "ه.ش": "هجری شمسی", "ه.ق": "هجری قمری", "ق.م": "قبل از میلاد", "ب.ظ": "بعد از ظهر", "ق.ظ": "قبل از ظهر",
}  # fmt: skip

_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_SUFFIXES = "ها|های|هایی|هایم|هایت|هایش|هایمان|هایتان|هایشان"
# Words that end a sentence's phrase before "می": there "می" is still the verb prefix, so the rule is unconditional.
_PREFIX = re.compile(rf"(?<![{LETTER}{MARKS}{ZWNJ}])(ن?می) (?=[{LETTER}]{{2}})")
_PLURAL = re.compile(rf"(?<=[{LETTER}]) ({_SUFFIXES})(?![{LETTER}{MARKS}{ZWNJ}])")


def _spoken(number: str) -> str:
    number = number.replace(",", "")
    whole, _, fraction = number.partition(".")
    if fraction:
        return decimal(whole, fraction)
    if len(whole) > 1 and whole[0] == "0":
        return digits(whole)
    return cardinal(int(whole))


def _date(match: re.Match) -> str:
    year, month, day = (int(g) for g in match.groups())
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return match[0]
    names = _JALALI if year < 1700 else _GREGORIAN
    spoken_day = "یکم" if day == 1 else ordinal(day)
    return f"{spoken_day}ِ {names[month - 1]}ِ {cardinal(year)}"


def _time(match: re.Match) -> str:
    hour, minute = int(match[1]), int(match[2])
    if hour > 24 or minute > 59:
        return match[0]
    spoken = {0: "", 15: " و ربع", 30: " و نیم"}  # as people say it
    return cardinal(hour) + spoken.get(minute, f" و {cardinal(minute)} دقیقه")


def _phone(match: re.Match) -> str:
    number = match[0]
    groups = (
        [number[:4], number[4:7], number[7:9], number[9:]] if number.startswith("09") else [number[:3], number[3:7], number[7:]]
    )
    spoken = []
    for group in groups:
        zeros = len(group) - len(group.lstrip("0"))
        rest = group[zeros:]
        spoken.append(" ".join(["صفر"] * zeros + ([cardinal(int(rest))] if rest else [])))
    return "، ".join(spoken)


def _numbers(text: str) -> str:
    text = re.sub(r"(?<![\d/])(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?![\d/])", _date, text)
    text = re.sub(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])", _time, text)
    text = re.sub(r"(?<!\d)0\d{10}(?!\d)", _phone, text)
    text = re.sub(rf"([$€£]) ?({_NUMBER})", lambda m: f"{_spoken(m[2])} {_MONEY[m[1]]}", text)
    text = re.sub(rf"({_NUMBER}) ?([$€£])", lambda m: f"{_spoken(m[1])} {_MONEY[m[2]]}", text)
    units = "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
    text = re.sub(rf"({_NUMBER}) ?({units})(?![A-Za-z])", lambda m: f"{_spoken(m[1])} {_UNITS[m[2]]}", text)
    text = re.sub(rf"(?<![\w.])(\d{{1,9}}){ZWNJ}?(?:ام|اُم|م)(?![{LETTER}{MARKS}])", lambda m: ordinal(int(m[1])), text)
    text = re.sub(rf"(?<![\w.])[-−]({_NUMBER})", lambda m: "منفی " + _spoken(m[1]), text)
    text = re.sub(r"(?<=\d) ?[-–] ?(?=\d)", " تا ", text)
    # Digits attached to Latin letters (MP3, H100) belong to an English word.
    return re.sub(rf"(?<![A-Za-z\d.])({_NUMBER})(?![A-Za-z\d])", lambda m: _spoken(m[1]), text)


def characters(text: str) -> str:
    """Unify code points only; digits become ASCII."""
    text = text.translate(_CHARS)
    text = re.sub(rf"{ZWNJ}{{2,}}", ZWNJ, text)
    return re.sub(rf"{ZWNJ}(?![{LETTER}])|(?<![{LETTER}{MARKS}\d]){ZWNJ}", "", text)


def _plain(text: str) -> str:
    text = characters(text)
    for short, long in _ABBREVIATIONS.items():
        text = re.sub(rf"(?<![{LETTER}]){re.escape(short)}\.?(?![{LETTER}])", long, text)
    text = speak_english(_numbers(speak_formulas(text)))
    text = _PREFIX.sub(rf"\1{ZWNJ}", text)
    text = _PLURAL.sub(rf"{ZWNJ}\1", text)
    text = re.sub(r"(?<=[\u0600-\u06ff]) ?\?", "؟", text)
    text = re.sub(r"(?<=[\u0600-\u06ff]) ?,", "،", text)
    text = re.sub(r"(?<=[\u0600-\u06ff]) ?;", "؛", text)
    text = re.sub(r" +([،؛؟!.:])", r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text)


def has_persian(text: str) -> bool:
    return re.search(rf"[{LETTER}]", text) is not None


def normalize(text: str) -> str:
    return "".join(p if TAG.fullmatch(p) else _plain(p) for p in TAG.split(text)).strip()

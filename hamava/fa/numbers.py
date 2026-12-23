"""Integers, decimals and ordinals as Persian words."""

from __future__ import annotations

_ONES = [
    "صفر",
    "یک",
    "دو",
    "سه",
    "چهار",
    "پنج",
    "شش",
    "هفت",
    "هشت",
    "نه",
    "ده",
    "یازده",
    "دوازده",
    "سیزده",
    "چهارده",
    "پانزده",
    "شانزده",
    "هفده",
    "هجده",
    "نوزده",
]
_TENS = ["-", "-", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود"]
_HUNDREDS = ["-", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد", "نهصد"]
_SCALES = ["", "هزار", "میلیون", "میلیارد", "تریلیون"]
_FRACTIONS = {1: "دهم", 2: "صدم", 3: "هزارم"}


def _below_thousand(n: int) -> str:
    parts = []
    if n >= 100:
        parts.append(_HUNDREDS[n // 100])
        n %= 100
    if n >= 20:
        parts.append(_TENS[n // 10])
        n %= 10
        if n:
            parts.append(_ONES[n])
    elif n:
        parts.append(_ONES[n])
    return " و ".join(parts)


def digits(text: str) -> str:
    """Digit by digit, for codes and phone numbers."""
    return " ".join(_ONES[int(c)] for c in text)


def cardinal(n: int) -> str:
    if n < 0:
        return "منفی " + cardinal(-n)
    if n == 0:
        return _ONES[0]
    if n >= 1000 ** len(_SCALES):
        return digits(str(n))
    groups = []
    scale = 0
    while n:
        n, group = divmod(n, 1000)
        if group:
            word = _below_thousand(group)
            if scale == 1 and group == 1:
                word = _SCALES[1]  # هزار, not یک هزار
            elif scale:
                word += " " + _SCALES[scale]
            groups.append(word)
        scale += 1
    return " و ".join(reversed(groups))


def ordinal(n: int) -> str:
    word = cardinal(n)
    if word.endswith("سه"):
        return word[:-2] + "سوم"
    if word.endswith("سی"):
        return word + "‌اُم"
    return word + "م"


def decimal(whole: str, fraction: str) -> str:
    fraction = fraction.rstrip("0")
    if not fraction:
        return cardinal(int(whole))
    if len(fraction) in _FRACTIONS:
        tail = f"{cardinal(int(fraction))} {_FRACTIONS[len(fraction)]}"
        return tail if int(whole) == 0 else f"{cardinal(int(whole))} و {tail}"
    return f"{cardinal(int(whole))} ممیز {digits(fraction)}"

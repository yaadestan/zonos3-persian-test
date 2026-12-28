"""Formulas in a Persian text, plain (x² + 1 = 0) or LaTeX ($\\frac{a}{b}$), as they are read aloud."""

from __future__ import annotations

import re

from .numbers import cardinal, decimal, ordinal

EZAFE = "\u0650"
LETTERS = dict(
    zip(
        "abcdefghijklmnopqrstuvwxyz",
        "اِی بی سی دی ای اِف جی اِچ آی جِی کِی اِل اِم اِن اُ پی کیو آر اِس تی یو وی دابِل‌یو ایکس وای زِد".split(),
        strict=True,
    )
)
_GREEK = {
    "α": "آلفا", "β": "بتا", "γ": "گاما", "δ": "دلتا", "Δ": "دلتا", "ε": "اپسیلون", "θ": "تتا", "λ": "لاندا", "μ": "مو",
    "π": "پی", "ρ": "رو", "σ": "سیگما", "τ": "تاو", "φ": "فی", "ω": "اُمگا", "Ω": "اُمگا", "∞": "بی‌نهایت",
}  # fmt: skip
_FUNCTIONS = {
    "sin": "سینوسِ", "cos": "کسینوسِ", "tan": "تانژانتِ", "cot": "کتانژانتِ", "log": "لگاریتمِ", "ln": "لگاریتمِ طبیعیِ",
}  # fmt: skip
_RELATIONS = {
    "=": "مساوی", "≠": "مخالفِ", "<": "کوچک‌تر از", ">": "بزرگ‌تر از", "≤": "کوچک‌تر یا مساوی", "≥": "بزرگ‌تر یا مساوی",
    "≈": "تقریباً مساوی", "→": "به سمتِ",
}  # fmt: skip
_SUMS = {"+": "به‌علاوه‌ی", "-": "منهای", "±": "مثبت منفی"}
_LATEX = {
    "times": "×", "cdot": "×", "div": "÷", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠", "pm": "±",
    "approx": "≈", "infty": "∞", "to": "→", "rightarrow": "→", "int": "∫", "sum": "∑", "sqrt": "√", "frac": "\\frac",
    "dfrac": "\\frac", "tfrac": "\\frac", "lim": "lim", "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "Delta": "Δ",
    "epsilon": "ε", "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ",
    "omega": "ω", "Omega": "Ω", **{name: name for name in _FUNCTIONS},
}  # fmt: skip
_SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ", "0123456789+-n")
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_ALIKE = str.maketrans({"−": "-", "–": "-", "·": "×", "*": "×", "⋅": "×", "∆": "Δ", "µ": "μ"})
_TOKEN = re.compile(r"\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\\frac|sin|cos|tan|cot|log|ln|lim|[A-Za-z]|\S")
_OPENING, _CLOSING = {"(": ")", "{": "}", "[": "]"}, ")}]"
_END = "\0"


def _latex(text: str) -> str:
    text = re.sub(r"\\(?:left|right|displaystyle|,|;|!|quad)(?![A-Za-z])", " ", text)
    return re.sub(r"\\([A-Za-z]+)", lambda m: f" {_LATEX[m[1]]} " if m[1] in _LATEX else m[0], text)


def _plain(text: str) -> str:
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ]+", lambda m: "^{" + m[0].translate(_SUPER) + "}", text.translate(_ALIKE))
    text = re.sub(r"[₀₁₂₃₄₅₆₇₈₉]+", lambda m: "_{" + m[0].translate(_SUB) + "}", text)
    for written, sign in (("<=", "≤"), (">=", "≥"), ("!=", "≠"), ("->", "→")):
        text = text.replace(written, sign)
    return text


class _Reader:
    """Recursive descent: relation > sum > product > power > atom. ``ValueError`` means: this is not a formula."""

    def __init__(self, text: str):
        self.tokens = [*_TOKEN.findall(_plain(_latex(text))), _END]
        self.at = 0

    @property
    def next(self) -> str:
        return self.tokens[self.at]

    def take(self, expected: str = "") -> str:
        token = self.next
        if token == _END or (expected and token != expected):
            raise ValueError(f"unexpected {token!r}")
        self.at += 1
        return token

    def read(self) -> str:
        spoken = self.relation()
        if self.next != _END:
            raise ValueError(f"unexpected {self.next!r}")
        return spoken

    def relation(self) -> str:
        out = [self.sum()]
        while self.next in _RELATIONS or self.next == ",":
            sign = self.take()
            if sign == ",":
                out[-1] += "،"
            else:
                out.append(_RELATIONS[sign])
            out.append(self.sum())
        return " ".join(out)

    def sum(self) -> str:
        out = []
        if self.next in ("-", "+", "±"):
            out.append({"-": "منفی", "+": "مثبت", "±": "مثبت منفی"}[self.take()])
        out.append(self.product())
        while self.next in _SUMS:
            out += [_SUMS[self.take()], self.product()]
        return " ".join(out)

    def product(self) -> str:
        out = [self.power()]
        while True:
            if self.next == "×":
                self.take()
                out += ["ضرب در", self.power()]
            elif self.next in ("/", "÷"):
                self.take()
                out = self._divided(out, self.power())
            elif self._starts_atom():
                out.append(self.power())
            else:
                return " ".join(out)

    def _divided(self, over: list[str], under: str) -> list[str]:
        return [*over, "تقسیم بر", under]

    def _starts_atom(self) -> bool:
        token = self.next
        return token != _END and (token[0].isalnum() or token in ("(", "{", "[", "√", "∫", "∑", "\\frac")) and token not in _SUMS

    def power(self) -> str:
        grouped = self.next in _OPENING
        base = self.atom()
        while self.next in ("^", "_", "!", "%", "'"):
            sign = self.take()
            if sign == "_":
                base = f"{base} {self._argument()}"
            elif sign == "^":
                base = f"{base}{'، همه' if grouped else ''} به توانِ {self._argument()}"
            else:
                base += {"!": " فاکتوریل", "%": " درصد", "'": " پریم"}[sign]
        return base

    def _argument(self) -> str:
        """What stands after ^ or _: one sign, a signed number, or a group in braces, without the word for the group."""
        if self.next in _OPENING:
            closing = _OPENING[self.take()]
            inside = self.relation()
            self.take(closing)
            return inside
        if self.next == "-":
            self.take()
            return "منفی " + self.atom()
        return self.atom()

    def _bounds(self, words: tuple[str, str]) -> str:
        low = high = ""
        while self.next in ("_", "^"):
            if self.take() == "_":
                low = self._argument()
            else:
                high = self._argument()
        return " ".join(f"{word} {value}" for word, value in zip(words, (low, high), strict=True) if value)

    def atom(self) -> str:
        token = self.take()
        if token[0].isdigit():
            whole, _, fraction = token.replace(",", "").partition(".")
            return decimal(whole, fraction) if fraction else cardinal(int(whole))
        if token in _FUNCTIONS:
            name = _FUNCTIONS[token]
            if self.next == "^":
                self.take()
                power = self._argument()
                return f"{name.removesuffix(EZAFE)} به توانِ {power}{'ی' if power.endswith('و') else EZAFE} {self.power()}"
            if self.next == "_":
                self.take()
                base = self._argument()
                return f"{name} {self.power()} در پایه‌ی {base}"
            return f"{name} {self.power()}"
        if token == "\\frac":
            over, under = self._argument(), self._argument()
            return fraction_words(over, under)
        if token == "√":
            return f"رادیکالِ {self._argument()}"
        if token == "lim":
            return f"حدِ، {self._bounds(('وقتی', 'تا'))}، {self.power()}".replace("،،", "،")
        if token in ("∫", "∑"):
            name = "انتگرالِ" if token == "∫" else "مجموعِ"
            bounds = self._bounds(("از", "تا"))
            return f"{name} {bounds}{'، ' if bounds else ''}{self.product()}"
        if token == "|":
            inside = self.sum()
            self.take("|")
            return f"قدرِ مطلقِ {inside}"
        if token in _OPENING:
            inside = self.relation()
            self.take(_OPENING[token])
            return f"پرانتز، {inside}" if token == "(" and " " in inside else inside
        if token in _GREEK:
            return _GREEK[token]
        if token.lower() in LETTERS:
            return LETTERS[token.lower()]
        raise ValueError(f"unexpected {token!r}")


_NUMBERS = {cardinal(n): n for n in range(1, 101)}


def fraction_words(over: str, under: str) -> str:
    """Simple fractions as in speech (سه چهارم), others with their division."""
    if over in _NUMBERS and _NUMBERS.get(under, 1) > 1:
        return f"{over} {ordinal(_NUMBERS[under])}"
    return f"{over}، تقسیم بر {under}"


def read_formula(formula: str) -> str | None:
    """How ``formula`` is said, or None when it cannot be read as one."""
    try:
        return re.sub(r" +", " ", _Reader(formula).read()).replace("پرانتز، پرانتز،", "پرانتز،")
    except ValueError:
        return None


_SIGNS = "=<>≤≥≠≈±√∫∑∞×÷^⁰¹²³⁴⁵⁶⁷⁸⁹⁻ⁿ₀₁₂₃₄₅₆₇₈₉" + "".join(set(_GREEK))
_DELIMITED = re.compile(r"\$\$(.+?)\$\$|\\\((.+?)\\\)|\\\[(.+?)\\\]|\$([^$\n]*[A-Za-z\\=^_][^$\n]*)\$", re.S)
_PIECE = rf"(?:sin|cos|tan|cot|log|ln|lim|(?<![A-Za-z])[A-Za-z]{{1,2}}(?![A-Za-z])|\d+(?:[.,]\d+)*[A-Za-z]{{0,3}}(?![A-Za-z])|[-+*/−–·⋅|!()'_{{}}{re.escape(_SIGNS)}])"
_BARE = re.compile(rf"{_PIECE}(?: ?{_PIECE})+")
_MULTIPLE = re.compile(r"(?<![\w.,/])\d+[abcnxyz](?!\w)")
_SLASH = re.compile(r"(?<![\w.,/])(\d{1,3})/(\d{1,3})(?![\w/])")
_OPERATOR = re.compile(
    rf"[{re.escape(_SIGNS)}]|(?<![A-Za-z])[a-z] ?[-+*/−] ?[a-z\d](?![A-Za-z])|(?<![A-Za-z])[A-Za-z]_[A-Za-z\d](?![A-Za-z])|\d ?[+*×÷] ?\d"
    r"|(?<![A-Za-z])(?:sin|cos|tan|cot|log|ln) ?(?:[\d(]|[a-z](?![A-Za-z]))"
)


def speak_formulas(text: str) -> str:
    """Replace every formula in ``text`` by its words; what is not surely a formula stays as it is."""

    def delimited(match: re.Match) -> str:
        return read_formula(next(g for g in match.groups() if g)) or match[0]

    def bare(match: re.Match) -> str:
        found = match[0]
        if not _OPERATOR.search(found):
            return found
        # A bracket that only encloses the formula in the sentence stays outside.
        for start, end in ((0, len(found)), (1, len(found)), (0, len(found) - 1)):
            spoken = read_formula(found[start:end])
            if spoken:
                return found[:start] + spoken + found[end:]
        return found

    def slash(match: re.Match) -> str:
        over, under = int(match[1]), int(match[2])
        if 0 < over < under and (under <= 10 or under == 100 or over == 1):
            return fraction_words(cardinal(over), cardinal(under))
        # Persian writes the decimal point as a slash: a grade of ۱۸/۵.
        return decimal(match[1], match[2]) if under > 0 and len(match[2]) < 3 else match[0]

    text = _BARE.sub(bare, _DELIMITED.sub(delimited, text))
    return _SLASH.sub(slash, _MULTIPLE.sub(lambda m: read_formula(m[0]) or m[0], text))

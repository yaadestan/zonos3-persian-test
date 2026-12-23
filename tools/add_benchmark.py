"""Add the benchmark of a GitHub issue to benchmarks/results.json and to the README's table.

Run by .github/workflows/benchmark.yml with the issue in ISSUE_BODY, ISSUE_USER and ISSUE_NUMBER. Anyone can open an
issue, so only known fields of known types get through, and text loses everything that means something in Markdown.
``python tools/add_benchmark.py table`` only writes the tables again.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results.json"
READMES = ("README.md", "README.en.md")
START, END = "<!-- benchmarks -->", "<!-- /benchmarks -->"
BACKENDS = {"local"}  # the hardware of a server or of the Space is not the reporter's


def text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("a name is missing")
    return " ".join(re.sub(r"[^\w .,()@/+-]", " ", value).split())[:80]


def number(value: object, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"a number is not from {low} to {high}")
    return value


def parse(body: str) -> dict:
    match = re.search(r"```json\s*(\{.*?\})\s*```", body, re.S)
    if not match or len(match[1]) > 5000:
        raise ValueError("the issue has no benchmark")
    raw = json.loads(match[1])
    if raw["backend"] not in BACKENDS:
        raise ValueError("only results of your own hardware are listed")
    if not re.fullmatch(r"20\d\d-\d\d-\d\d", raw["date"]):
        raise ValueError("the date is not valid")
    machine = raw["hardware"]
    return {
        "hamava": text(raw["hamava"]),
        "date": raw["date"],
        "backend": raw["backend"],
        "hardware": {
            "os": text(machine["os"]),
            "cpu": text(machine["cpu"]),
            "threads": int(number(machine["threads"], 1, 4096)),
            "ram_gb": number(machine["ram_gb"], 1, 100000),
            "gpus": [{"name": text(g["name"]), "vram_gb": number(g["vram_gb"], 0, 10000)} for g in machine["gpus"][:16]],
        },
        "results": {
            language: {
                "speech_s": number(raw["results"][language]["speech_s"], 0, 1e6),
                "audio_s": number(raw["results"][language]["audio_s"], 0.1, 1e4),
                "rtf": number(raw["results"][language]["rtf"], 0, 1e6),
                "transcribe_s": number(raw["results"][language]["transcribe_s"], 0, 1e6),
                "match": number(raw["results"][language]["match"], 0, 1),
            }
            for language in ("fa", "en")
        },
    }


def table(entries: list[dict]) -> str:
    if not entries:
        return "_No results yet. / هنوز نتیجه‌ای ثبت نشده است._"
    lines = [
        "| CPU | RAM | GPU | OS | Mode | RTF fa / en | Match fa / en | By |",
        "|---|---:|---|---|---|---:|---:|---|",
    ]
    for e in sorted(entries, key=lambda e: e["results"]["fa"]["rtf"]):
        h, fa, en = e["hardware"], e["results"]["fa"], e["results"]["en"]
        gpus = ", ".join(f"{g['name']} ({g['vram_gb']:g} GB)" for g in h["gpus"]) or "-"
        by = f"[{e['user']}](https://github.com/{e['user']})" if e.get("user") else "-"
        lines.append(
            f"| {h['cpu']} ({h['threads']} threads) | {h['ram_gb']:g} GB | {gpus} | {h['os']} | {e['backend']} "
            f"| {fa['rtf']:g} / {en['rtf']:g} | {fa['match']:.0%} / {en['match']:.0%} | {by}, {e['date']} |"
        )
    return "\n".join(lines)


def write_tables(entries: list[dict]) -> None:
    for name in READMES:
        path = ROOT / name
        before, start, rest = path.read_text("utf-8").partition(START)
        _, end, after = rest.partition(END)
        if not (start and end):
            raise SystemExit(f"{name} has no {START} ... {END}")
        path.write_text(f"{before}{START}\n\n{table(entries)}\n\n{END}{after}", "utf-8", newline="\n")


def main() -> None:
    entries = json.loads(RESULTS.read_text("utf-8"))
    if sys.argv[1:] != ["table"]:
        try:
            entry = parse(os.environ["ISSUE_BODY"])
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise SystemExit(f"not a valid benchmark: {type(exc).__name__}: {exc}") from exc
        user = os.environ["ISSUE_USER"]
        if not re.fullmatch(r"[A-Za-z0-9-]{1,39}", user):
            raise SystemExit("not a valid user")
        entry |= {"user": user, "issue": int(os.environ["ISSUE_NUMBER"])}
        # A user's newer result on the same machine and mode replaces the older one.
        same = lambda e: (e.get("user"), e["backend"], e["hardware"]["cpu"], e["hardware"]["gpus"])  # noqa: E731
        entries = [e for e in entries if same(e) != same(entry)] + [entry]
        RESULTS.write_text(json.dumps(entries, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    write_tables(entries)


if __name__ == "__main__":
    main()

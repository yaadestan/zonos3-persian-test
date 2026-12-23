"""Load the local engine and run one request on it."""

from __future__ import annotations

from ..download import SMALL_DIR
from . import stubs


def load():
    stubs.install()  # before any import of zonos3's codec
    from .offload import OffloadLM
    from .space.runtime import Runtime

    return Runtime(SMALL_DIR, "cpu", OffloadLM)


def generate(runtime, body: dict) -> tuple[str, bytes]:
    from .space.runtime import parse

    text, audio = [], bytearray()

    def emit(kind: str, value) -> None:
        if kind == "text":
            text.append(value)
        else:
            audio.extend(value)

    runtime.run(parse(body), emit, lambda: False)
    return "".join(text), bytes(audio)

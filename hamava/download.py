"""Resumable downloads from Hugging Face with the standard library.

``python -m hamava.download g2p``    the 33 MB Persian pronunciation model (setup does this)
``python -m hamava.download ezafe``  two models that place the ezafe better (0.5 GB, optional)
``python -m hamava.download model``  ZONOS3-Small in 4-bit, about 40 GB, into models/ZONOS3-Small
``python -m hamava.download local``  the packages of the local engine, then the model (the studio does this by itself)
``python -m hamava.download pokka``  Pokka 1.0, a small speech model to compare with (0.5 GB), into models/pokka

Run the same command again after an interruption: it goes on where it stopped. HF_TOKEN is used if it is set.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .config import MODELS, ROOT, hf_token, tls

G2P_REPO = "mehdi-hf/persian-g2p-tiny"
G2P_PATH = MODELS / "persian-g2p-tiny" / "model.safetensors"
EZAFE_REPOS = {
    "abreza/persian-ezafe-albert": MODELS / "persian-ezafe-albert",
    "Nimruz/Persian-Ezafe-ParsBERT": MODELS / "persian-ezafe-parsbert",
}
EZAFE_FILES = ("tokenizer.json", "model.safetensors")
SMALL_REPO = "Zyphra/ZONOS3-Small"
SMALL_DIR = MODELS / "ZONOS3-Small"
SMALL_FILES = ("config", "tokenizer", "manifest", "wave_encoder", "refcomp", "codec_decoder", "lm_dense", "lm_experts_nvfp4")
CHUNK = 1 << 20
POKKA_REPO = "bgub/pokka"
POKKA_DIR = MODELS / "pokka"
POKKA_FILES = ("config.json", "tokenizer-v5.json", "model.safetensors")
POKKA_PACKAGES = ("pokka-tts==1.0.5", "av>=16")
ENGINE_SOURCE = "https://github.com/Zyphra/ZONOS3-Small/archive/afdf4d000d1423b11fca777fa0a9ed2958ef740c.zip"
ENGINE_MODULES = ("torch", "av", "scipy", "numba", "zonos3")


def _open(url: str, start: int = 0):
    headers = {"User-Agent": "hamava"}
    if start:
        headers["Range"] = f"bytes={start}-"
    request = urllib.request.Request(url, headers=headers)
    if token := hf_token():
        request.add_unredirected_header("Authorization", f"Bearer {token}")  # never sent on to the CDN
    return urllib.request.urlopen(request, timeout=60, context=tls())


def tree(repo: str) -> dict[str, dict]:
    with _open(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true") as response:
        return {f["path"]: f for f in json.load(response) if f["type"] == "file"}


def fetch(repo: str, info: dict, target: Path) -> None:
    size = info["size"]
    if target.exists() and target.stat().st_size == size:
        print(f"{target.name}: already here", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    failures, shown = 0, 0.0
    while (have := part.stat().st_size if part.exists() else 0) < size:
        try:
            with _open(f"https://huggingface.co/{repo}/resolve/main/{info['path']}", have) as response:
                if have and response.status != 206:
                    have = 0  # the server ignored the range: start over
                began, first = time.time(), have
                with part.open("ab" if have else "wb") as out:
                    while block := response.read(CHUNK):
                        out.write(block)
                        have += len(block)
                        failures = 0
                        if time.time() - shown > 30:
                            shown = time.time()
                            speed = (have - first) / max(shown - began, 0.1)
                            left = (size - have) / max(speed, 1) / 3600
                            print(
                                f"{target.name}: {have / 1e9:.2f}/{size / 1e9:.2f} GB  {speed / 1e6:.2f} MB/s  {left:.1f} h left",
                                flush=True,
                            )
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404):
                raise SystemExit(f"{info['path']}: HTTP {exc.code}") from exc
            failures += 1
        except OSError:
            failures += 1
        if failures:
            if failures > 60:
                raise SystemExit("the connection keeps failing; run the same command again later to go on")
            print(f"{target.name}: connection lost, trying again", flush=True)
            time.sleep(min(5 * failures, 60))
    if expected := (info.get("lfs") or {}).get("oid"):
        digest = hashlib.sha256()
        with part.open("rb") as file:
            while block := file.read(CHUNK * 8):
                digest.update(block)
        if digest.hexdigest() != expected:
            part.unlink()
            raise SystemExit(f"{target.name}: the file was damaged and has been removed; run the command again")
    part.replace(target)
    print(f"{target.name}: done", flush=True)


def g2p() -> None:
    if not G2P_PATH.exists():
        fetch(G2P_REPO, tree(G2P_REPO)["model.safetensors"], G2P_PATH)


def tokenizers_fit() -> bool:
    """Version 1 of tokenizers has another interface, which the ezafe tagger does not know."""
    try:
        return int(importlib.metadata.version("tokenizers").split(".")[0]) < 1
    except importlib.metadata.PackageNotFoundError:
        return False


def ezafe_ready() -> bool:
    here = all((folder / name).exists() for folder in EZAFE_REPOS.values() for name in EZAFE_FILES)
    return here and tokenizers_fit()


def ezafe() -> None:
    if not tokenizers_fit():
        pip("tokenizers>=0.20,<1")
    for repo, folder in EZAFE_REPOS.items():
        files = tree(repo)
        for name in EZAFE_FILES:
            fetch(repo, files[name], folder / name)


def _lock(name: str = ".lock"):
    """One download of a model at a time: two would write the same file. The lock ends with the process."""
    MODELS.mkdir(parents=True, exist_ok=True)
    file = (MODELS / name).open("a+")
    try:
        if os.name == "nt":
            import msvcrt

            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("another download is running") from None
    return file


def downloaded_gb() -> float:
    return sum(f.stat().st_size for f in SMALL_DIR.glob("*")) / 1e9 if SMALL_DIR.exists() else 0.0


def model_ready() -> bool:
    return all(
        (SMALL_DIR / f"{s}.{'json' if s in ('config', 'tokenizer', 'manifest') else 'safetensors'}").exists() for s in SMALL_FILES
    )


def packages_ready() -> bool:
    importlib.invalidate_caches()  # they may have been installed since this process started
    return all(importlib.util.find_spec(name) for name in ENGINE_MODULES)


def pip(*arguments: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q", *arguments], check=True)


def packages() -> None:
    if packages_ready():
        return
    print("installing the packages of the local engine", flush=True)
    if not importlib.util.find_spec("torch"):
        pip("torch", *([] if sys.platform == "darwin" else ["--index-url", "https://download.pytorch.org/whl/cpu"]))
    pip("-r", str(ROOT / "requirements-local.txt"))
    pip("--no-deps", f"zonos3 @ {ENGINE_SOURCE}")  # its own dependencies are CUDA compilers


def model() -> None:
    lock = _lock()  # noqa: F841  (held until the process ends)
    files = tree(SMALL_REPO)
    wanted = [f for stem in SMALL_FILES for p, f in files.items() if p.startswith(f"zonos3/{stem}.")]
    missing = [f for f in wanted if not (SMALL_DIR / Path(f["path"]).name).exists()]
    parts = SMALL_DIR.glob("*.part") if SMALL_DIR.exists() else []
    need = sum(f["size"] for f in missing) - sum(p.stat().st_size for p in parts)
    if shutil.disk_usage(MODELS).free < need + 5e9:
        raise SystemExit(f"not enough disk space: {need / 1e9:.0f} GB and 5 GB of margin are needed")
    print(f"{len(missing)} files, {need / 1e9:.1f} GB to go", flush=True)
    for info in wanted:
        fetch(SMALL_REPO, info, SMALL_DIR / Path(info["path"]).name)


def local() -> None:
    packages()
    model()


def pokka() -> None:
    lock = _lock(".pokka-lock")  # noqa: F841
    print("installing Pokka's packages", flush=True)
    pip("--only-binary", "pokka-tts", *POKKA_PACKAGES)  # building it would need a Rust compiler
    folder = "pokka-q8/"
    files = [f for path, f in tree(POKKA_REPO).items() if path.startswith(folder)]
    for info in sorted(files, key=lambda f: f["size"]):  # the weights last: they make it complete
        fetch(POKKA_REPO, info, POKKA_DIR / info["path"].removeprefix(folder))


if __name__ == "__main__":
    tasks = {"g2p": g2p, "ezafe": ezafe, "model": model, "local": local, "pokka": pokka}
    if len(sys.argv) != 2 or sys.argv[1] not in tasks:
        raise SystemExit(__doc__)
    tasks[sys.argv[1]]()

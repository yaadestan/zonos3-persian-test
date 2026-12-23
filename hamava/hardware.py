"""What this computer has, and the way of running ZONOS3-Small that fits it."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from .config import ROOT

LOCAL_GB = 40.3  # the 4-bit model
MIN_RAM_GB = 15  # 7 GB for the dense part and the codec, the rest for the system and cached experts
ENGINE = (
    "uvx --python 3.12 --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match "
    '--from "zonos3[server] @ git+https://github.com/Zyphra/ZONOS3-Small" zonos3-serve --precision {precision}'
)


def cores() -> int:
    """The processors this process may use: a container is often allowed a few of the many the machine has."""
    count = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
    except (OSError, ValueError):
        try:
            quota, period = (Path(f"/sys/fs/cgroup/cpu/cpu.cfs_{n}_us").read_text().strip() for n in ("quota", "period"))
        except OSError:
            return count
    return count if quota in ("max", "-1") else max(1, min(count, int(quota) // int(period)))


def _ram_gb() -> float:
    if sys.platform == "win32":

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "free", "page", "page_free", "virtual", "virtual_free", "extended")
            ]

        status = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.total / 2**30
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


def _output(*command: str) -> str:
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=15, creationflags=flags).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _cpu() -> str:
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if sys.platform == "darwin":
        return _output("sysctl", "-n", "machdep.cpu.brand_string")
    cpuinfo = Path("/proc/cpuinfo")
    for line in cpuinfo.read_text().splitlines() if cpuinfo.exists() else ():
        if line.startswith("model name"):
            return line.partition(":")[2].strip()
    return platform.machine()


def _gpus() -> list[dict]:
    gpus = []
    query = _output("nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits")
    for line in query.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[1].isdigit():
            gpus.append({"name": parts[0], "vram_gb": round(int(parts[1]) / 1024, 1), "compute": parts[2]})
    return gpus


@lru_cache(maxsize=1)
def detect() -> dict:
    """Only model names and sizes: this is also what a shared benchmark contains."""
    system = "macOS" if sys.platform == "darwin" else platform.system()
    release = platform.mac_ver()[0] if sys.platform == "darwin" else platform.release()
    return {
        "os": f"{system} {release}",
        "cpu": _cpu(),
        "threads": cores(),
        "ram_gb": round(_ram_gb(), 1),
        "gpus": _gpus(),
    }


def plan(hardware: dict, free_gb: float, already_gb: float = 0) -> dict:
    """``mode`` is where the model should run; ``reason`` is a key of the page's texts."""
    if hardware["os"].startswith("Linux"):
        for gpu in hardware["gpus"]:
            if gpu["compute"].startswith("9.") and gpu["vram_gb"] >= 44:  # the engine's kernels are for Hopper only
                precision = "q8" if gpu["vram_gb"] >= 78 else "nvfp4"
                return {"mode": "server", "reason": "planServer", "command": ENGINE.format(precision=precision)}
    if hardware["ram_gb"] < MIN_RAM_GB:
        return {"mode": "space", "reason": "planRam"}
    if sys.version_info < (3, 12):
        return {"mode": "space", "reason": "planPython"}
    if free_gb + already_gb < LOCAL_GB + 5:
        return {"mode": "space", "reason": "planDisk"}
    return {"mode": "local", "reason": "planLocal"}


def free_gb() -> float:
    return shutil.disk_usage(ROOT).free / 1e9

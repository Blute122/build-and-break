"""Run-environment checks and readings for reproducibility (phase 6.2).

- :func:`ensure_ollama_version`: the pre-run guard. The Ollama *server* updates itself, and an
  update changed generations between Phases 5 and 5.1 with identical model digests, so reported
  runs abort unless the server reports exactly ``ollama.server_version``.
- :func:`power_status`: whether the machine is plugged in, recorded with every run (Phase 5.1
  saw CPU-bound stages run ~3x slower on one day). Windows only, through ``ctypes``
  (``GetSystemPowerStatus``): no extra dependency; elsewhere it reports "unknown".
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any

import httpx

from bnb.config import Settings


class ServerVersionError(Exception):
    """The Ollama server is not the pinned version: the run must not start."""


def ollama_server_version(settings: Settings) -> str:
    try:
        return httpx.get(f"{settings.ollama.host}/api/version", timeout=5).json()["version"]
    except (httpx.HTTPError, KeyError, ValueError):
        return "unknown"


def ensure_ollama_version(settings: Settings) -> str:
    """The server version, or :class:`ServerVersionError` if it is not the pinned one."""
    actual = ollama_server_version(settings)
    pinned = settings.ollama.server_version
    if actual != pinned:
        raise ServerVersionError(
            f"Ollama server is {actual}, pinned {pinned} (ollama.server_version): stop the "
            "auto-updated server or change the pin deliberately and record it in DECISIONS.md"
        )
    return actual


class _PowerStatus(ctypes.Structure):
    _fields_ = (
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    )


def power_status() -> dict[str, Any]:
    """{"ac": "plugged in" | "on battery" | "unknown", "battery_percent", "battery_saver"}."""
    unknown: dict[str, Any] = {"ac": "unknown", "battery_percent": None, "battery_saver": None}
    if sys.platform != "win32":
        return unknown
    status = _PowerStatus()
    try:
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return unknown
    except (AttributeError, OSError):
        return unknown
    ac = {0: "on battery", 1: "plugged in"}.get(status.ACLineStatus, "unknown")
    percent = None if status.BatteryLifePercent == 255 else int(status.BatteryLifePercent)
    return {"ac": ac, "battery_percent": percent, "battery_saver": bool(status.SystemStatusFlag)}

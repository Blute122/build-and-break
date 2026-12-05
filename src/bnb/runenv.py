"""Run-environment checks and readings for reproducibility (phase 6.2).

- :func:`ensure_ollama_version`: the pre-run guard. The Ollama *server* updates itself, and an
  update changed generations between Phases 5 and 5.1 with identical model digests, so reported
  runs abort unless the server reports exactly ``ollama.server_version``. Phase 8.1: reported
  runs also re-check it after every generation (``OllamaGenerator``), and
  :func:`ensure_resume_matches` makes a resumed run abort if the server version or a model
  digest differs from what the run recorded at its start.
- :func:`power_status`: whether the machine is plugged in, recorded with every run (Phase 5.1
  saw CPU-bound stages run ~3x slower on one day). Windows only, through ``ctypes``
  (``GetSystemPowerStatus``): no extra dependency; elsewhere it reports "unknown".
- :func:`ensure_on_ac` (phase 8.2, team decision): reported runs check the power source before
  they start (and so on every resume) and after every generation; on battery they stop at the
  current case with :class:`PowerSourceError` (the case is not stored, the run is resumable).
  The reporting benchmark slept on battery mid-run, which turned one request into a timeout.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Mapping
from typing import Any

import httpx

from bnb.config import Settings


class ServerVersionError(Exception):
    """The Ollama server is not the pinned version: the run must not start."""


class RunEnvironmentChangedError(ServerVersionError):
    """A resumed run would continue on a different server version or model digest than it
    recorded at its start: it must not mix them (start a new run instead)."""


def server_version_at(host: str) -> str:
    try:
        return httpx.get(f"{host}/api/version", timeout=5).json()["version"]
    except (httpx.HTTPError, KeyError, ValueError):
        return "unknown"


def ollama_server_version(settings: Settings) -> str:
    return server_version_at(settings.ollama.host)


def ensure_resume_matches(
    run_id: str, recorded: Mapping[str, str | None], current: Mapping[str, str]
) -> None:
    """Raise :class:`RunEnvironmentChangedError` if any value in ``current`` (the server
    version, model digests) differs from what the run recorded at its start."""
    diffs = [
        f"{key}: recorded {recorded.get(key)!r}, now {value!r}"
        for key, value in current.items()
        if recorded.get(key) != value
    ]
    if diffs:
        raise RunEnvironmentChangedError(
            f"run {run_id} cannot resume, its environment changed ({'; '.join(diffs)}); "
            "it is not continued on a different version (start a new run)"
        )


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


class PowerSourceError(RuntimeError):
    """The machine is on battery: a reported run stops at the current case (it is resumable)
    instead of continuing."""


ON_BATTERY = "on battery"


def ensure_on_ac() -> dict[str, Any]:
    """The current :func:`power_status`, or :class:`PowerSourceError` if on battery. "unknown"
    (no battery API, non-Windows) passes; it is recorded with every row."""
    status = power_status()
    if status.get("ac") == ON_BATTERY:
        raise PowerSourceError(
            f"on battery ({status.get('battery_percent')}%): the run stops here and is "
            "resumable; plug in the charger, keep the lid open, then resume it"
        )
    return status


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
    ac = {0: ON_BATTERY, 1: "plugged in"}.get(status.ACLineStatus, "unknown")
    percent = None if status.BatteryLifePercent == 255 else int(status.BatteryLifePercent)
    return {"ac": ac, "battery_percent": percent, "battery_saver": bool(status.SystemStatusFlag)}

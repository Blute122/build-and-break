"""Phase 6.2: the pinned Ollama server version and the power-status reading."""

from __future__ import annotations

import pytest

from bnb import runenv
from bnb.config import get_settings

SETTINGS = get_settings()


def test_the_pinned_server_version_is_in_config() -> None:
    assert SETTINGS.ollama.server_version == "0.40.19"


def test_a_different_server_version_aborts(monkeypatch) -> None:
    monkeypatch.setattr(runenv, "ollama_server_version", lambda _s: "0.40.17")
    with pytest.raises(runenv.ServerVersionError, match=r"0\.40\.17.*pinned 0\.40\.19"):
        runenv.ensure_ollama_version(SETTINGS)
    monkeypatch.setattr(runenv, "ollama_server_version", lambda _s: "unknown")  # server down
    with pytest.raises(runenv.ServerVersionError):
        runenv.ensure_ollama_version(SETTINGS)
    monkeypatch.setattr(runenv, "ollama_server_version", lambda _s: "0.40.19")
    assert runenv.ensure_ollama_version(SETTINGS) == "0.40.19"


def test_power_status_has_a_fixed_shape() -> None:
    status = runenv.power_status()
    assert set(status) == {"ac", "battery_percent", "battery_saver"}
    assert status["ac"] in ("plugged in", "on battery", "unknown")

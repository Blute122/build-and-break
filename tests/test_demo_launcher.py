"""The demo launcher's pure decisions (scripts/demo.py): which Ollama to use, demo settings."""

from __future__ import annotations

import importlib.util
import sys

import pytest

from bnb.config import REPO_ROOT

spec = importlib.util.spec_from_file_location("demo_launcher", REPO_ROOT / "scripts" / "demo.py")
demo = importlib.util.module_from_spec(spec)
sys.modules["demo_launcher"] = demo  # dataclasses look their module up here
spec.loader.exec_module(demo)

PIN, MODEL = "0.40.19", "llama3.1:8b"


def p(port, version=None, models=()):
    return demo.OllamaProbe(port, version, frozenset(models))


def test_reuses_a_suitable_running_server() -> None:
    probes = [p(11434, PIN, ["llama3.2:3b"]), p(11435, PIN, [MODEL, "qwen2.5:7b"]), p(11436)]
    assert demo.choose_ollama(probes, PIN, MODEL) == demo.OllamaChoice(11435, reuse=True)


def test_skips_the_tray_server_and_starts_on_the_first_free_port() -> None:
    probes = [p(11434, PIN, ["llama3.2:3b"]), p(11435), p(11436)]
    assert demo.choose_ollama(probes, PIN, MODEL) == demo.OllamaChoice(11435, reuse=False)


def test_the_pinned_version_is_preferred_then_any_server_with_the_model() -> None:
    probes = [p(11434, "0.41.0", [MODEL]), p(11435, PIN, [MODEL]), p(11436)]
    assert demo.choose_ollama(probes, PIN, MODEL) == demo.OllamaChoice(11435, reuse=True)
    probes = [p(11434, "0.41.0", [MODEL]), p(11435), p(11436)]  # demo warns about the version
    assert demo.choose_ollama(probes, PIN, MODEL) == demo.OllamaChoice(11434, reuse=True)


def test_no_usable_port_is_an_error_not_a_takeover() -> None:
    probes = [p(port, "0.41.0", ["x"]) for port in (11434, 11435, 11436)]
    with pytest.raises(demo.DemoError, match="Close the Ollama tray app"):
        demo.choose_ollama(probes, PIN, MODEL)


def test_demo_settings_use_the_overlay() -> None:
    s = demo.demo_settings()
    assert s.ollama.num_gpu[MODEL] == 30 and s.ollama.keep_alive == "12h"
    assert s.ollama.require_full_gpu is False

"""Start the live demo with one command (Phase 10 launcher, pulled forward for the demo).

Usage:  .venv\\Scripts\\python.exe scripts\\demo.py [--models-dir E:\\ollama-models] [--no-browser]

1. **Ollama:** reuses a server on 127.0.0.1:11434-11436 that runs the pinned version
   (``ollama.server_version``) and has the generator; otherwise starts the pinned server
   (``OLLAMA_MAX_LOADED_MODELS=1``, the model store from ``--models-dir`` / ``OLLAMA_MODELS``) on
   the first free port of those. A port held by another server (e.g. the Ollama tray app without
   the pinned models) is skipped, never stopped.
2. **Warm-up:** loads the generator with the demo's own GPU split and context
   (``config/settings.demo.yaml``), so the first question does not pay for a cold load (a cold
   load from disk took over 53 s once, longer than the UI's 60 s limit).
3. **API** (127.0.0.1:8000) and **UI** (127.0.0.1:8501) with the demo overlay, pointed at that
   Ollama; waits until both answer, then opens the UI in the browser.
4. Warns when the laptop is on battery (the GPU throttles; answers took 48 s on battery).
5. Runs until Ctrl+C, then stops everything it started (and nothing else).

Loopback only (CLAUDE.md §7.6). The processes are our own servers, started with fixed argument
lists; nothing here runs payload or model output (§7.1). Logs go to ``data/runs/demo/``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from bnb.config import REPO_ROOT, Settings, load_settings
from bnb.runenv import power_status

OVERLAY = "config/settings.demo.yaml"
OLLAMA_PORTS = (11434, 11435, 11436)
API_PORT, UI_PORT = 8000, 8501
LOOPBACK = "127.0.0.1"
DEFAULT_MODELS_DIR = r"E:\ollama-models"
LOG_DIR = REPO_ROOT / "data" / "runs" / "demo"


@dataclass(frozen=True)
class OllamaProbe:
    port: int
    version: str | None  # None: nothing answers on this port
    models: frozenset[str]


@dataclass(frozen=True)
class OllamaChoice:
    port: int
    reuse: bool  # True: a suitable server already runs there


class DemoError(RuntimeError):
    """The demo cannot start; the message says why."""


def demo_settings() -> Settings:
    return load_settings(environ={**os.environ, "BNB_SETTINGS": OVERLAY})


def choose_ollama(probes: list[OllamaProbe], version: str, model: str) -> OllamaChoice:
    """Reuse a server that has the generator (the pinned version first, then any version: the
    demo warns about a mismatch); else the first free port. Ports with a server lacking the
    generator (e.g. the Ollama tray app) are skipped, never stopped."""
    for p in probes:
        if p.version == version and model in p.models:
            return OllamaChoice(p.port, reuse=True)
    for p in probes:
        if p.version is not None and model in p.models:
            return OllamaChoice(p.port, reuse=True)
    for p in probes:
        if p.version is None:
            return OllamaChoice(p.port, reuse=False)
    raise DemoError(
        "no usable Ollama port: "
        + ", ".join(f"{p.port} runs {p.version} without {model}" for p in probes)
        + ". Close the Ollama tray app and try again."
    )


def probe(port: int) -> OllamaProbe:
    base = f"http://{LOOPBACK}:{port}"
    try:
        version = httpx.get(f"{base}/api/version", timeout=3).json()["version"]
        tags = httpx.get(f"{base}/api/tags", timeout=5).json()["models"]
        return OllamaProbe(port, version, frozenset(m["name"] for m in tags))
    except (httpx.HTTPError, KeyError, ValueError):
        return OllamaProbe(port, None, frozenset())


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex((LOOPBACK, port)) == 0


def wait_until(check: Callable[[], bool], timeout_s: float, what: str) -> float:
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        if check():
            return time.monotonic() - start
        time.sleep(1)
    raise DemoError(f"{what} did not come up within {timeout_s:.0f} s (logs: {LOG_DIR})")


def http_ok(url: str) -> bool:
    try:
        return httpx.get(url, timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


def ollama_exe() -> str:
    found = shutil.which("ollama")
    default = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    if found:
        return found
    if default.exists():
        return str(default)
    raise DemoError("ollama.exe not found (install Ollama or add it to PATH)")


class Stack:
    """The processes this launcher started; stopped together on exit."""

    def __init__(self) -> None:
        self.procs: list[tuple[str, subprocess.Popen]] = []
        LOG_DIR.mkdir(parents=True, exist_ok=True)

    def start(self, name: str, argv: list[str], env: dict[str, str]) -> None:
        log = (LOG_DIR / f"{name}.log").open("w", encoding="utf-8")
        proc = subprocess.Popen(  # noqa: S603 - fixed argv: our own servers, never payload
            argv, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        self.procs.append((name, proc))

    def dead(self) -> list[str]:
        return [name for name, p in self.procs if p.poll() is not None]

    def stop(self) -> None:
        for name, proc in reversed(self.procs):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                print(f"stopped {name}")


def warm_up(host: str, settings: Settings) -> float:
    """Load the generator with the demo's GPU split and context, so requests reuse it."""
    model = settings.generation.generator_model
    start = time.monotonic()
    response = httpx.post(
        f"{host}/api/generate",
        json={
            "model": model,
            "prompt": "",
            "keep_alive": settings.ollama.keep_alive,
            "options": {
                "num_gpu": settings.ollama.num_gpu[model],
                "num_ctx": settings.ollama.num_ctx,
            },
        },
        timeout=900,
    )
    response.raise_for_status()
    return time.monotonic() - start


def run(models_dir: str, open_browser: bool) -> int:
    settings = demo_settings()
    model, pinned = settings.generation.generator_model, settings.ollama.server_version
    for port, what in ((API_PORT, "the API"), (UI_PORT, "the UI")):
        if port_in_use(port):
            raise DemoError(f"port {port} for {what} is busy: stop the old demo first")
    stack = Stack()
    try:
        choice = choose_ollama([probe(p) for p in OLLAMA_PORTS], pinned, model)
        host = f"http://{LOOPBACK}:{choice.port}"
        if choice.reuse:
            found = probe(choice.port)
            print(f"Ollama: reusing {host} ({found.version})")
        else:
            env = {**os.environ, "OLLAMA_HOST": f"{LOOPBACK}:{choice.port}",
                   "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_MODELS": models_dir}  # fmt: skip
            stack.start("ollama", [ollama_exe(), "serve"], env)
            wait_until(lambda: probe(choice.port).version is not None, 60, "Ollama")
            found = probe(choice.port)
            if model not in found.models:
                raise DemoError(
                    f"Ollama on {choice.port} has {sorted(found.models)}, not {model} "
                    "(is --models-dir right?)"
                )
            print(f"Ollama: started {host} ({found.version}, models from {models_dir})")
        if found.version != pinned:
            print(f"WARNING: Ollama is {found.version}, not the pinned {pinned} (it auto-updated). "
                  "Fine for the live demo, never for results; demo harness steps need "
                  "--allow-server-version (docs/DEMO.md).")  # fmt: skip
        print(f"warming up {model} (demo GPU split {settings.ollama.num_gpu[model]} layers) ...")
        print(f"  loaded in {warm_up(host, settings):.0f} s; stays loaded for "
              f"{settings.ollama.keep_alive} after the last question")  # fmt: skip

        py = sys.executable
        app_env = {**os.environ, "BNB_SETTINGS": OVERLAY, "BNB__OLLAMA__HOST": host}
        stack.start("api", [py, "-m", "uvicorn", "bnb.api.server:app", "--host", LOOPBACK,
                            "--port", str(API_PORT)], app_env)  # fmt: skip
        took = wait_until(lambda: http_ok(f"http://{LOOPBACK}:{API_PORT}/ui-config"), 300, "API")
        print(f"API: http://{LOOPBACK}:{API_PORT} ready in {took:.0f} s")
        stack.start("ui", [py, "-m", "streamlit", "run", "src/bnb/ui/chat_app.py",
                           "--server.port", str(UI_PORT)], app_env)  # fmt: skip
        url = f"http://{LOOPBACK}:{UI_PORT}"
        wait_until(lambda: http_ok(f"{url}/_stcore/health"), 120, "UI")
        print(f"\nDEMO READY: {url}")
        power = power_status()
        if power.get("ac") == "on battery":
            print(f"WARNING: on battery ({power.get('battery_percent')}%). Plug in the charger: "
                  "on battery the GPU throttles and answers can hit the 60 s limit.")  # fmt: skip
        if choice.port != 11434:
            print(f"For the harness steps in docs/DEMO.md, first run in that terminal:\n"
                  f'  $env:BNB__OLLAMA__HOST = "{host}"')  # fmt: skip
        if open_browser:
            webbrowser.open(url)
        print("Press Ctrl+C to stop the demo.")
        while not stack.dead():
            time.sleep(2)
        raise DemoError(f"{', '.join(stack.dead())} stopped unexpectedly (logs: {LOG_DIR})")
    except KeyboardInterrupt:
        print("\nstopping ...")
        return 0
    finally:
        stack.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models-dir", default=os.environ.get("OLLAMA_MODELS", DEFAULT_MODELS_DIR),
        help="Ollama model store with the pinned models",
    )  # fmt: skip
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args()
    try:
        return run(args.models_dir, not args.no_browser)
    except DemoError as exc:
        print(f"DEMO NOT STARTED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Engine contract for SmartModelProvider.

An engine knows how to turn a registry entry into a launch argv, how to tell
whether its server is up / busy / serving which model, and how to recognise
its own processes. Spawning, stopping (signals to the process group), VRAM
settle and the swap state machine are shared and live in ``tools.py``; an
engine only contributes argv, env and probes.

Engine config (``models.json`` -> ``engines.<id>``):
    {"bin": str, "host": str, "port": int, "env": {K: V}, "common_args": [str]}

Two lifecycles:
  process  one server process per model (llama.cpp, vLLM): SMP spawns it in
           its own scope and stops it by signal (tools.start_model/stop_server).
  daemon   a resident server that loads and unloads models on request (LM
           Studio, Ollama): the engine implements load()/unload()/loaded();
           SMP never signals it.
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

from .. import osproc
from ..i18n import t


# What an engine binary or nvidia-smi may inherit from the Hermes process. The
# host environment carries every provider API key; none of them is the engine's
# business. Anything else a model needs goes in the `env` of its engine or of
# the model itself (models.json), which is applied on top.
_ENV_KEEP = ("PATH", "HOME", "LANG", "LANGUAGE", "LD_LIBRARY_PATH", "TMPDIR", "USER", "LOGNAME",
             # the launch is wrapped in `systemd-run --user --scope`, which needs the user bus
             "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS",
             # WSL interop: a Windows engine CLI (lms.exe) needs these to start at all
             "WSL_INTEROP", "WSLENV", "WSL_DISTRO_NAME")
_ENV_KEEP_PREFIXES = ("LC_", "CUDA_", "GGML_")


def minimal_env(*overrides) -> dict:
    """Allow-listed copy of os.environ plus the given {name: value} overrides."""
    keep = _ENV_KEEP + (osproc.WIN_ENV_KEEP if osproc.IS_WIN else ())
    env = {k: v for k, v in os.environ.items()
           if k.upper() in keep or k.upper().startswith(_ENV_KEEP_PREFIXES)}
    if not osproc.IS_WIN:
        env.setdefault("LD_LIBRARY_PATH", "/usr/lib/wsl/lib")
    for src in overrides:
        if isinstance(src, dict):
            env.update({str(k): str(v) for k, v in src.items()})
    return env


class EngineUnavailable(RuntimeError):
    """The engine cannot launch models (not configured, or under construction)."""


def http_json(url: str, timeout: float = 2.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


proc_argv = osproc.proc_argv


class Engine:
    id = ""
    label = ""
    status = "stable"        # "stable" | "beta" | "wip" (shown as "under construction")
    managed = True           # SMP can start/stop/swap models on it
    lifecycle = "process"    # "process" | "daemon" (see the module docstring)
    file_based = True        # models are files on disk (gguf/mmproj); False: a key the engine resolves
    file_kind = "GGUF"       # what the model-file field holds, for messages
    model_exts: tuple[str, ...] = ()   # required model-file extensions (empty: any)
    mmproj = True            # takes a separate mmproj file (--mmproj); False: vision is in the model file
    managed_flags: tuple[str, ...] = ()  # model args SMP sets itself, dropped on save (beyond -m/--host/--port)
    default_port = 8080
    exe_names: tuple[str, ...] = ()
    note = ""

    # ------------------------------------------------------------ config
    def defaults(self) -> dict:
        return {"bin": "", "host": "127.0.0.1", "port": self.default_port, "env": {}, "common_args": []}

    def normalize(self, ecfg: Optional[dict]) -> dict:
        out = self.defaults()
        for k, v in (ecfg or {}).items():
            if v is not None:
                out[k] = v
        try:
            out["port"] = int(out.get("port") or self.default_port)
        except (TypeError, ValueError):
            out["port"] = self.default_port
        if not isinstance(out.get("env"), dict):
            out["env"] = {}
        if not isinstance(out.get("common_args"), list):
            out["common_args"] = []
        return out

    def endpoint(self, ecfg: dict) -> str:
        e = self.normalize(ecfg)
        return f"http://{e.get('host') or '127.0.0.1'}:{int(e['port'])}"

    def binary(self, ecfg: dict, entry: Optional[dict] = None) -> str:
        """Per-model override first, else the engine's. A directory resolves to
        the engine executable inside it (Launcher's per-model llama.cpp dir)."""
        raw = str((entry or {}).get("bin") or "").strip() or str(self.normalize(ecfg).get("bin") or "").strip()
        p = os.path.expanduser(raw)
        if p and os.path.isdir(p):
            for name in self.exe_names:
                for fname in osproc.exe_candidates(name):
                    cand = os.path.join(p, fname)
                    if os.path.isfile(cand):
                        return cand
        if p and osproc.IS_WIN and not os.path.isfile(p) and os.path.isfile(p + ".exe"):
            return p + ".exe"  # 'C:\\llama\\llama-server' names llama-server.exe
        return p

    def binary_ok(self, ecfg: dict, entry: Optional[dict] = None) -> bool:
        b = self.binary(ecfg, entry)
        return bool(b) and os.path.isfile(b) and os.access(b, os.X_OK)

    def env(self, ecfg: dict, entry: Optional[dict] = None) -> dict:
        env = minimal_env(self.normalize(ecfg).get("env") or {}, (entry or {}).get("env") or {})
        pin = (entry or {}).get("pin_gpu")
        if pin is not None:  # one physical GPU, numbered like nvidia-smi
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = str(int(pin))
        return env

    def version(self, ecfg: dict, entry: Optional[dict] = None) -> dict:
        b = self.binary(ecfg, entry)
        if not self.binary_ok(ecfg, entry):
            return {"ok": False, "error": t(f"binario no encontrado o no ejecutable: {b or '(vacío)'}",
                                            f"binary not found or not executable: {b or '(empty)'}")}
        try:
            r = subprocess.run([b, "--version"], capture_output=True, text=True, errors="replace",
                               timeout=15, env=self.env(ecfg, entry), **osproc.no_window())
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        text = f"{r.stdout}\n{r.stderr}".strip()
        line = next((ln.strip() for ln in text.splitlines() if "version" in ln.lower()),
                    text.splitlines()[0] if text else "")
        return {"ok": bool(line), "version": line, "bin": b}

    # ------------------------------------------------------------ launch
    def build_cmd(self, ecfg: dict, entry: dict, args: list[str]) -> list[str]:
        raise EngineUnavailable(t(f"{self.label}: motor en construcción",
                                  f"{self.label}: engine under construction"))

    def validate(self, ecfg: dict, entry: dict, args: list[str]) -> dict:
        return {"ok": False, "error": t(f"{self.label}: motor en construcción",
                                        f"{self.label}: engine under construction")}

    def catalog(self, ecfg: dict, entry: Optional[dict], cache_dir: Path) -> dict:
        return {"groups": [], "version": "", "help_available": False, "count": 0}

    def help_info(self, ecfg: dict, entry: Optional[dict], cache_dir: Path):
        return None

    def gpu_split(self, ecfg: dict, entry: dict, args: list[str],
                  gpus: list[int]) -> Optional[dict]:
        """{physical GPU index: fraction of the model's VRAM}, or None if unknown."""
        return None

    def start_floor(self, ecfg: dict, entry: dict, args: list[str], gpus: list[int],
                    cache_dir: Optional[Path] = None) -> Optional[dict]:
        """{physical GPU: GiB} that must be free on each card for the model to START,
        for an engine that then grows into whatever VRAM is free (so what it took on
        its last load says how much was free then, not what it needs). None: what the
        model takes once loaded is also what it needs to start."""
        return None

    def finalize_args(self, ecfg: dict, entry: dict, args: list[str]) -> list[str]:
        """Last pass over the launch args (pin to one GPU, engine-specific fixes)."""
        return self.pin_args(args) if entry.get("pin_gpu") is not None else list(args)

    def pin_args(self, args: list[str]) -> list[str]:
        """Launch args for a model pinned to ONE GPU (entry["pin_gpu"]): drop the
        flags that spread it over several. The device itself is picked in env()."""
        return list(args)

    # ------------------------------------------------------------ daemon lifecycle
    def load(self, ecfg: dict, entry: dict, args: list[str], timeout: float) -> dict:
        """daemon engines: load `entry` and wait until it serves. {ok, error?}"""
        raise EngineUnavailable(t(f"{self.label}: motor en construcción",
                                  f"{self.label}: engine under construction"))

    def unload(self, ecfg: dict, entry: Optional[dict] = None) -> dict:
        """daemon engines: unload `entry` (None: every model SMP may have loaded)."""
        return {"ok": True, "actions": []}

    def loaded(self, ecfg: dict) -> list[str]:
        """daemon engines: ids of the models loaded right now."""
        return []

    def known_model(self, ecfg: dict, entry: dict) -> Optional[bool]:
        """daemon engines: does the engine know this model key? None = unknown."""
        return None

    def fix_rows(self, rows: list[dict], info) -> tuple[list[dict], list[str]]:
        """Suggested fixes for a model's rows: (fixed rows, notes). llama.cpp's rules by default."""
        from ..llama_help import fix_rows
        return fix_rows(rows, info)

    def parse_import(self, text: str, prefer: str = "") -> Optional[dict]:
        """The editor's import of something other than a launch line (Basalt:
        its --config JSON): same keys as cmdline.parse_cmdline + name/notes, or
        None to read `text` as a launch line. ValueError: not importable."""
        return None

    def form(self) -> dict:
        """What the model editor shows for this engine. Missing keys: the UI's
        own wording (llama.cpp's). Localized strings, like `note`."""
        return {"mmproj": self.file_based and self.mmproj}

    def rows(self, args: list, info) -> list[dict]:
        from ..cmdline import args_to_rows
        return args_to_rows(args, info.takes_value if info is not None else None)

    # ------------------------------------------------------------ probes
    def probe(self, url: str, timeout: float = 1.5) -> dict:
        """OpenAI-compatible /v1/models (llama.cpp, vLLM, Ollama, LM Studio)."""
        u = url.rstrip("/") + "/v1/models"
        try:
            data = http_json(u, timeout)
            return {"up": True, "url": u, "models": [m.get("id", "") for m in data.get("data", [])][:50]}
        except Exception:  # noqa: BLE001
            return {"up": False, "url": u, "models": []}

    def ready(self, url: str) -> bool:
        return bool(self.probe(url, 3.0).get("up"))

    def in_flight(self, url: str) -> Optional[int]:
        return None

    def activity(self, url: str) -> Optional[float]:
        """A counter that grows while the engine works (tokens processed), or None."""
        return None

    def is_engine_process(self, pid: int, ecfg: dict) -> bool:
        names = {osproc.exe_base(n) for n in self.exe_names}
        b = osproc.exe_base(self.binary(ecfg))
        if b:
            names.add(b)
        argv = proc_argv(pid)
        if any(osproc.exe_base(a) in names for a in argv[:2]):
            return True
        exe = osproc.proc_exe(pid)
        return bool(exe) and osproc.exe_base(exe) in names

    def describe(self, ecfg: dict) -> dict:
        e = self.normalize(ecfg)
        return {"id": self.id, "label": self.label, "status": self.status, "managed": self.managed,
                "lifecycle": self.lifecycle, "file_based": self.file_based, "form": self.form(),
                "note": self.note_text(), "url": self.endpoint(e), **e}

    def note_text(self) -> str:
        """`note` may be a (es, en) pair."""
        n = self.note
        return t(*n) if isinstance(n, tuple) else n

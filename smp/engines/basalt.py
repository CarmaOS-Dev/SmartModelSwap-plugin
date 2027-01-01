"""Basalt (beta): local inference engine for NVIDIA Blackwell (sm_120).

One model per process, like llama.cpp: SMP spawns
    basalt serve <model.basalt> --host H --port P --alias <name> <common_args> <model args>
On Linux `bin/basalt serve` execs `python -m serve.server --engine-bin bin/basalt ...`,
which then starts the engine binary as a child; SMP stops the whole process group.

Registry entry: the `.basalt` file goes in `gguf` (the model-file field); the model
is served under its registry name (`--alias`), so /v1/models, Hermes and the swap
identity check all see the same id. `args` are Basalt flags (`--kv int8`,
`--max-running 4`, `--gpu 0,1 --gpu-mode peer`, ...). The flags SMP manages keep
their llama.cpp spelling in the registry and are rewritten at launch:
    -c / --ctx-size     -> --max-context
    --temp              -> --temperature
    --repeat-penalty    -> --repetition-penalty

Probes: /v1/models answers before the model loads, so readiness is /health's
`loaded` (and not `loading`); in-flight and activity come from
/metrics?format=prometheus (basalt_requests_running/_waiting, token counters).

GPUs: Basalt numbers cards as nvidia-smi does (`--gpu 0`, `0,1`, `all`), so a
pinned model gets `--gpu N` instead of CUDA_VISIBLE_DEVICES.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Optional

from .. import basalt_help, osproc
from ..i18n import t
from .base import Engine, http_json, minimal_env, proc_argv

# SMP-managed flags (llama.cpp spelling, see tools.PARAM_FLAGS / CTX_FLAGS) -> Basalt
_RENAME = {
    "-c": "--max-context", "--ctx-size": "--max-context",
    "--temp": "--temperature", "-temp": "--temperature",
    "-top_p": "--top-p", "-top_k": "--top-k", "-min_p": "--min-p",
    "-presence-penalty": "--presence-penalty", "-pp": "--presence-penalty",
    "--repeat-penalty": "--repetition-penalty", "-repeat-penalty": "--repetition-penalty",
}
_GPU_FLAGS = ("--gpu", "--gpu-mode", "--gpu-share")
_MANAGED = ("--host", "--port", "--alias", "--model", "--config", "--python")
# Flags that change what a start places on the cards: passed to `basalt --gpu-plan`, which is
# the ENGINE's parser (it refuses server flags such as `--vision dynamic`).
_PLAN_FLAGS = ("--gpu", "--gpu-mode", "--gpu-share", "--kv", "--kv-pool", "--kv-resident",
               "--max-context", "--max-running", "--prefill", "--drafter", "--spec",
               "--vram-reserve-mib", "--peer-reserve-mib", "--expert-cache")
_plan_cache: dict = {}


# `basalt serve` runs the Python server with --python, else <checkout>/.venv/bin/python,
# else `python3` from PATH. Spawned from the Hermes gateway, PATH starts with
# Hermes' own Python, which lacks the server's requirements: SMP picks one.
_SERVER_NEEDS = ("jinja2",)        # imported at start; Pillow/pypdf/psutil load on use
_PY_CANDIDATES = () if osproc.IS_WIN else ("/usr/bin/python3", "/usr/local/bin/python3")
_PY_NAMES = ("python", "python3") if osproc.IS_WIN else ("python3",)
# a venv's interpreter, relative to the venv
_VENV_PY = ("Scripts", "python.exe") if osproc.IS_WIN else ("bin", "python")
_VENV_PIP = os.path.join(*(("Scripts", "pip") if osproc.IS_WIN else ("bin", "pip")))
_py_cache: dict = {}


def _has_modules(python: str, mods: tuple[str, ...]) -> bool:
    key = (python, os.path.getmtime(python) if os.path.exists(python) else 0, mods)
    if key not in _py_cache:
        code = "import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in sys.argv[1:]) else 1)"
        try:
            _py_cache[key] = subprocess.run([python, "-I", "-c", code, *mods], capture_output=True,
                                            timeout=20, **osproc.no_window()).returncode == 0
        except (OSError, subprocess.SubprocessError):
            _py_cache[key] = False
    return _py_cache[key]


def _flag(args: list[str], name: str) -> Optional[str]:
    """Last value of `name` (`--x v` or `--x=v`) in args."""
    out = None
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            out = str(args[i + 1])
        elif a.startswith(name + "="):
            out = a.split("=", 1)[1]
    return out


def _keep_flags(args: list[str], names: tuple[str, ...]) -> list[str]:
    """Only the flags in names, each with its value (`--kv int8` or `--kv=int8`)."""
    out: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a.split("=", 1)[0] in names:
            if "=" in a or i + 1 >= len(args) or args[i + 1].startswith("--"):
                out.append(a)
                i += 1
            else:
                out += [a, args[i + 1]]
                i += 2
            continue
        i += 1
    return out


def _run_plan(binary: str, model: str, plan_args: list[str], env: Optional[dict]) -> Optional[dict]:
    """Run `basalt --gpu-plan` and reduce its memory section to the start floor per card.
    A flag this build does not know is dropped (with its value) and the plan retried."""
    import re  # noqa: PLC0415
    args = list(plan_args)
    for _attempt in range(4):
        try:
            r = subprocess.run([binary, "--gpu-plan", "--model", model, *args], capture_output=True,
                               text=True, errors="replace", timeout=90, env=env, **osproc.no_window())
        except (OSError, subprocess.SubprocessError):
            return None
        out = (r.stdout or "") + "\n" + (r.stderr or "")
        m = re.search(r"unknown argument: (\S+)", out)
        if r.returncode != 0 and m:
            bad = m.group(1)
            if bad in args:
                i = args.index(bad)
                if bad.startswith("--"):  # the flag and its value
                    drop = {i} | ({i + 1} if i + 1 < len(args) and not args[i + 1].startswith("--") else set())
                else:                     # a value the flag before it does not take
                    drop = {i} | ({i - 1} if i > 0 and args[i - 1].startswith("--") else set())
                args = [a for j, a in enumerate(args) if j not in drop]
                continue
            return None
        break
    else:
        return None
    line = next((ln for ln in reversed((r.stdout or "").splitlines()) if ln.strip().startswith("{")), "")
    try:
        data = json.loads(line)
    except ValueError:
        return None
    mem = data.get("memory") if isinstance(data, dict) else None
    if not isinstance(mem, dict) or data.get("error") or not mem.get("cards"):
        return None
    smi = {c.get("visible"): c.get("smi") for c in data.get("cards") or [] if isinstance(c, dict)}
    floor: dict = {}
    for c in mem["cards"]:
        try:
            used = int(c["used"])
            experts = int((c.get("experts") or {}).get("bytes") or 0)
        except (KeyError, TypeError, ValueError):
            return None
        gpu = smi.get(c.get("visible"), c.get("device"))
        if gpu is None:
            return None
        floor[str(int(gpu))] = round(max(0, used - experts) / 2**30, 3)
    return {"floor_gib": floor, "verdict": mem.get("verdict"), "args": args}


def _drop(args: list[str], names: tuple[str, ...]) -> list[str]:
    """args without the given value-taking flags (both spellings)."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a in names:
            skip = True
            continue
        if any(a.startswith(n + "=") for n in names):
            continue
        out.append(a)
    return out


class BasaltEngine(Engine):
    id = "basalt"
    label = "Basalt"
    status = "beta"
    managed = True
    lifecycle = "process"
    file_based = True
    file_kind = ".basalt"
    model_exts = (".basalt",)
    mmproj = False          # vision comes from the .basalt file (--vision)
    managed_flags = ("--alias", "--config", "--python")
    default_port = 8090  # SMP always passes --port; 8080 is llama.cpp's
    exe_names = ("basalt", "basalt.exe")
    note = ("Beta: SMP lanza `basalt serve <modelo.basalt>` (un proceso por modelo, solo GPUs "
            "Blackwell). -c/--temp/--repeat-penalty se traducen a los flags de Basalt.",
            "Beta: SMP runs `basalt serve <model.basalt>` (one process per model, Blackwell GPUs "
            "only). -c/--temp/--repeat-penalty are translated to Basalt's flags.")

    # ------------------------------------------------------------ config
    def defaults(self) -> dict:
        return {"bin": os.path.expanduser("~/basalt/bin/basalt"), "host": "127.0.0.1",
                "port": self.default_port, "env": {}, "common_args": []}

    def binary(self, ecfg: dict, entry: Optional[dict] = None) -> str:
        b = super().binary(ecfg, entry)
        if b and os.path.isfile(b):
            return b
        # a checkout's `bin/` holds basalt next to basalt-bench/-probe/-vision
        if b and os.path.isdir(os.path.join(b, "bin")):
            cand = os.path.join(b, "bin", "basalt")
            if os.path.isfile(cand):
                return cand
        return b or shutil.which("basalt") or ""

    def server_python(self, ecfg: dict, entry: Optional[dict] = None) -> tuple[str, str]:
        """(the Python that runs Basalt's server, error). The engine config's
        `python`, else the checkout's .venv, else the first python3 that has
        the server's requirements."""
        e = self.normalize(ecfg)
        own = os.path.expanduser(str(e.get("python") or "").strip())
        if own:
            if not (os.path.isfile(own) and os.access(own, os.X_OK)):
                return "", t(f"el python del motor no existe: {own}", f"the engine's python does not exist: {own}")
            if not _has_modules(own, _SERVER_NEEDS):
                return own, t(f"a {own} le faltan las dependencias del servidor de Basalt ({', '.join(_SERVER_NEEDS)}): "
                              "pip install -r requirements.txt", f"{own} lacks Basalt's server requirements "
                              f"({', '.join(_SERVER_NEEDS)}): pip install -r requirements.txt")
            return own, ""
        b = self.binary(ecfg, entry)
        root = os.path.dirname(os.path.dirname(os.path.realpath(b))) if b else ""
        venv = os.path.join(root, ".venv", *_VENV_PY) if root else ""
        if venv and os.path.isfile(venv):
            return venv, ""
        seen = []
        for c in list(_PY_CANDIDATES) + [shutil.which(n) or "" for n in _PY_NAMES]:
            if c and c not in seen and os.path.isfile(c):
                seen.append(c)
                if _has_modules(c, _SERVER_NEEDS):
                    return c, ""
        where = os.path.join(root or "~/basalt", ".venv")
        return "", t(f"ningún Python tiene las dependencias del servidor de Basalt ({', '.join(_SERVER_NEEDS)}); "
                     f"crea {where}: {_PY_NAMES[0]} -m venv {where} && "
                     f"{os.path.join(where, _VENV_PIP)} install -r requirements.txt",
                     f"no Python has Basalt's server requirements ({', '.join(_SERVER_NEEDS)}); create {where}: "
                     f"{_PY_NAMES[0]} -m venv {where} && {os.path.join(where, _VENV_PIP)} install -r requirements.txt")

    def env(self, ecfg: dict, entry: Optional[dict] = None) -> dict:
        # no CUDA_VISIBLE_DEVICES for a pin: finalize_args() passes --gpu N instead
        return minimal_env(self.normalize(ecfg).get("env") or {}, (entry or {}).get("env") or {})

    def form(self) -> dict:
        return {
            "mmproj": False,
            "file_label": t("Modelo (.basalt)", "Model (.basalt)"),
            "file_placeholder": t("~/basalt/models/<modelo>.basalt", "~/basalt/models/<model>.basalt"),
            "bin_placeholder": t("vacío = el del motor (bin/basalt o la carpeta del checkout)",
                                 "empty = the engine's (bin/basalt or the checkout folder)"),
            "env_placeholder": "CUDA_DEVICE_ORDER=PCI_BUS_ID",
            "import_placeholder": t("basalt serve ~/basalt/models/<modelo>.basalt", "basalt serve ~/basalt/models/<model>.basalt")
                                  + " --kv int8 --max-context 65536 --gpu 0,1 --gpu-mode peer\n"
                                  + t("… o pega un basalt_config.json (v2): {\"version\": 2, \"models\": [...], \"engine\": {...}}",
                                      "… or paste a basalt_config.json (v2): {\"version\": 2, \"models\": [...], \"engine\": {...}}"),
            "ctx_hint": t("El contexto (--max-context, o -c) es compartido: al guardar se aplica a todos los modelos "
                          "de Basalt, porque Hermes usa un único contexto para el modelo activo.",
                          "The context (--max-context, or -c) is shared: saving applies it to every Basalt model, "
                          "because Hermes uses a single context for the active model."),
            "hint": t("SMP lanza `basalt serve <.basalt> --host --port --alias <nombre>`. La visión viene del propio "
                      ".basalt (--vision dynamic|cpu|GPU), sin mmproj. -c, --temp y --repeat-penalty se traducen a "
                      "--max-context, --temperature y --repetition-penalty.",
                      "SMP runs `basalt serve <.basalt> --host --port --alias <name>`. Vision comes from the "
                      ".basalt file itself (--vision dynamic|cpu|GPU), no mmproj. -c, --temp and --repeat-penalty "
                      "are translated to --max-context, --temperature and --repetition-penalty."),
            # `basalt serve` has no parse-only mode: the preview's check is static
            "static_validate": True,
        }

    # ------------------------------------------------------------ editor
    def help_info(self, ecfg: dict, entry: Optional[dict], cache_dir: Path):
        return basalt_help.get_help(self.binary(ecfg, entry), self.env(ecfg, entry), cache_dir, _RENAME)

    def catalog(self, ecfg: dict, entry: Optional[dict], cache_dir: Path) -> dict:
        return basalt_help.catalog(self.help_info(ecfg, entry, cache_dir))

    def fix_rows(self, rows: list[dict], info) -> tuple[list[dict], list[str]]:
        return basalt_help.fix_rows(rows, info)

    def parse_import(self, text: str, prefer: str = "") -> Optional[dict]:
        return basalt_help.parse_config(text, prefer) if basalt_help.looks_like_config(text) else None

    # ------------------------------------------------------------ launch
    def _endpoint_args(self, ecfg: dict, entry: dict) -> list[str]:
        e = self.normalize(ecfg)
        out = ["--host", str(e.get("host") or "127.0.0.1"), "--port", str(int(e["port"]))]
        if entry.get("name"):
            out += ["--alias", str(entry["name"])]
        return out

    def build_cmd(self, ecfg: dict, entry: dict, args: list[str]) -> list[str]:
        """``args`` = common_args + model args (+ preset), already finalized."""
        py, _err = self.server_python(ecfg, entry)
        return ([self.binary(ecfg, entry), "serve", str(entry.get("gguf") or "")]
                + (["--python", py] if py else [])
                + self._endpoint_args(ecfg, entry) + [str(a) for a in args])

    def finalize_args(self, ecfg: dict, entry: dict, args: list[str]) -> list[str]:
        out = [_RENAME.get(str(a), str(a)) for a in _drop([str(a) for a in args], _MANAGED)]
        # --ctx-size=N style
        out = [next((_RENAME[k] + "=" + a.split("=", 1)[1] for k in _RENAME
                     if k.startswith("--") and a.startswith(k + "=")), a) for a in out]
        pin = entry.get("pin_gpu")
        if pin is not None:
            out = _drop(out, _GPU_FLAGS) + ["--gpu", str(int(pin))]
        return out

    def gpu_split(self, ecfg: dict, entry: dict, args: list[str],
                  gpus: list[int]) -> Optional[dict]:
        """Basalt fills the cards it is given (the expert cache takes the free
        VRAM), so the need goes to the cards named by --gpu, by --gpu-share."""
        gpu = (_flag(args, "--gpu") or "0").strip().lower()
        if gpu == "all":
            cards = list(gpus)
        else:
            try:
                cards = [int(x) for x in gpu.split(",") if x.strip() != ""]
            except ValueError:
                return None
        if gpus:
            cards = [c for c in cards if c in gpus]
        if not cards:
            return None
        weights = [1.0] * len(cards)
        share = _flag(args, "--gpu-share")
        if share and len(cards) > 1:
            try:
                w = [float(x) for x in share.split(",") if x.strip() != ""]
                if len(w) == len(cards) and sum(w) > 0:
                    weights = w
            except ValueError:
                pass
        tot = sum(weights)
        return {c: w / tot for c, w in zip(cards, weights) if w > 0}

    def start_floor(self, ecfg: dict, entry: dict, args: list[str], gpus: list[int],
                    cache_dir: Optional[Path] = None) -> Optional[dict]:
        """With `--expert-cache auto` (the default) the expert cache takes the VRAM left
        after the weights, the KV and the reserve, and whatever does not fit stays in RAM.
        What a load took is then what was free at the time, not a need. Basalt's own
        dry run (`--gpu-plan`, sized by the start's code) gives the rest per card: the
        floor a start needs. None when the plan is not available (old build, model not
        covered, fixed --expert-cache): the measured need applies."""
        cache = (_flag(args, "--expert-cache") or "auto").strip().lower()
        if cache != "auto":
            return None
        plan = self.gpu_plan(ecfg, entry, args, cache_dir)
        if not plan:
            return None
        floor = plan.get("floor_gib") or {}
        out = {int(g): float(v) for g, v in floor.items() if not gpus or int(g) in gpus}
        return out or None

    def gpu_plan(self, ecfg: dict, entry: dict, args: list[str],
                 cache_dir: Optional[Path] = None) -> Optional[dict]:
        """{"floor_gib": {smi GPU: GiB}, "verdict": ...} from `basalt --gpu-plan`, or None.
        The floor (weights, KV, workspace, runtime, vision, reserve: all but the expert
        cache) does not depend on the free VRAM, so it is cached per build, pack and flags."""
        binary = self.binary(ecfg, entry)
        model = str(entry.get("gguf") or "")
        if not binary or not os.path.isfile(binary) or not model or not os.path.exists(model):
            return None
        plan_args = _keep_flags([str(a) for a in args], _PLAN_FLAGS)
        try:
            key = json.dumps([os.path.realpath(binary), os.path.getmtime(binary), model,
                              os.path.getmtime(model), plan_args])
        except OSError:
            return None
        if key in _plan_cache:
            return _plan_cache[key]
        path = None
        if cache_dir is not None:
            import hashlib  # noqa: PLC0415
            path = Path(cache_dir) / f"basalt-plan-{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("key") == key:
                    _plan_cache[key] = data["plan"]
                    return data["plan"]
            except Exception:  # noqa: BLE001 - no cache yet / corrupt: plan again
                pass
        plan = _run_plan(binary, model, plan_args, self.env(ecfg, entry))
        if plan is None:
            return None
        _plan_cache[key] = plan
        if path is not None:
            try:
                tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps({"key": key, "plan": plan}), encoding="utf-8")
                osproc.replace(tmp, path)
            except OSError:
                pass
        return plan

    def validate(self, ecfg: dict, entry: dict, args: list[str]) -> dict:
        """Static checks only: `basalt serve` has no parse-and-exit mode, and a
        real start loads the model."""
        cmd = self.build_cmd(ecfg, entry, args)
        if not self.binary_ok(ecfg, entry):
            return {"ok": False, "error": t(f"binario no encontrado: {cmd[0] or '(vacío)'}",
                                            f"binary not found: {cmd[0] or '(empty)'}"), "cmd": cmd}
        py, py_err = self.server_python(ecfg, entry)
        if py_err:
            return {"ok": False, "error": py_err, "cmd": cmd}
        model = str(entry.get("gguf") or "")
        if not model.endswith(".basalt"):
            return {"ok": False, "error": t(f"Basalt necesita un fichero .basalt: {model or '(vacío)'}",
                                            f"Basalt needs a .basalt file: {model or '(empty)'}"), "cmd": cmd}
        for i, a in enumerate(args):
            if a == "--vision" and (i + 1 == len(args) or str(args[i + 1]).startswith("-")):
                return {"ok": False, "error": t("--vision necesita un modo: dynamic, cpu, off o un número de GPU",
                                                "--vision needs a mode: dynamic, cpu, off or a GPU number"), "cmd": cmd}
        gpu = _flag(args, "--gpu")
        if "--peer-exclusive" in args:   # the engine refuses it otherwise (qwen4exp cli/options.cpp)
            cards = [c for c in (gpu or "").split(",") if c.strip()] if gpu and gpu.strip().lower() != "all" else None
            if (_flag(args, "--gpu-mode") or "").strip().lower() != "peer" or (cards is not None and len(cards) != 2):
                return {"ok": False, "error": t("--peer-exclusive necesita --gpu-mode peer con dos tarjetas (--gpu 0,1)",
                                                "--peer-exclusive needs --gpu-mode peer with two cards (--gpu 0,1)"),
                        "cmd": cmd}
        if "--lazy" in args:
            return {"ok": False, "error": t("--lazy no sirve con SMP: el modelo no carga hasta la primera petición y "
                                            "SMP espera a que /health diga loaded",
                                            "--lazy does not work under SMP: the model loads on the first request "
                                            "and SMP waits for /health to say loaded"), "cmd": cmd}
        multi = gpu is not None and (gpu.strip().lower() == "all" or "," in gpu)
        if multi and not _flag(args, "--gpu-mode"):
            return {"ok": False, "error": t("--gpu con varias tarjetas necesita --gpu-mode (peer|split|tensor|pool)",
                                            "--gpu with several cards needs --gpu-mode (peer|split|tensor|pool)"),
                    "cmd": cmd}
        return {"ok": True, "cmd": cmd}

    # ------------------------------------------------------------ probes
    def ready(self, url: str) -> bool:
        try:
            h = http_json(url.rstrip("/") + "/health", 3.0)
        except Exception:  # noqa: BLE001  (503 while registering)
            return False
        return bool(h.get("loaded")) and not h.get("loading")

    def _prom(self, url: str) -> Optional[dict]:
        req = urllib.request.Request(url.rstrip("/") + "/metrics?format=prometheus",
                                     headers={"Accept": "text/plain"})
        try:
            with urllib.request.urlopen(req, timeout=3) as r:
                text = r.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            return None
        out: dict[str, float] = {}
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            name = line.split("{", 1)[0].split(" ", 1)[0]
            try:
                out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[-1])
            except ValueError:
                continue
        return out

    def in_flight(self, url: str) -> Optional[int]:
        m = self._prom(url)
        if m is None or "basalt_requests_running" not in m:
            return None
        return int(m["basalt_requests_running"] + m.get("basalt_requests_waiting", 0.0))

    def activity(self, url: str) -> Optional[float]:
        """Token counters: basalt_engine_decode_tokens_total moves on every
        decode window; the request totals move when a request ends."""
        m = self._prom(url)
        if not m:
            return None
        keys = ("basalt_prompt_tokens_total", "basalt_generation_tokens_total",
                "basalt_engine_decode_tokens_total")
        if not any(k in m for k in keys):
            return None
        return sum(m.get(k, 0.0) for k in keys)

    def is_engine_process(self, pid: int, ecfg: dict) -> bool:
        if super().is_engine_process(pid, ecfg):
            return True
        # `basalt serve` on Linux execs `python -m serve.server --engine-bin .../basalt`
        argv = proc_argv(pid)
        return "serve.server" in argv[1:4] and "--engine-bin" in argv

"""pre_tool_call guard: keep the agent from managing the LLM behind SMP's back.

SmartModelProvider owns the engine port. The agent (and scripts it writes)
used to stop the brain with `systemctl --user stop llama-server` / `pkill`
and bring it back with the old unit — which leaves SMP with an "external"
server, races the runner and, on failure, no brain at all. This hook vetoes
those commands (the veto message becomes the tool result, so the agent learns
the right path), launches of ComfyUI while a model holds the GPU (unless they
go through gpu_job.sh or carry SMS_ALLOW_GPU=1), and blocking `hermes sms`
commands run in the foreground: a terminal timeout kills the command, and
they can outlive any foreground timeout (swap --wait, restore --wait, wait,
after-job, stop --graceful).

gpu_job.sh itself must be the whole terminal command (no `&`, `&&`, `;`, `|`
after it: what follows runs outside the job), run in the background with a
completion notice, by the main agent (never a subagent, never from code).
The code tools (execute_code, browser_exec) run local Python and are checked
too.

Read-only commands (status, journalctl, grep, ps, cat …) are never blocked.
Shell scripts run by the command are scanned too (comment lines ignored).
"""
from __future__ import annotations

import os
import re
import shlex
import sys
import time
from pathlib import Path

_WIN = sys.platform == "win32"
_GPU_JOB = ("gpu_job.sh", "gpu_job.py")   # the bash wrapper and its Python port (win32)

def skill_hint(tools) -> str:
    return ("Use sms_swap / sms_restore (as the LAST tool call of the turn), or for GPU work "
            f"`{tools.gpu_job_command()} auto -- <job>` in the background with notify=true "
            f"(frees VRAM through SMP and always leaves a model serving). Rules: {tools.SKILL_REF}.")


# `hermes sms` subcommands that block until a swap ends (minutes, up to the
# swap budget): never in a foreground terminal.
_SMS_BLOCKING = "hermes sms swap/restore --wait, wait, after-job, stop --graceful"

_SEG_SPLIT = re.compile(r"\|\||&&|[;|&\n]")
_WRAPPERS = {"sudo", "nohup", "exec", "setsid", "env", "time", "command", "stdbuf", "nice", "ionice",
             "if", "then", "elif", "else", "while", "until", "do", "!"}
_SYSTEMCTL_VERBS = {"start", "stop", "restart", "try-restart", "reload-or-restart", "kill",
                    "enable", "reenable", "unmask", "link"}
_SHELLS = {"bash", "sh", "zsh", "dash"}
_WIN_SHELLS = {"cmd": ("/c", "/k"), "powershell": ("-c", "-command"), "pwsh": ("-c", "-command")}
_KILLERS = {"pkill", "killall", "taskkill", "stop-process"}
_SCRIPT_MAX = 256 * 1024

# Loose patterns for code that is not shell (execute_code) and for kill pipelines.
_RX_SYSTEMCTL = re.compile(r"systemctl\b[^\n]*\b(?:start|stop|restart|kill|enable|reenable)\b[^\n]*llama-server")
_RX_PKILL = re.compile(r"\b(?:pkill|killall|taskkill|Stop-Process)\b[^\n]*llama", re.I)
_RX_KILL_PGREP = re.compile(r"(?:\bkill\b[^\n]*(?:\$\(|`)\s*pgrep[^\n]*llama)|(?:pgrep[^\n|]*llama[^\n]*\|\s*xargs\b[^\n]*\bkill\b)")
_RX_LAUNCH = re.compile(r"llama-server(?:\.exe)?['\"]?\s*(?:,\s*['\"])?\s*(?:-m|--model|-hf|--hf-repo)\b")
_RX_COMFY_FLAGS = re.compile(r"main\.py\b[^\n]*(?:--port\s*['\"]?8188|--listen)")
_RX_COMFY = re.compile(_RX_COMFY_FLAGS.pattern + r"|ComfyUI[^\n]*main\.py")
_RX_SMS_BLOCKING = re.compile(r"hermes\s+sms\s+(?:(?:swap|restore)\b[^\n]*--wait\b|wait\b|after-job\b"
                              r"|stop\b[^\n]*--graceful\b)")
# Code tools (execute_code, browser_exec) run local Python: these start a process.
_RX_SPAWN = re.compile(r"\b(?:subprocess|Popen|os\.system|os\.popen|os\.exec\w*|os\.spawn\w*|"
                       r"create_subprocess_\w+|pty\.spawn)\b")
_CODE_TOOLS = ("execute_code", "browser_exec")
# gpu_job named with its mode right after it: `bash gpu_job.sh auto -- …`, `["bash", ".../gpu_job.sh", "auto", …]`
_RX_GPU_JOB_RUN = re.compile(r"gpu_job\.(?:sh|py)\b['\"]?\s*,?\s*['\"]?(?:auto|none|nano|multi|keep|--)(?![\w-])")
_RX_PY_MAIN = re.compile(r"(?:python[0-9.]*w?(?:\.exe)?\b|sys\.executable)[^\n]*\bmain\.py\b", re.I)
# Shell control operators that end the gpu_job command: whatever follows runs outside the job.
_CTRL_OPS = {"&", "&&", "||", ";", "|", "|&", ";;", ";&", ";;&"}


def _base(word: str) -> str:
    """Program name of a word: basename; on win32 also lower-case without .exe."""
    b = os.path.basename(word)
    if _WIN:
        b = b.lower()
        b = b[:-4] if b.endswith(".exe") else b
    return b


def _words(segment: str) -> list[str]:
    if _WIN:  # C:\path\x.exe: backslashes are separators here, not shell escapes
        segment = segment.replace("\\", "/")
    try:
        return shlex.split(segment, comments=True)
    except ValueError:
        return segment.split()


def _program(words: list[str]) -> tuple[str, list[str]]:
    """Skip VAR=value assignments and wrappers (sudo, nohup, timeout 10 …)."""
    i = 0
    while i < len(words):
        w = words[i]
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", w):
            i += 1
            continue
        base = _base(w)
        if base in _WRAPPERS:
            i += 1
            continue
        if base == "timeout":
            i += 1
            while i < len(words) and (words[i].startswith("-") or re.match(r"^\d+[smhd]?$", words[i])):
                i += 1
            continue
        return base, words[i + 1:]
    return "", []


def _sms_blocking(prog: str, args: list[str]) -> str | None:
    """`hermes sms <sub>` that blocks until a swap ends, else None."""
    if prog != "hermes" or len(args) < 2 or args[0] != "sms":
        return None
    sub, rest = args[1], args[2:]
    if sub in ("swap", "restore") and "--wait" in rest and "--dry-run" not in rest:
        return f"hermes sms {sub} --wait"
    if sub in ("wait", "after-job"):
        return f"hermes sms {sub}"
    if sub == "stop" and "--graceful" in rest:
        return "hermes sms stop --graceful"
    return None


def _lms_manual(prog: str, args: list[str]) -> str | None:
    """`lms load|unload` by hand (LM Studio's CLI); estimates are read-only."""
    if prog not in ("lms", "lms.exe") or not args or args[0] not in ("load", "unload"):
        return None
    if "--estimate-only" in args:
        return None
    return f"`lms {args[0]}` by hand: SmartModelProvider loads and unloads LM Studio models"


def _shell_findings(text: str, cwd: str | None = None) -> tuple[list[str], list[str], bool, list[str]]:
    """(llm_violations, scripts_to_scan, launches_comfy, blocking_sms) for one
    shell command text. Follows `cd` so relative script paths resolve (scripts
    come back absolute when possible). LM Studio hand loads come back in
    blocking_sms prefixed with "lms:" (they only matter when it is the active engine)."""
    bad: list[str] = []
    scripts: list[str] = []
    comfy = False
    blocking: list[str] = []

    def resolve(path: str) -> str:
        path = os.path.expanduser(path)
        return path if os.path.isabs(path) or not cwd else os.path.join(cwd, path)
    for line in text.splitlines():
        if line.strip().startswith("#"):
            continue
        for seg in _SEG_SPLIT.split(line):
            seg = seg.strip().lstrip("({").strip()
            if not seg:
                continue
            prog, args = _program(_words(seg))
            if not prog:
                continue
            joined = " ".join(args)
            blk = _sms_blocking(prog, args)
            if blk:
                blocking.append(blk)
            lms = _lms_manual(prog, args)
            if lms:
                blocking.append("lms:" + lms)
            if prog == "cd":
                cwd = resolve(args[0]) if args else os.path.expanduser("~")
                continue
            if prog == "systemctl":
                verbs = {a for a in args if not a.startswith("-")}
                if verbs & _SYSTEMCTL_VERBS and "llama-server" in joined:
                    bad.append(f"`systemctl {joined}`: the old llama-server unit is retired")
            elif prog.lower() in _KILLERS and "llama" in joined.lower():
                bad.append(f"`{prog} {joined}`: killing the engine behind SMP")
            elif prog == "llama-server" or prog.endswith("/llama-server"):
                if not ({"--version", "--help", "-h", "--list-devices"} & set(args)):
                    bad.append("launching llama-server by hand: SMP owns the engine port")
            elif prog == "llama-server.sh" or (prog in _SHELLS and args and os.path.basename(args[0]) == "llama-server.sh"):
                bad.append("running ~/llama-server.sh: the old launcher is retired")
            inner = None
            if prog in _SHELLS and len(args) >= 2 and args[0] in ("-c", "-lc", "-lic", "-ic"):
                inner = args[1]
            elif prog.lower() in _WIN_SHELLS and len(args) >= 2 and args[0].lower() in _WIN_SHELLS[prog.lower()]:
                inner = " ".join(args[1:])
            if inner is not None:
                b2, s2, c2, k2 = _shell_findings(inner, cwd)
                bad += b2
                scripts += s2
                comfy |= c2
                blocking += k2
            elif prog in _SHELLS and args and not args[0].startswith("-"):
                scripts.append(resolve(args[0]))
            elif prog.endswith(".sh"):
                first = next((w for w in _words(seg) if w.endswith(".sh")), prog)
                scripts.append(resolve(first))
            if re.search(r"(^|/)python[0-9.]*w?$", prog) or prog == "py":
                if "main.py" in args:
                    comfy = True
                script = next((a for a in args if not a.startswith("-")), "")
                if os.path.basename(script) == "gpu_job.py":
                    scripts.append(resolve(script))
            elif prog == "gpu_job.py":  # run through the .py file association
                first = next((w for w in _words(seg) if os.path.basename(w) == "gpu_job.py"), prog)
                scripts.append(resolve(first))
        if _RX_KILL_PGREP.search(line):
            bad.append("`kill` on pgrep'd llama-server PIDs: killing the engine behind SMP")
        if _RX_COMFY.search(line):
            comfy = True
    return bad, scripts, comfy, blocking


def _runs_gpu_job_words(words: list[str]) -> bool:
    """One simple command (words, no operators) that executes gpu_job.sh / gpu_job.py."""
    prog, args = _program([w for w in words if w not in ("(", ")", "{", "}")])
    if prog in _GPU_JOB:
        return True
    if prog in _SHELLS or re.search(r"(^|/)python[0-9.]*w?$", prog) or prog == "py":
        script = next((a for a in args if not a.startswith("-")), "")
        return _base(script) in _GPU_JOB
    return False


def appended_to_gpu_job(text: str) -> list[str]:
    """Control operators after the command that runs gpu_job (`&`, `&&`, `;`, `|` …).

    `gpu_job.sh auto -- cd ~/ComfyUI && python main.py` runs ONLY `cd` inside the job: the
    shell splits at `&&`, so ComfyUI starts after the job ended, with the GPU given back.
    A trailing `&` detaches the job from the terminal tool, which then reports it finished
    at once (the completion notice fires before the job ran) and closes its output.
    Operators inside quotes (`bash -c '… && …'`) belong to the job and do not count.
    A `;` / `&&` with nothing after it is harmless; `&` never is."""
    if _WIN:
        text = text.replace("\\", "/")
    tokens: list[str] = []
    for line in text.replace("\\\n", " ").splitlines():
        if line.strip().startswith("#"):
            continue
        try:
            lex = shlex.shlex(line, posix=True, punctuation_chars=True)
            tokens += list(lex) + [";"]
        except ValueError:
            return []
    segs: list[list[str]] = [[]]
    ops: list[str] = []
    for tk in tokens:
        if tk in _CTRL_OPS:
            ops.append(tk)
            segs.append([])
        else:
            segs[-1].append(tk)
    for i, seg in enumerate(segs):
        if not _runs_gpu_job_words(seg):
            continue
        bad: list[str] = []
        for j in range(i, len(ops)):
            op = ops[j]
            if op == "&" or any(segs[k] for k in range(j + 1, len(segs))):
                bad.append(op)
        return list(dict.fromkeys(bad))
    return []


def in_subagent() -> bool:
    """Running for a delegate_task child (subagent)? Its background processes are killed when
    it finishes and their completion notice never reaches the parent. False when unknown."""
    try:
        from agent import delegation_context as dc  # Hermes; absent in tests and old builds
    except Exception:  # noqa: BLE001
        return bool(os.environ.get("HERMES_DELEGATED_CHILD_CONTEXT"))
    for name in ("is_delegated_child_process_context", "is_delegated_child_context"):
        fn = getattr(dc, name, None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:  # noqa: BLE001
                return False
    return False


def _scan_script(path: str, cwd: str | None) -> str | None:
    p = Path(os.path.expanduser(path))
    if not p.is_absolute():
        if not cwd:
            return None
        p = Path(cwd) / p
    try:
        if p.is_file() and p.stat().st_size <= _SCRIPT_MAX:
            return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return None


def inspect(tool_name: str, args: dict) -> dict:
    """{'violations': [...], 'comfy': bool, 'gpu_job': bool, 'runs_gpu_job': bool,
    'allow_gpu': bool, 'sms_blocking': [...], 'appended': [...]}

    gpu_job / runs_gpu_job: the command EXECUTES gpu_job.sh (reading it with
    cat/head, or naming it in an echo, does not count). From a code tool it
    counts when the code also starts a process.
    sms_blocking: `hermes sms` commands that block until a swap ends.
    appended: control operators after the gpu_job command (terminal only)."""
    out = {"violations": [], "comfy": False, "gpu_job": False, "runs_gpu_job": False,
           "allow_gpu": False, "sms_blocking": [], "appended": []}
    if tool_name == "terminal":
        text = str(args.get("command") or "")
        cwd = args.get("workdir") or args.get("cwd")
        out["allow_gpu"] = bool(re.search(r"(^|[\s;&|(])SMS_ALLOW_GPU=1\b", text))
        bad, scripts, comfy, blocking = _shell_findings(text, cwd)
        out["runs_gpu_job"] = out["gpu_job"] = any(os.path.basename(s) in _GPU_JOB for s in scripts)
        if out["runs_gpu_job"]:
            out["appended"] = appended_to_gpu_job(text)
        out["violations"] += bad
        out["comfy"] |= comfy
        out["sms_blocking"] += blocking
        seen = set()
        for sc in scripts[:6]:
            if sc in seen or os.path.basename(sc) in _GPU_JOB:
                continue
            seen.add(sc)
            body = _scan_script(sc, cwd)
            if body is None:
                continue
            b2, _s2, c2, k2 = _shell_findings(body)
            out["violations"] += [f"{v} (in {sc})" for v in b2]
            out["comfy"] |= c2
            out["sms_blocking"] += [f"{k} (in {sc})" for k in k2]
            out["allow_gpu"] |= "SMS_ALLOW_GPU=1" in body
    elif tool_name in _CODE_TOOLS:
        code = str(args.get("code") or "")
        for rx, why in ((_RX_SYSTEMCTL, "systemctl on the retired llama-server unit"),
                        (_RX_PKILL, "pkill/killall on the engine"),
                        (_RX_KILL_PGREP, "kill on pgrep'd llama-server PIDs"),
                        (_RX_LAUNCH, "launching llama-server by hand")):
            if rx.search(code):
                out["violations"].append(f"{why} (in execute_code)")
        # comment lines say what the code is about, not what it runs
        code = "\n".join(ln for ln in code.splitlines() if not ln.lstrip().startswith("#"))
        spawns = bool(_RX_SPAWN.search(code))
        # A launch starts a process (reading main.py with open(), or `find … -name main.py`,
        # is not one). Catch also `Popen(["python", "CoMAs/main.py"], cwd="/mnt/a/ComfyUI")`:
        # the interpreter and main.py on one line, the ComfyUI folder on another.
        # (`ComfyUI … main.py` alone also matches a print() or a path being read: not here.)
        out["comfy"] = spawns and (bool(_RX_COMFY_FLAGS.search(code)) or (
            _RX_PY_MAIN.search(code) is not None and re.search(r"comfy", code, re.I) is not None))
        # Reading gpu_job.sh, or grepping for its logs, is not running it; neither exempts a
        # ComfyUI launch.
        out["runs_gpu_job"] = out["gpu_job"] = spawns and _RX_GPU_JOB_RUN.search(code) is not None
        out["allow_gpu"] = "SMS_ALLOW_GPU=1" in code
        m = _RX_SMS_BLOCKING.search(code)
        if m:
            out["sms_blocking"].append(m.group(0).strip()[:60])
    return out


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return v is True or (isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0)


def notifies(args: dict) -> bool:
    """Will Hermes tell the agent when this background terminal command ends?
    `notify=true` (or the older `notify_on_complete=true`) and `heartbeat=N` do.
    `notify=[patterns]` does not: it only fires on matching output lines."""
    if _truthy(args.get("notify")) or _truthy(args.get("notify_on_complete")):
        return True
    try:
        return int(args.get("heartbeat") or 0) > 0
    except (TypeError, ValueError):
        return False


def _audit(cache_dir: Path, msg: str) -> None:
    try:
        with open(cache_dir / "guard.log", "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    except OSError:
        pass


def make_hook(tools):
    """pre_tool_call hook bound to the plugin's tools module."""
    def pre_tool_call(tool_name: str = "", args: dict | None = None, **_kw):
        try:
            if tool_name not in ("terminal", *_CODE_TOOLS):
                return None
            if not tools.get_cfg().get("guard_tools", True):
                return None
            found = inspect(tool_name, args or {})
            how = ("Launch it with the terminal tool, background=true and notify=true (exactly "
                   "`true`, not a list of patterns: only `true` sends the notification when the job "
                   "ends), and nothing appended after the job command.")
            after = ("After launching it reply in one short sentence and END your turn: make no "
                     "further tool or model calls until the completion notification arrives, then "
                     "deliver the result (attach the file of the `SAVED=` line).")
            if found["runs_gpu_job"] and not found["violations"] and in_subagent():
                _audit(tools.cache_dir(), f"BLOCK {tool_name}: gpu_job from a subagent")
                return {"action": "block", "message":
                        "[smart-model-swap guard] Blocked: a subagent cannot run gpu_job. Its background "
                        "processes are killed when it finishes, their completion notice never reaches the "
                        "parent agent, and the swap unloads the model the parent is running on. Do not "
                        "launch the job or ComfyUI any other way: end now and return to the parent the "
                        f"exact command to run (`{tools.gpu_job_command()} auto -- <job>`), so the main "
                        "agent launches it and delivers the result."}
            if tool_name in _CODE_TOOLS and found["runs_gpu_job"] and not found["violations"]:
                _audit(tools.cache_dir(), f"BLOCK {tool_name}: gpu_job from code")
                return {"action": "block", "message":
                        f"[smart-model-swap guard] Blocked: running gpu_job from {tool_name}. There it "
                        "runs in the foreground, is killed by the tool timeout mid-swap, and nobody is "
                        f"told when it ends. {how} {after}"}
            if tool_name == "terminal" and found["runs_gpu_job"] and not found["violations"]:
                if not _truthy((args or {}).get("background")):
                    _audit(tools.cache_dir(), "BLOCK terminal: gpu_job.sh in the foreground")
                    return {"action": "block", "message":
                            "[smart-model-swap guard] Blocked: gpu_job.sh must run in the BACKGROUND. "
                            "It unloads or swaps the model that runs this conversation. "
                            f"{how} {after}"}
                if not notifies(args or {}):
                    _audit(tools.cache_dir(), "BLOCK terminal: gpu_job.sh without a completion notification")
                    return {"action": "block", "message":
                            "[smart-model-swap guard] Blocked: this would run gpu_job.sh without a "
                            "completion notification, so the result would never be delivered to the user. "
                            f"{how} {after}"}
                if found["appended"]:
                    ops = " ".join(f"`{o}`" for o in found["appended"])
                    _audit(tools.cache_dir(), f"BLOCK terminal: {ops} after the gpu_job command")
                    return {"action": "block", "message":
                            f"[smart-model-swap guard] Blocked: {ops} after the gpu_job command. The shell "
                            "ends the job at `&&`, `||`, `;`, `|` or `&`: what follows runs OUTSIDE the "
                            "job (after it, with the GPU given back), and a trailing `&` detaches the job "
                            "from the terminal tool, which then reports it finished at once and loses its "
                            "output. The terminal tool already runs it in the background: make gpu_job the "
                            "whole command and put a compound job inside `bash -c`, e.g. "
                            f"`{tools.gpu_job_command()} auto -- bash -c 'cd /path/to/app && ./run --flag'`. "
                            f"{how} {after}"}
            lms = [b[4:] for b in found["sms_blocking"] if b.startswith("lms:")]
            if lms and tools.active_engine_id() == "lmstudio":
                why = "; ".join(dict.fromkeys(lms))
                _audit(tools.cache_dir(), f"BLOCK {tool_name}: {why}")
                return {"action": "block", "message":
                        f"[smart-model-swap guard] Blocked: {why}. LM Studio is the active engine and "
                        f"SmartModelProvider owns which model is loaded. {skill_hint(tools)}"}
            blocking = list(dict.fromkeys(b for b in found["sms_blocking"] if not b.startswith("lms:")))
            if blocking and not found["violations"] and not (
                    tool_name == "terminal" and _truthy((args or {}).get("background")) and notifies(args or {})):
                _audit(tools.cache_dir(), f"BLOCK {tool_name}: blocking `{'; '.join(blocking)}` in the foreground")
                return {"action": "block", "message":
                        f"[smart-model-swap guard] Blocked: `{'; '.join(blocking)}` waits until a model swap "
                        f"ends, which can take up to ~{tools.swap_budget_s() // 60} min. A foreground command "
                        "is killed by the tool timeout, and that kill used to take the model load with it. "
                        "Instead: call sms_restore / sms_swap as the LAST tool call of the turn and tell the "
                        "user the model is switching (the next turn runs on it); or run "
                        "`hermes sms restore` (no --wait) and then `hermes sms wait` with background=true and "
                        "notify=true. After a timeout never re-run the swap: `hermes sms status` shows it is "
                        f"still going. ({_SMS_BLOCKING} are the blocking forms.)"}
            if found["violations"]:
                why = "; ".join(dict.fromkeys(found["violations"]))
                _audit(tools.cache_dir(), f"BLOCK {tool_name}: {why}")
                return {"action": "block", "message":
                        f"[smart-model-swap guard] Blocked: {why}. The local LLM is managed by "
                        f"SmartModelProvider; stopping/starting it by hand breaks swaps and can leave "
                        f"the agent without a model. {skill_hint(tools)}"}
            if found["comfy"] and not (found["gpu_job"] or found["allow_gpu"]):
                busy = tools.busy_state()
                current = tools.match_model(tools.llm_health(timeout=1.5))
                if current or busy:
                    what = f"a model swap is in flight ({busy})" if busy else f"'{current}' holds the GPU"
                    _audit(tools.cache_dir(), f"BLOCK {tool_name}: ComfyUI launch while {what}")
                    return {"action": "block", "message":
                            f"[smart-model-swap guard] Blocked: launching ComfyUI by hand while {what}. "
                            f"Run the job through gpu_job.sh: it moves the LLM out of the way through SMP, "
                            f"runs the job and leaves a model serving afterwards (a ComfyUI left open by "
                            f"hand also keeps the primary from coming back). If `sms_plan` "
                            f"(single_gpu=true) says the task already fits, re-run the same command "
                            f"prefixed with SMS_ALLOW_GPU=1. {skill_hint(tools)}"}
            return None
        except Exception:  # noqa: BLE001 - a guard must never break a tool call
            return None
    pre_tool_call.__name__ = "pre_tool_call"
    return pre_tool_call

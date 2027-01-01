#!/usr/bin/env python3
"""gpu_job.py — run a GPU-heavy job with the small model loaded (or none), then ALWAYS leave a model serving.

Python port of gpu_job.sh for native Windows (works on Linux too). Same arguments, same
lock, marker, log and RESULT lines:

  python gpu_job.py <auto|none|nano|multi|keep|model-name> -- <job command...>

  auto    (recommended) the mode the user picked in the UI (setting gpu_job_mode). Its default,
          also called "auto", chooses for THIS machine: multi with 2+ GPUs, otherwise none.
  none    unload the LLM during the job: all the VRAM goes to the job.
  nano    keep the small model loaded (its normal layout) so the agent has a brain meanwhile.
  multi   small model whole on ONE GPU; another GPU is left to the job. One GPU only -> none.
  keep    do not touch the loaded model (light jobs that fit beside it).
  <name>  swap to that registry model for the job (legacy form).

  The job reads the GPU it must use from %SMS_TASK_GPU% (ComfyUI --cuda-device).
  Force the job's GPU with TASK_GPU=<n> in the environment.
  JOB_TIMEOUT=<seconds|30m|2h> stops a job that hangs (terminate, then kill after 30 s).
  One gpu_job at a time: a second one exits with code 3 without touching the LLM.
  The job command is checked BEFORE the LLM is touched: one that cannot start (program not
  found, a shell builtin such as `cd`, a .py file run by bash, a missing script) exits with
  code 2 and "RESULT job=INVALID".

gpu_job must be the WHOLE command: nothing after it (`&&`, `;`, `|` or `&` end the job and what
follows runs outside it). A compound job goes inside: bash -c 'cd /dir && ./run' (cmd /c on Windows).

Run it from the terminal tool with background=true and notify=true (exactly true, not a list of
patterns). The completion notification wakes the agent on the model named in "RESULT model=".
Read the log/RESULT lines, not the exit code alone.

Uses ONLY the SmartModelProvider CLI (`hermes sms ...`). Never kill or hand-launch the engine:
SMP owns the engine port.
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

# The plugin directory (…/smart-model-swap): templates -> smart-model-routing -> skills -> plugin
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from smp import osproc  # noqa: E402

USAGE = "usage: gpu_job.py <auto|none|nano|multi|keep|model> -- <command...>"
MODES = ("auto", "none", "nano", "multi", "keep")
_SHELLS = ("bash", "sh", "zsh", "dash")
# Shell builtins an agent puts first by mistake (`gpu_job.py auto -- cd C:\app && python main.py`).
_BUILTINS = ("cd", "pushd", "popd", "source", ".", "export", "set", "call", "start", "exec", "eval")


def state_home() -> Path:
    """SMP's state is machine-wide: the Hermes root home, also from a profile
    (<root>/profiles/<name>), as tools.state_home() resolves it."""
    h = Path(os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes"))
    root = h.parent.parent
    if h.parent.name == "profiles" and (root.name == ".hermes" or (root / "config.yaml").exists()):
        return root
    return h


def _exe_name(path: str) -> str:
    name = os.path.basename(path.replace("\\", "/")).lower()
    return name[:-4] if name.endswith(".exe") else name


def job_problem(argv: list[str]) -> str:
    """Why the job cannot start ("" = it can). Checked before the LLM is touched."""
    prog = argv[0]
    if prog in _BUILTINS:  # before which(): some systems ship a useless /usr/bin/cd
        return (f"'{prog}' is a shell builtin, not a program: the job would be only "
                f"'{' '.join(argv)}' and anything after && ; | would run outside it. Wrap a "
                "compound job: bash -c 'cd /dir && ./run' (cmd /c on Windows)")
    if not (shutil.which(prog) or os.path.isfile(prog)):
        if " " in prog.strip():
            return (f"'{prog}' is ONE argument holding a whole command line. Pass the words separately, "
                    "or a compound job as: bash -c 'cd /dir && ./run' (cmd /c on Windows)")
        return f"'{prog}' not found: not a program on PATH nor a file (from {os.getcwd()})"
    base, args = _exe_name(prog), argv[1:]
    if base in _SHELLS:
        script = ""
        for a in args:
            if a in ("-c", "-lc", "-ic", "-lic", "-s"):
                return ""
            if not a.startswith("-"):
                script = a
                break
        if script.endswith(".py"):
            return f"'{base} {script}' runs a Python file with {base}: run it with its Python interpreter"
        if script and ("/" in script or "." in script) and not os.path.isfile(script):
            return f"script '{script}' not found (from {os.getcwd()})"
    elif re.fullmatch(r"(python[0-9.]*w?|py)", base):
        script = ""
        for a in args:
            if a in ("-c", "-m"):
                return ""
            if not a.startswith("-"):
                script = a
                break
        if script.endswith(".py") and not os.path.isfile(script):
            return f"script '{script}' not found (from {os.getcwd()})"
    return ""


class Job:
    def __init__(self, small: str, argv: list[str]):
        self.small = small
        self.argv = argv
        self.hermes = shutil.which(os.environ.get("HERMES_BIN") or "hermes") or (os.environ.get("HERMES_BIN") or "hermes")
        self.cache = state_home() / "cache" / "smart-model-swap"   # machine-wide, as the plugin
        self.log_path = Path(os.environ.get("GPU_JOB_LOG")
                             or self.cache / f"gpu_job_{time.strftime('%Y%m%d_%H%M%S')}.log")
        self.mark = self.cache / "gpu_job.active"
        self.comfy_url = "http://127.0.0.1:8188"
        self.smi = shutil.which("nvidia-smi") or ("" if osproc.IS_WIN else "/usr/lib/wsl/lib/nvidia-smi")
        self.llm_gpu = ""
        self.restored = False
        self.proc: subprocess.Popen | None = None
        self.stdout_ok = True

    # ------------------------------------------------------------ output
    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self.append(line + "\n")   # the file is the record: first
        self.say((line + "\n").encode("utf-8", "replace"))

    def say(self, data: bytes) -> None:
        """Echo to stdout, which can vanish (the terminal that started us went away). A
        broken stdout must neither lose the log nor end the job: stop echoing, and point
        stdout at devnull so the flush at exit does not fail either."""
        if not self.stdout_ok:
            return
        try:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
        except (OSError, ValueError):
            self.stdout_ok = False
            try:
                devnull = os.open(os.devnull, os.O_WRONLY)
                os.dup2(devnull, sys.stdout.fileno())
                os.close(devnull)
            except (OSError, ValueError):
                pass

    def append(self, text: str) -> None:
        with open(self.log_path, "a", encoding="utf-8", errors="replace") as f:
            f.write(text)

    def sms(self, *args: str) -> tuple[int, str]:
        """`hermes sms …`: (exit code, stdout+stderr)."""
        try:
            r = subprocess.run([self.hermes, "sms", *args], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", **osproc.no_window())
            return r.returncode, (r.stdout or "") + (r.stderr or "")
        except OSError as e:
            return 127, f"{self.hermes}: {e}\n"

    # ------------------------------------------------------------ steps
    def resolve_mode(self) -> str:
        """Named mode: the plugin decides what it means on this machine (auto = the UI setting)."""
        asked = self.small
        args = ["job-layout", "--plain"]
        if asked != "auto":
            args += ["--mode", asked]
        if os.environ.get("TASK_GPU"):
            args += ["--task-gpu", os.environ["TASK_GPU"]]
        rc, out = self.sms(*args)
        lines = [ln for ln in out.splitlines() if ln.strip()]
        layout = lines[-1] if (rc == 0 and lines) else ""
        if rc != 0:
            self.append(out)
        p = layout.split()
        # <do> <model> <llm_gpu> <task_gpu> <applied> <budget> <cache_dir…> <comfy_url> <nvidia_smi>
        l_do, l_model, l_llm, l_task, l_applied = (p + [""] * 5)[:5]
        if len(p) >= 9:
            self.comfy_url = p[-2] or self.comfy_url
            if p[-1] and p[-1] != "-":
                self.smi = p[-1]
        llm_gpu = ""
        if l_do == "small":
            small = l_model
            llm_gpu = l_llm if l_llm not in ("", "-") else ""
        elif l_do in ("keep", "none"):
            small = l_do
        else:
            small = "none"
            l_applied = f"none (no layout from 'hermes sms job-layout': {layout})"
        self.log(f"MODE: asked={asked} applied={l_applied or '?'} model={l_model or '-'} "
                 f"llm_gpu={l_llm or '-'} task_gpu={l_task or '-'}")
        if l_task and l_task != "-":
            os.environ["SMS_TASK_GPU"] = l_task
        self.llm_gpu = llm_gpu
        return small

    def restore(self) -> None:
        if self.restored:
            return
        self.restored = True
        try:
            with urllib.request.urlopen(self.comfy_url + "/system_stats", timeout=3):
                self.log(f"WARNING: ComfyUI ({self.comfy_url}) is still up — the job should stop it "
                         "(an idle one is asked to free its VRAM later)")
        except Exception:  # noqa: BLE001
            pass
        # Which model delivers the result is the plugin's call (setting after_gpu_job).
        self.log("AFTER-JOB: making sure a model is serving to deliver the result")
        prefer = [] if self.small in ("none", "keep") else ["--prefer", self.small]
        # no --timeout: the CLI waits as long as a swap can legitimately take (settings)
        rc, out = self.sms("after-job", *prefer)
        self.append(out if out.endswith("\n") or not out else out + "\n")
        found = re.findall(r'^\s*"current":\s*"([^"]*)"', out, re.M)
        model = found[-1] if found else ""
        if rc == 0:
            self.log(f"RESULT model={model or '?'} (restore=ok)")
        else:
            self.log(f"RESULT restore=FAILED (rc={rc}) — no model serving; see {self.cache / 'runner.log'}; "
                     "the agent should call sms_restore")

    def free(self) -> int:
        if self.small == "none":
            self.log("FREE: unloading the LLM")
            # graceful: 10 s grace + drain, so the agent's last reply is not cut mid-stream
            rc, out = self.sms("stop", "--graceful")
        elif self.small == "keep":
            self.log("FREE: nothing to do (the loaded model stays)")
            return 0
        else:
            gpu = self.llm_gpu
            self.log(f"FREE: swapping to '{self.small}'" + (f" on GPU {gpu}" if gpu else ""))
            # no --timeout: waits as long as this swap can legitimately take (settings)
            rc, out = self.sms("swap", self.small, *(["--gpu", gpu] if gpu else []), "--wait")
        self.append(out)
        return rc

    def run_job(self) -> int:
        timeout = parse_duration(os.environ.get("JOB_TIMEOUT") or "")
        self.log("JOB start" + (f" (timeout {os.environ['JOB_TIMEOUT']})" if timeout else ""))
        argv = list(self.argv)
        exe = shutil.which(argv[0])
        if exe:
            argv[0] = exe
        if osproc.IS_WIN:
            # its own hidden console (output is piped anyway): a Ctrl+C sent there
            # reaches the job and its children only, whether or not we have a console
            kw = {"creationflags": osproc.CREATE_NO_WINDOW}
        else:
            kw = {"start_new_session": True}
        try:
            self.proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, **kw)
        except OSError as e:
            self.log(f"JOB could not start: {e}")
            return 127
        timed_out = threading.Event()
        if timeout:
            def watchdog():
                if self.proc.poll() is None:
                    timed_out.set()
                    self.stop_job()
            t = threading.Timer(timeout, watchdog)
            t.daemon = True
            t.start()
        assert self.proc.stdout is not None
        with open(self.log_path, "ab") as lf:
            for chunk in iter(lambda: self.proc.stdout.readline(), b""):
                lf.write(chunk)
                lf.flush()
                self.say(chunk)
        rc = self.proc.wait()
        if timed_out.is_set():
            self.log(f"JOB TIMEOUT after {os.environ.get('JOB_TIMEOUT')}")
            rc = 124
        return rc

    def stop_job(self, grace_s: float = 30.0) -> None:
        """TERM the job's process group (POSIX) / Ctrl+C on its own console
        (win32), then KILL the tree after grace_s."""
        p = self.proc
        if p is None or p.poll() is not None:
            return
        try:
            if osproc.IS_WIN:
                if not osproc.interrupt(p.pid, group=True):
                    grace_s = 0.0  # no graceful path: straight to the tree kill
            else:
                os.killpg(p.pid, signal.SIGTERM)
        except Exception:  # noqa: BLE001
            pass
        try:
            p.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            try:
                osproc.kill_hard(p.pid, True)
            except OSError:
                pass

    # ------------------------------------------------------------ main
    def main(self) -> int:
        self.cache.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # One job at a time: a second job would swap the LLM under the first one.
        lock_fd = os.open(str(self.cache / "gpu_job.lock"), os.O_CREAT | os.O_RDWR, 0o600)
        if not osproc.lock(lock_fd, blocking=False):
            self.log(f"RESULT free=FAILED — another gpu_job is running (see {self.mark}); job NOT run")
            return 3
        # Old job logs: keep two weeks.
        cutoff = time.time() - 14 * 86400
        for old in self.cache.glob("gpu_job_*.log"):
            try:
                if old.stat().st_mtime < cutoff:
                    old.unlink()
            except OSError:
                pass
        # Marker: while it exists with our PID, SMP's idle watcher will not restore the primary
        # mid-job. Second field: what happens to the LLM (none | keep | the model kept).
        self.write_mark()
        try:
            self.log("job: " + " ".join(self.argv))
            problem = job_problem(self.argv)
            if problem:
                self.restored = True   # the LLM was never touched: nothing to bring back
                self.log(f"RESULT job=INVALID — {problem}; job NOT run (the LLM was not touched)")
                return 2
            if self.small in MODES:
                self.small = self.resolve_mode()
            if os.environ.get("TASK_GPU"):
                os.environ["SMS_TASK_GPU"] = os.environ["TASK_GPU"]
            self.write_mark()
            rc = self.free()
            if rc != 0:
                self.log(f"RESULT free=FAILED (rc={rc}) — job NOT run")
                return 1
            self.log("FREE ok")
            if self.smi:
                try:
                    r = subprocess.run([self.smi, "--query-gpu=index,memory.used,memory.free",
                                        "--format=csv,noheader"], capture_output=True, text=True,
                                       errors="replace", timeout=10, **osproc.no_window())
                    self.append(r.stdout)
                    self.say(r.stdout.encode("utf-8", "replace"))
                except Exception:  # noqa: BLE001
                    pass
            job_rc = self.run_job()
            self.log(f"RESULT job_rc={job_rc}")
            return job_rc
        except KeyboardInterrupt:
            self.log("INTERRUPTED")
            self.stop_job(grace_s=10.0)
            return 130
        finally:
            # a model comes back before the completion notification fires
            try:
                self.restore()
            finally:
                try:
                    self.mark.unlink()
                except OSError:
                    pass
                os.close(lock_fd)

    def write_mark(self) -> None:
        self.mark.write_text(f"{os.getpid()} {self.small}\n", encoding="utf-8")


def parse_duration(v: str) -> float:
    """timeout(1)-style duration: 90, 90s, 30m, 2h, 1d. 0 / invalid = no timeout."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", v or "")
    if not m:
        return 0.0
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def main(argv: list[str]) -> int:
    if not argv:
        print(USAGE, file=sys.stderr)
        return 2
    small, rest = argv[0], argv[1:]
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not rest:
        print(USAGE, file=sys.stderr)
        return 2
    if osproc.IS_WIN:
        osproc.enable_ctrl_c()  # the job must take Ctrl+C even if an ancestor ignored it
    else:
        def _term(_sig, _frm):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, _term)
    return Job(small, rest).main()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

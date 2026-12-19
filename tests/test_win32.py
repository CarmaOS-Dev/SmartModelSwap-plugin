"""The OS layer (smp/osproc.py) against the real OS, plus the win32 paths of
the guard and the Python GPU-job wrapper. Runs on Linux and on native Windows:
every test exercises whatever OS it runs on. Only throw-away Python children
are started, signalled and killed; no model, no engine, no real Hermes.

Windows run (from WSL):  copy the tree to a Windows dir, then
  py.exe -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

import _env  # noqa: F401
import guard
import tools
from _env import SandboxCase
from smp import osproc
from smp.engines.llamacpp import LlamaCppEngine

PLUGIN_DIR = _env.PLUGIN_DIR
GPU_JOB_PY = PLUGIN_DIR / "skills" / "smart-model-routing" / "templates" / "gpu_job.py"


def _wait_dead(pid: int, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not osproc.pid_alive(pid):
            return True
        time.sleep(0.1)
    return not osproc.pid_alive(pid)


class Locks(unittest.TestCase):
    """The lock is per open file across processes, dropped when released."""

    _TRY = textwrap.dedent("""
        import os, sys
        sys.path.insert(0, sys.argv[1])
        from smp import osproc
        fd = os.open(sys.argv[2], os.O_CREAT | os.O_RDWR, 0o600)
        sys.exit(0 if osproc.lock(fd, blocking=False) else 1)
    """)

    def test_other_process_cannot_take_a_held_lock(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.lock")
            fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                self.assertTrue(osproc.lock(fd, blocking=False))
                r = subprocess.run([sys.executable, "-c", self._TRY, str(PLUGIN_DIR), path], timeout=60)
                self.assertEqual(r.returncode, 1)  # held by us
                osproc.unlock(fd)
                r = subprocess.run([sys.executable, "-c", self._TRY, str(PLUGIN_DIR), path], timeout=60)
                self.assertEqual(r.returncode, 0)  # free again
            finally:
                os.close(fd)

    def test_replace_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d, "a"), Path(d, "b")
            a.write_text("new", encoding="utf-8")
            b.write_text("old", encoding="utf-8")
            osproc.replace(a, b)
            self.assertEqual(b.read_text(encoding="utf-8"), "new")
            self.assertFalse(a.exists())


class ProcessFacts(unittest.TestCase):
    def test_bad_pids(self):
        for pid in (0, -1, None, "x"):
            self.assertFalse(osproc.pid_alive(pid))
        self.assertEqual(osproc.proc_argv(0), [])
        self.assertIsNone(osproc.proc_start(0))

    def test_self(self):
        me = os.getpid()
        start = osproc.proc_start(me)
        self.assertIsNotNone(start)
        self.assertTrue(osproc.pid_alive(me, start))
        self.assertFalse(osproc.pid_alive(me, start + 1))  # a recycled pid
        self.assertTrue(osproc.exe_base(osproc.proc_exe(me)).startswith("python"))

    def test_child_argv_and_death(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "sms-marker arg"])
        try:
            deadline = time.time() + 10
            while time.time() < deadline and "sms-marker arg" not in osproc.proc_argv(p.pid):
                time.sleep(0.1)
            self.assertIn("sms-marker arg", osproc.proc_argv(p.pid))  # a space inside an arg survives
            self.assertTrue(osproc.pid_alive(p.pid, osproc.proc_start(p.pid)))
        finally:
            p.kill()
            p.wait()
        self.assertFalse(osproc.pid_alive(p.pid))  # exited (handle still open on win32 / reaped)

    def test_exe_base(self):
        self.assertEqual(osproc.exe_base("/x/llama-server"), "llama-server")
        if osproc.IS_WIN:
            self.assertEqual(osproc.exe_base(r"C:\llama\LLAMA-SERVER.EXE"), "llama-server")
            self.assertEqual(osproc.exe_candidates("llama-server"), ("llama-server.exe", "llama-server"))


@unittest.skipUnless(osproc.IS_WIN or shutil.which("ss"), "needs ss on POSIX")
class Listener(unittest.TestCase):
    def test_our_socket(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        try:
            self.assertEqual(osproc.listener_pid(s.getsockname()[1]), os.getpid())
        finally:
            s.close()


# A stand-in engine: on SIGINT / Ctrl+C it writes "cleaning up before exit"
# (like llama-server) and exits; it also starts a grandchild to test tree kills.
_FAKE_ENGINE = textwrap.dedent("""
    import subprocess, sys, time
    out = sys.argv[1]
    kid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    open(out + ".kid", "w").write(str(kid.pid))
    open(out + ".ready", "w").write("1")
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        kid.kill()
        open(out, "w").write("cleaning up before exit")
""")


class StopEngine(unittest.TestCase):
    def _start(self, d: str):
        out = os.path.join(d, "engine.out")
        osproc.enable_ctrl_c()  # what runner.main does before it starts engines
        p = osproc.popen_session([sys.executable, "-c", _FAKE_ENGINE, out],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 20
        while time.time() < deadline and not os.path.exists(out + ".ready"):
            time.sleep(0.1)
        self.assertTrue(os.path.exists(out + ".ready"), "fake engine did not start")
        return p, out

    def test_graceful_interrupt(self):
        with tempfile.TemporaryDirectory() as d:
            p, out = self._start(d)
            try:
                self.assertTrue(osproc.interrupt(p.pid, group=True))
                p.wait(timeout=20)
                self.assertEqual(Path(out).read_text(), "cleaning up before exit")
            finally:
                if p.poll() is None:
                    osproc.kill_hard(p.pid, True)
                    p.wait()

    def test_hard_kill_takes_the_tree(self):
        with tempfile.TemporaryDirectory() as d:
            p, out = self._start(d)
            kid = int(Path(out + ".kid").read_text())
            osproc.kill_hard(p.pid, group=True)
            p.wait(timeout=20)
            self.assertTrue(_wait_dead(kid), "grandchild survived the tree kill")

    def test_external_is_never_console_interrupted_on_win32(self):
        if not osproc.IS_WIN:
            self.skipTest("win32 only")
        self.assertFalse(osproc.interrupt(os.getpid(), group=False))  # would Ctrl+C a whole terminal


class StopOneMessages(SandboxCase):
    """tools._stop_one on the real OS, with the fake engine as an SMP server."""

    def test_stop_smp_server(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "engine.out")
            osproc.enable_ctrl_c()
            p = osproc.popen_session([sys.executable, "-c", _FAKE_ENGINE, out], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.time() + 20
            while time.time() < deadline and not os.path.exists(out + ".ready"):
                time.sleep(0.1)
            ok, msg = tools._stop_one({"mode": "smp", "pid": p.pid})
            p.wait(timeout=5)
            self.assertTrue(ok, msg)
            self.assertEqual(msg, f"{osproc.INTERRUPT} group pid {p.pid}")


@unittest.skipUnless(osproc.IS_WIN, "win32 only (POSIX: test_v051.Detached)")
class DetachedWin(SandboxCase):
    def test_helper_runs_with_its_log_and_without_secrets(self):
        os.environ["OPENAI_API_KEY"] = "sk-test-secret"
        self.addCleanup(os.environ.pop, "OPENAI_API_KEY", None)
        log = tools.cache_dir() / "t.log"
        code = ("import os, sys, time; print('KEY=' + os.environ.get('OPENAI_API_KEY', '-'), "
                "'UTF8=' + os.environ.get('PYTHONUTF8', '-'), 'ROOT=' + str(bool(os.environ.get('SYSTEMROOT'))), "
                "flush=True); time.sleep(30)")
        out = tools._detached([sys.executable, "-c", code], "sms-runner-", "t", log)
        pid = out["pid"]
        try:
            self.assertIsNone(out["unit"])
            self.assertTrue(pid and osproc.pid_alive(pid))
            deadline = time.time() + 15
            while time.time() < deadline and "KEY=" not in log.read_text(encoding="utf-8", errors="replace"):
                time.sleep(0.1)
            self.assertIn("KEY=- UTF8=1 ROOT=True", log.read_text(encoding="utf-8"))
        finally:
            osproc.kill_hard(pid, True)
            _wait_dead(pid)
            for proc in osproc._DETACHED:
                proc.poll()  # reap the handle (the gateway does this on its next spawn)


class EngineRecognition(unittest.TestCase):
    def test_python_is_not_llama(self):
        eng = LlamaCppEngine()
        self.assertFalse(eng.is_engine_process(os.getpid(), {"bin": "/x/llama-server"}))

    def test_configured_binary_name_counts(self):
        eng = LlamaCppEngine()
        exe = osproc.proc_exe(os.getpid())
        self.assertTrue(eng.is_engine_process(os.getpid(), {"bin": exe}))

    @unittest.skipUnless(osproc.IS_WIN, "win32 only")
    def test_bin_without_exe_suffix(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "llama-server.exe"), "wb").close()
            eng = LlamaCppEngine()
            self.assertEqual(eng.binary({"bin": os.path.join(d, "llama-server")}), os.path.join(d, "llama-server.exe"))
            self.assertEqual(eng.binary({"bin": d}), os.path.join(d, "llama-server.exe"))  # a directory


class GuardWindowsCommands(unittest.TestCase):
    """The guard's win32 parsing (backslash paths, .exe, cmd/powershell, taskkill)."""

    def setUp(self):
        p = mock.patch.object(guard, "_WIN", True)
        p.start()
        self.addCleanup(p.stop)

    def _bad(self, cmd: str) -> list:
        return guard.inspect("terminal", {"command": cmd})["violations"]

    def test_engine_by_hand(self):
        self.assertTrue(self._bad(r'"C:\llama\LLAMA-SERVER.EXE" -m C:\m\x.gguf --port 8080'))
        self.assertFalse(self._bad(r"C:\llama\llama-server.exe --version"))

    def test_kills(self):
        self.assertTrue(self._bad("taskkill /F /IM llama-server.exe"))
        self.assertTrue(self._bad('powershell -Command "Stop-Process -Name llama-server -Force"'))
        self.assertTrue(self._bad('cmd /c "taskkill /F /IM llama-server.exe"'))
        self.assertFalse(self._bad("taskkill /F /IM notepad.exe"))
        found = guard.inspect("execute_code", {"code": "subprocess.run(['taskkill', '/IM', 'llama-server.exe'])"})
        self.assertTrue(found["violations"])

    def test_gpu_job_py(self):
        cmd = r'"C:\Py\python.exe" "C:\Users\me\.hermes\plugins\smart-model-swap\skills\smart-model-routing\templates\gpu_job.py" auto -- python job.py'
        found = guard.inspect("terminal", {"command": cmd})
        self.assertTrue(found["runs_gpu_job"])
        self.assertFalse(found["violations"])
        self.assertTrue(guard.inspect("terminal", {"command": r"py C:\x\gpu_job.py none -- run.bat"})["runs_gpu_job"])
        self.assertFalse(guard.inspect("terminal", {"command": r"type C:\x\gpu_job.py"})["runs_gpu_job"])

    def test_comfy_with_python_exe(self):
        self.assertTrue(guard.inspect("terminal", {"command": r"C:\Comfy\python.exe main.py --listen"})["comfy"])


class GpuJobPy(SandboxCase):
    """gpu_job.py end to end with a fake `hermes` that records its calls."""

    _FAKE_HERMES = textwrap.dedent("""
        import json, os, sys
        args = sys.argv[1:]
        with open(os.environ["FAKE_CALLS"], "a", encoding="utf-8") as f:
            f.write(json.dumps(args) + "\\n")
        sub = args[1] if len(args) > 1 else ""
        if sub == "job-layout":
            print("small tiny 1 0 multi 300 " + os.environ["FAKE_CACHE"] + " http://127.0.0.1:9 -")
        elif sub == "after-job":
            print('{\\n  "ok": true,\\n  "current": "tiny"\\n}')
        else:
            print('{"ok": true}')
    """)

    def setUp(self):
        super().setUp()
        d = Path(self._tmp.name) / "bin"
        d.mkdir()
        (d / "fake_hermes.py").write_text(self._FAKE_HERMES, encoding="utf-8")
        if osproc.IS_WIN:
            hermes = d / "hermes.cmd"
            hermes.write_text(f'@"{sys.executable}" "{d / "fake_hermes.py"}" %*\r\n', encoding="utf-8")
        else:
            hermes = d / "hermes"
            hermes.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{d / "fake_hermes.py"}" "$@"\n', encoding="utf-8")
            hermes.chmod(0o755)
        self.calls = Path(self._tmp.name) / "calls.jsonl"
        self.cache = self.home / "cache" / "smart-model-swap"
        self.env = {**os.environ, "HERMES_BIN": str(hermes), "HERMES_HOME": str(self.home),
                    "FAKE_CALLS": str(self.calls), "FAKE_CACHE": str(self.cache), "PYTHONUTF8": "1"}
        self.env.pop("TASK_GPU", None)
        self.env.pop("JOB_TIMEOUT", None)

    def _run(self, *args, **env):
        r = subprocess.run([sys.executable, str(GPU_JOB_PY), *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env={**self.env, **env}, timeout=120)
        logs = sorted(self.cache.glob("gpu_job_*.log"))
        log = logs[-1].read_text(encoding="utf-8") if logs else ""
        calls = [json.loads(ln) for ln in self.calls.read_text(encoding="utf-8").splitlines()] if self.calls.exists() else []
        return r, log, calls

    def test_auto_multi_runs_the_job_and_leaves_a_model(self):
        job = "import os; print('JOBOUT task_gpu=' + os.environ.get('SMS_TASK_GPU', '-'))"
        r, log, calls = self._run("auto", "--", sys.executable, "-c", job)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("MODE: asked=auto applied=multi model=tiny llm_gpu=1 task_gpu=0", log)
        self.assertIn("FREE: swapping to 'tiny' on GPU 1", log)
        self.assertIn("JOBOUT task_gpu=0", log)
        self.assertIn("RESULT job_rc=0", log)
        self.assertIn("RESULT model=tiny (restore=ok)", log)
        self.assertEqual([c[1] for c in calls], ["job-layout", "swap", "after-job"])
        self.assertEqual(calls[1], ["sms", "swap", "tiny", "--gpu", "1", "--wait"])
        self.assertEqual(calls[2], ["sms", "after-job", "--prefer", "tiny"])
        self.assertFalse((self.cache / "gpu_job.active").exists())

    def test_job_timeout(self):
        r, log, _calls = self._run("keep", "--", sys.executable, "-c", "import time; time.sleep(60)",
                                   JOB_TIMEOUT="2")
        self.assertEqual(r.returncode, 124, r.stdout + r.stderr)
        self.assertIn("JOB TIMEOUT after 2", log)
        self.assertIn("RESULT model=tiny", log)

    def test_one_job_at_a_time(self):
        self.cache.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.cache / "gpu_job.lock"), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            self.assertTrue(osproc.lock(fd, blocking=False))
            r, log, calls = self._run("none", "--", sys.executable, "-c", "print(1)")
        finally:
            osproc.unlock(fd)
            os.close(fd)
        self.assertEqual(r.returncode, 3)
        self.assertIn("another gpu_job is running", log)
        self.assertEqual(calls, [])  # the LLM was not touched

    def test_usage(self):
        r, _log, _calls = self._run("auto")
        self.assertEqual(r.returncode, 2)


class Paths(SandboxCase):
    def test_gpu_job_command_matches_the_os(self):
        cmd = tools.gpu_job_command()
        if osproc.IS_WIN:
            self.assertTrue(cmd.endswith('gpu_job.py"'))
            self.assertTrue(os.path.isfile(tools.gpu_job_script()))
        else:
            self.assertTrue(cmd.startswith("bash ") and cmd.endswith("gpu_job.sh"))

    def test_gpu_job_info_reads_the_py_wrapper(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "gpu_job.py", "multi", "--",
                              "python", os.path.join("x", "job.py")])
        try:
            time.sleep(0.5)
            tools.gpu_job_marker().write_text(f"{p.pid} tiny\n", encoding="utf-8")
            info = tools.gpu_job_info()
            self.assertEqual((info["pid"], info["mode"], info["job"]), (p.pid, "tiny", "python job.py"))
        finally:
            p.kill()
            p.wait()

    def test_child_env_keeps_what_windows_needs(self):
        env = tools.child_env()
        if osproc.IS_WIN:
            self.assertIn("SYSTEMROOT", {k.upper() for k in env})
            self.assertEqual(env.get("PYTHONUTF8"), "1")
        from smp.engines.base import minimal_env
        menv = minimal_env()
        self.assertEqual("LD_LIBRARY_PATH" in menv, not osproc.IS_WIN)


if __name__ == "__main__":
    unittest.main()

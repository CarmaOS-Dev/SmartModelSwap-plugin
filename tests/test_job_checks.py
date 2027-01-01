"""GPU jobs that went wrong on 2026-12-17..20 (ComfyUI never ran, five swaps for nothing):

- the guard lets through `gpu_job.sh … -- job &` (the job detached from the terminal tool),
  `gpu_job.sh … -- cd X && python main.py` (only `cd` ran inside the job), a gpu_job.sh started
  by a subagent (its completion notice never reaches the parent) and ComfyUI started from
  browser_exec;
- gpu_job.sh / gpu_job.py swap the LLM before finding out the job cannot even start;
- a gpu_job.sh whose stdout went away lost every log line that went through `tee`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

import _env  # noqa: F401
import guard
import tools
from _env import SandboxCase
from smp import osproc

TEMPLATES = _env.PLUGIN_DIR / "skills" / "smart-model-routing" / "templates"
JOB = "bash /x/templates/gpu_job.sh"


class GuardAppended(SandboxCase):
    def setUp(self) -> None:
        super().setUp()
        self.hook = guard.make_hook(tools)
        self.patch(guard, "in_subagent", lambda: False)

    def call(self, command: str):
        return self.hook(tool_name="terminal", args={"command": command, "background": True, "notify": True})

    def test_trailing_ampersand_is_blocked(self):
        # The exact command of 2026-12-20 02:11:48.
        res = self.call(f"{JOB} multi -- bash /mnt/a/ComfyUI/CoMAs/main.py --listen 0.0.0.0 --cuda-device 1 &")
        self.assertEqual(res["action"], "block")
        self.assertIn("`&` after the gpu_job command", res["message"])
        self.assertIn("bash -c", res["message"])
        self.assertIn("after the gpu_job command", (tools.cache_dir() / "guard.log").read_text())

    def test_operators_after_the_job_are_blocked(self):
        for cmd in (f"{JOB} auto -- cd /home/me/ComfyUI && python main.py",
                    f"{JOB} auto -- python run.py; echo done",
                    f"{JOB} auto -- python run.py | tail -5",
                    f"{JOB} auto -- python run.py || true",
                    f"{JOB} auto -- python run.py\necho next"):
            res = self.call(cmd)
            self.assertIsNotNone(res, cmd)
            self.assertEqual(res["action"], "block", cmd)

    def test_whole_command_and_quoted_compound_jobs_pass(self):
        for cmd in (f"{JOB} auto -- bash -c 'cd /a && venv/bin/python main.py --listen & wait'",
                    f"cd /tmp && {JOB} auto -- python run.py",
                    f"TASK_GPU=1 {JOB} auto -- python run.py 2>&1",
                    f"{JOB} auto -- python run.py > /tmp/x.log 2>&1",
                    f"{JOB} auto -- python run.py ;",
                    f"# launch it\n{JOB} auto -- python run.py"):
            self.assertIsNone(self.call(cmd), cmd)

    def test_ops_before_the_job_or_around_a_read_do_not_count(self):
        self.assertEqual(guard.appended_to_gpu_job(f"hermes sms check && {JOB} auto -- x"), [])
        self.assertEqual(guard.appended_to_gpu_job("cat gpu_job.sh | head; echo hi"), [])
        self.assertEqual(guard.appended_to_gpu_job(f"{JOB} auto -- x & y"), ["&"])
        self.assertEqual(guard.appended_to_gpu_job(f"python3 /x/gpu_job.py auto -- x && y"), ["&&"])


class GuardSubagent(SandboxCase):
    def setUp(self) -> None:
        super().setUp()
        self.hook = guard.make_hook(tools)

    def test_gpu_job_from_a_subagent_is_blocked(self):
        self.patch(guard, "in_subagent", lambda: True)
        res = self.hook(tool_name="terminal",
                        args={"command": f"{JOB} auto -- python run.py", "background": True, "notify": True})
        self.assertEqual(res["action"], "block")
        self.assertIn("subagent", res["message"])
        self.assertIn("gpu_job from a subagent", (tools.cache_dir() / "guard.log").read_text())

    def test_main_agent_passes(self):
        self.patch(guard, "in_subagent", lambda: False)
        res = self.hook(tool_name="terminal",
                        args={"command": f"{JOB} auto -- python run.py", "background": True, "notify": True})
        self.assertIsNone(res)

    def test_in_subagent_without_hermes_reads_the_env_marker(self):
        saved = sys.modules.get("agent")
        sys.modules["agent"] = None  # import fails: no Hermes here
        try:
            os.environ.pop("HERMES_DELEGATED_CHILD_CONTEXT", None)
            self.assertFalse(guard.in_subagent())
            os.environ["HERMES_DELEGATED_CHILD_CONTEXT"] = "1"
            self.assertTrue(guard.in_subagent())
        finally:
            os.environ.pop("HERMES_DELEGATED_CHILD_CONTEXT", None)
            if saved is None:
                sys.modules.pop("agent", None)
            else:
                sys.modules["agent"] = saved


class GuardCodeTools(SandboxCase):
    def setUp(self) -> None:
        super().setUp()
        self.hook = guard.make_hook(tools)
        self.patch(guard, "in_subagent", lambda: False)
        self.patch(tools, "llm_health", lambda timeout=1.5: {"up": True})
        self.patch(tools, "match_model", lambda h: "qwen")
        self.patch(tools, "busy_state", lambda: None)

    def test_comfy_from_browser_exec_is_blocked(self):
        # 2026-12-20 02:08: ComfyUI started from browser_exec, main.py and the folder on separate lines.
        code = textwrap.dedent("""
            import subprocess, os
            os.chdir("/mnt/a/ComfyUI")
            proc = subprocess.Popen(["python", "CoMAs/main.py"], env={**os.environ, "SMS_ALLOW_GPU": "1"})
        """)
        for tool in ("browser_exec", "execute_code"):
            res = self.hook(tool_name=tool, args={"code": code, "session": "x"})
            self.assertEqual(res["action"], "block", tool)
            self.assertIn("'qwen' holds the GPU", res["message"])

    def test_reading_comfy_main_py_is_not_a_launch(self):
        code = 'print(open("/mnt/a/ComfyUI/CoMAs/main.py").read()[:400])'
        self.assertIsNone(self.hook(tool_name="browser_exec", args={"code": code}))

    def test_gpu_job_from_code_is_blocked_and_reading_it_is_not(self):
        run = 'import subprocess\nsubprocess.run(["bash", "/x/gpu_job.sh", "auto", "--", "python", "j.py"])'
        res = self.hook(tool_name="execute_code", args={"code": run})
        self.assertEqual(res["action"], "block")
        self.assertIn("terminal tool", res["message"])
        read = 'print(open("/x/templates/gpu_job.sh").read())'
        self.assertIsNone(self.hook(tool_name="execute_code", args={"code": read}))

    def test_mentioning_gpu_job_no_longer_exempts_a_comfy_launch_from_code(self):
        code = ('import subprocess  # see gpu_job.sh\n'
                'subprocess.Popen(["python", "/home/me/ComfyUI/main.py", "--listen"])')
        res = self.hook(tool_name="execute_code", args={"code": code})
        self.assertEqual(res["action"], "block")


_FAKE_HERMES = textwrap.dedent("""
    import json, os, sys
    args = sys.argv[1:]
    with open(os.environ["FAKE_CALLS"], "a", encoding="utf-8") as f:
        f.write(json.dumps(args) + "\\n")
    sub = args[1] if len(args) > 1 else ""
    if sub == "job-layout":
        print("small tiny 0 1 multi 300 " + os.environ["FAKE_CACHE"] + " http://127.0.0.1:9 -")
    elif sub == "after-job":
        print('{\\n  "ok": true,\\n  "current": "tiny"\\n}')
    else:
        print('{"ok": true}')
""")


class _WrapperCase(SandboxCase):
    """Runs a wrapper with a fake `hermes` that records its calls."""

    def setUp(self):
        super().setUp()
        d = Path(self._tmp.name) / "bin"
        d.mkdir()
        (d / "fake_hermes.py").write_text(_FAKE_HERMES, encoding="utf-8")
        if osproc.IS_WIN:
            hermes = d / "hermes.cmd"
            hermes.write_text(f'@"{sys.executable}" "{d / "fake_hermes.py"}" %*\r\n', encoding="utf-8")
        else:
            hermes = d / "hermes"
            hermes.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{d / "fake_hermes.py"}" "$@"\n', encoding="utf-8")
            hermes.chmod(0o755)
        self.work = Path(self._tmp.name) / "work"
        self.work.mkdir()
        (self.work / "job.sh").write_text("echo JOBOUT-sh\n", encoding="utf-8")
        (self.work / "job.py").write_text("print('JOBOUT-py')\n", encoding="utf-8")
        self.calls = Path(self._tmp.name) / "calls.jsonl"
        self.cache = self.home / "cache" / "smart-model-swap"
        self.env = {**os.environ, "HERMES_BIN": str(hermes), "HERMES_HOME": str(self.home),
                    "FAKE_CALLS": str(self.calls), "FAKE_CACHE": str(self.cache), "PYTHONUTF8": "1"}
        for k in ("TASK_GPU", "JOB_TIMEOUT", "GPU_JOB_LOG"):
            self.env.pop(k, None)

    def wrapper(self) -> list[str]:
        raise NotImplementedError

    def run_job(self, *args, closed_stdout: bool = False):
        cmd = [*self.wrapper(), *args]
        if closed_stdout:
            # The terminal that started the wrapper went away: its stdout is a pipe nobody reads.
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 cwd=self.work, env=self.env)
            p.stdout.close()
            rc = p.wait(timeout=120)
        else:
            rc = subprocess.run(cmd, capture_output=True, cwd=self.work, env=self.env, timeout=120).returncode
        logs = sorted(self.cache.glob("gpu_job_*.log"))
        log = logs[-1].read_text(encoding="utf-8") if logs else ""
        calls = ([json.loads(ln)[1] for ln in self.calls.read_text(encoding="utf-8").splitlines()]
                 if self.calls.exists() else [])
        return rc, log, calls

    def assert_invalid(self, args, why):
        rc, log, calls = self.run_job("auto", "--", *args)
        self.assertEqual(rc, 2, log)
        self.assertIn("RESULT job=INVALID", log)
        self.assertIn(why, log)
        self.assertIn("job NOT run (the LLM was not touched)", log)
        self.assertEqual(calls, [])  # no job-layout, no swap, no after-job
        self.assertFalse((self.cache / "gpu_job.active").exists())

    def common_invalid_jobs(self):
        self.assert_invalid(["cd", "/home/me/ComfyUI"], "shell builtin")
        self.assert_invalid(["cd /mnt/a/ComfyUI && source venv/bin/activate && python main.py"],
                            "ONE argument holding a whole command line")
        self.assert_invalid(["venv/bin/python", "main.py"], "not found")
        self.assert_invalid([sys.executable, "missing.py", "--listen"], "script 'missing.py' not found")

    def assert_valid_run(self, closed_stdout: bool):
        rc, log, calls = self.run_job("auto", "--", sys.executable, "job.py", closed_stdout=closed_stdout)
        self.assertEqual(rc, 0, log)
        for line in ("MODE: asked=auto applied=multi", "FREE ok", "JOB start", "JOBOUT-py",
                     "RESULT job_rc=0", "AFTER-JOB:", "RESULT model=tiny (restore=ok)"):
            self.assertIn(line, log)
        self.assertEqual(calls, ["job-layout", "swap", "after-job"])


@unittest.skipIf(osproc.IS_WIN, "gpu_job.sh is the Linux/WSL wrapper")
class GpuJobSh(_WrapperCase):
    def wrapper(self):
        return ["bash", str(TEMPLATES / "gpu_job.sh")]

    def test_invalid_jobs_do_not_touch_the_llm(self):
        self.common_invalid_jobs()
        self.assert_invalid(["bash", "/mnt/a/ComfyUI/CoMAs/main.py", "--listen"], "runs a Python file with bash")
        self.assert_invalid(["bash", "nope.sh"], "script 'nope.sh' not found")

    def test_valid_jobs_run(self):
        self.assert_valid_run(closed_stdout=False)
        rc, log, _ = self.run_job("keep", "--", "bash", "-c", "cd . && bash job.sh")
        self.assertEqual(rc, 0, log)
        self.assertIn("JOBOUT-sh", log)

    def test_log_survives_a_closed_stdout(self):
        self.assert_valid_run(closed_stdout=True)


class GpuJobPy(_WrapperCase):
    def wrapper(self):
        return [sys.executable, str(TEMPLATES / "gpu_job.py")]

    def test_invalid_jobs_do_not_touch_the_llm(self):
        self.common_invalid_jobs()

    def test_valid_job_runs(self):
        self.assert_valid_run(closed_stdout=False)

    def test_log_survives_a_closed_stdout(self):
        self.assert_valid_run(closed_stdout=True)


if __name__ == "__main__":
    unittest.main()

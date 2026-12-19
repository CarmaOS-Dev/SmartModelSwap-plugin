"""Basalt engine: launch line, flag translation, GPU pin/split, validation and
probes. Nothing is started: HTTP and /proc are faked."""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

import _env  # noqa: F401
import tools
from _env import SandboxCase
from smp import engines
from smp.engines import basalt as basalt_mod
from smp.engines.basalt import BasaltEngine

ECFG = {"bin": "/opt/basalt/bin/basalt", "host": "127.0.0.1", "port": 8090}
ENTRY = {"name": "qwen4-basalt", "engine": "basalt", "gguf": "/models/qwen4.basalt",
         "args": ["--kv", "int8", "-c", "65536", "--temp", "0.6", "--repeat-penalty", "1.05"]}

PROM = """# HELP basalt_requests_running Requests running.
basalt_requests_running{model="qwen4-basalt"} 2
basalt_requests_waiting{model="qwen4-basalt"} 1
basalt_prompt_tokens_total{model="qwen4-basalt"} 1000
basalt_generation_tokens_total{model="qwen4-basalt"} 250
basalt_engine_decode_tokens_total 300
"""


class FakeResp:
    def __init__(self, body: str):
        self.body = body.encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _python_ok(test):
    """The server's Python is found (the machine's own pythons do not matter)."""
    p = mock.patch.object(BasaltEngine, "server_python", return_value=("/py/bin/python", ""))
    p.start()
    test.addCleanup(p.stop)


class TestBasaltEngine(unittest.TestCase):
    def setUp(self):
        self.e = BasaltEngine()
        _python_ok(self)

    def test_registered(self):
        self.assertIs(type(engines.get("basalt")), BasaltEngine)
        d = self.e.describe(ECFG)
        self.assertEqual((d["lifecycle"], d["status"], d["file_based"]), ("process", "beta", True))

    def test_launch_line_translates_managed_flags(self):
        args = self.e.finalize_args(ECFG, ENTRY, ENTRY["args"] + ["--alias", "x", "--port", "1"])
        cmd = self.e.build_cmd(ECFG, ENTRY, args)
        self.assertEqual(cmd[:3], ["/opt/basalt/bin/basalt", "serve", "/models/qwen4.basalt"])
        self.assertEqual(cmd[3:5], ["--python", "/py/bin/python"])   # never Hermes' python from PATH
        self.assertEqual(cmd[5:11], ["--host", "127.0.0.1", "--port", "8090", "--alias", "qwen4-basalt"])
        rest = cmd[11:]
        self.assertEqual(rest, ["--kv", "int8", "--max-context", "65536", "--temperature", "0.6",
                                "--repetition-penalty", "1.05"])

    def test_equals_form_and_ctx_flag(self):
        self.assertEqual(self.e.finalize_args(ECFG, ENTRY, ["--ctx-size=4096"]), ["--max-context=4096"])
        self.assertEqual(tools.model_ctx({"args": ["--max-context", "131072"]}), 131072)

    def test_pin_replaces_gpu_flags(self):
        args = ["--gpu", "0,1", "--gpu-mode", "peer", "--gpu-share=3,1", "--kv", "int8"]
        out = self.e.finalize_args(ECFG, dict(ENTRY, pin_gpu=1), args)
        self.assertEqual(out, ["--kv", "int8", "--gpu", "1"])
        self.assertNotIn("CUDA_VISIBLE_DEVICES", self.e.env({"env": {}}, dict(ENTRY, pin_gpu=1)))

    def test_gpu_split(self):
        self.assertEqual(self.e.gpu_split(ECFG, ENTRY, [], [0, 1]), {0: 1.0})
        self.assertEqual(self.e.gpu_split(ECFG, ENTRY, ["--gpu", "all", "--gpu-mode", "peer"], [0, 1]),
                         {0: 0.5, 1: 0.5})
        self.assertEqual(self.e.gpu_split(ECFG, ENTRY, ["--gpu", "0,1", "--gpu-share", "3,1"], [0, 1]),
                         {0: 0.75, 1: 0.25})
        self.assertIsNone(self.e.gpu_split(ECFG, ENTRY, ["--gpu", "GPU-abc"], [0, 1]))

    def test_validate(self):
        with tempfile.TemporaryDirectory() as d:
            b = os.path.join(d, "basalt")
            with open(b, "w") as f:
                f.write("#!/bin/sh\n")
            os.chmod(b, 0o755)
            ecfg = dict(ECFG, bin=b)
            self.assertTrue(self.e.validate(ecfg, ENTRY, ["--kv", "int8"])["ok"])
            self.assertFalse(self.e.validate(ecfg, dict(ENTRY, gguf="/m/x.gguf"), [])["ok"])
            self.assertFalse(self.e.validate(ecfg, ENTRY, ["--gpu", "0,1"])["ok"])
            self.assertTrue(self.e.validate(ecfg, ENTRY, ["--gpu", "0,1", "--gpu-mode", "split"])["ok"])
            # a checkout folder resolves to bin/basalt
            os.makedirs(os.path.join(d, "co", "bin"))
            os.rename(b, os.path.join(d, "co", "bin", "basalt"))
            self.assertEqual(self.e.binary(dict(ECFG, bin=os.path.join(d, "co"))),
                             os.path.join(d, "co", "bin", "basalt"))
        self.assertFalse(self.e.validate(dict(ECFG, bin="/nope/basalt"), ENTRY, [])["ok"])

    def test_ready_needs_loaded_model(self):
        cases = [({"status": "ok", "loaded": True, "loading": False}, True),
                 ({"status": "ok", "loaded": False, "loading": True}, False),
                 ({"status": "ok", "loaded": True, "loading": True}, False)]
        for health, want in cases:
            with mock.patch.object(basalt_mod, "http_json", lambda url, t=0, h=health: h):
                self.assertEqual(self.e.ready("http://127.0.0.1:8090"), want, health)
        with mock.patch.object(basalt_mod, "http_json", side_effect=OSError("503")):
            self.assertFalse(self.e.ready("http://127.0.0.1:8090"))

    def test_in_flight_and_activity(self):
        with mock.patch.object(basalt_mod.urllib.request, "urlopen", lambda req, timeout=0: FakeResp(PROM)):
            self.assertEqual(self.e.in_flight("http://h:1"), 3)
            self.assertEqual(self.e.activity("http://h:1"), 1550.0)
        with mock.patch.object(basalt_mod.urllib.request, "urlopen", side_effect=OSError):
            self.assertIsNone(self.e.in_flight("http://h:1"))
            self.assertIsNone(self.e.activity("http://h:1"))

    def test_recognises_python_server_process(self):
        argv = ["/home/u/basalt/.venv/bin/python3", "-m", "serve.server", "--engine-bin",
                "/home/u/basalt/bin/basalt", "/m/q.basalt"]
        with mock.patch.object(basalt_mod, "proc_argv", lambda pid: argv), \
                mock.patch("smp.engines.base.proc_argv", lambda pid: argv):
            self.assertTrue(self.e.is_engine_process(123, ECFG))
        other = ["/usr/bin/python3", "-m", "http.server"]
        with mock.patch.object(basalt_mod, "proc_argv", lambda pid: other), \
                mock.patch("smp.engines.base.proc_argv", lambda pid: other), \
                mock.patch("os.readlink", side_effect=OSError):
            self.assertFalse(self.e.is_engine_process(123, ECFG))


class TestBasaltRegistry(SandboxCase):
    def test_build_cmd_through_tools(self):
        data = {"version": 2, "active_engine": "basalt", "engines": {"basalt": ECFG}, "models": [ENTRY]}
        cmd = tools.build_cmd(ENTRY, data)
        self.assertEqual(cmd[1:3], ["serve", "/models/qwen4.basalt"])
        self.assertIn("--max-context", cmd)
        self.assertNotIn("-c", cmd)

    def test_sampling_params_read_and_write_basalt_spelling(self):
        entry = {"args": ["--temperature", "0.4", "--repetition-penalty", "1.2"]}
        p = tools.base_params(entry)
        self.assertEqual((p["temperature"], p["repeat_penalty"]), ("0.4", "1.2"))
        out = tools.apply_params_to_args(entry["args"], {"temperature": "0.9"})
        self.assertEqual(out, ["--temp", "0.9", "--repetition-penalty", "1.2"])  # replaced, not duplicated


# --- the model editor: help, catalogue, form ----------------------------------

SERVE_HELP = """usage: python3 -m serve.server [-h] [--model MODEL]
                               [--kv-pool | --no-kv-pool] [--gpu GPU]

options:
  -h, --help            show this help message and exit
  --kv-pool, --no-kv-pool
                        back every slot's KV cells from one pool
  --vision [MODE|GPU]   image input: off (default), dynamic
  --gpu GPU             the GPUs to use
  --temperature N       default temperature
  --repetition-penalty N
                        default repetition_penalty
  --reasoning-effort {none,low,medium,high,xhigh,max}
                        default reasoning effort
  --lazy                start the API unloaded
"""

ENGINE_HELP = """basalt serve MODEL.basalt [--python PY] [server args...]
    runs the Python server
  --kv fp16|int8       KV storage: int8 codes
                       half the VRAM; default fp16
  --kv nvfp4           4-bit K/V
  --gpu A,B,..|all     the GPUs to use (engine form)
  --max-context N      KV/state capacity (default 8192)
  --top-k N --top-p F --temperature F
  --gap-warnings [N|all] a warning line per decode gap
  --vision             encoded in this process
  --dump-routing PATH  write the routed expert ids
"""


def _fake_info():
    from smp import basalt_help
    from smp.llama_help import HelpInfo
    flags = {"--kv", "--gpu", "--max-context", "--top-k", "--top-p", "--temperature", "--gap-warnings",
             "--vision", "--dump-routing", "--spec"}
    entries = basalt_help.merge(basalt_help.parse_help(SERVE_HELP, "server"),
                                basalt_help.parse_help(ENGINE_HELP, "engine"), flags)
    return basalt_help.with_aliases(HelpInfo(entries, "v0.7.1"), basalt_mod._RENAME)


class TestServerPython(unittest.TestCase):
    def _tree(self, d, venv):
        os.makedirs(os.path.join(d, "bin"))
        b = os.path.join(d, "bin", "basalt")
        open(b, "w").close()
        os.chmod(b, 0o755)
        if venv:
            os.makedirs(os.path.join(d, ".venv", basalt_mod._VENV_PY[0]))
            open(os.path.join(d, ".venv", *basalt_mod._VENV_PY), "w").close()
        return b

    def test_checkout_venv_first(self):
        with tempfile.TemporaryDirectory() as d:
            b = self._tree(d, venv=True)
            py, err = BasaltEngine().server_python({**ECFG, "bin": b})
        self.assertEqual((py, err), (os.path.join(os.path.realpath(d), ".venv", *basalt_mod._VENV_PY), ""))

    def test_first_python_with_the_requirements(self):
        with tempfile.TemporaryDirectory() as d:
            b = self._tree(d, venv=False)
            with mock.patch.object(basalt_mod, "_PY_CANDIDATES", ("/a/python3", "/b/python3")), \
                    mock.patch("os.path.isfile", side_effect=lambda p: p.startswith(("/a/", "/b/")) or p == b), \
                    mock.patch.object(basalt_mod.shutil, "which", return_value="/hermes/python3"), \
                    mock.patch.object(basalt_mod, "_has_modules", side_effect=lambda p, m: p == "/b/python3"):
                self.assertEqual(BasaltEngine().server_python({**ECFG, "bin": b}), ("/b/python3", ""))
            with mock.patch.object(basalt_mod, "_PY_CANDIDATES", ()), \
                    mock.patch.object(basalt_mod.shutil, "which", return_value=None):
                py, err = BasaltEngine().server_python({**ECFG, "bin": b})
        self.assertEqual(py, "")
        self.assertIn(".venv", err)

    def test_validate_fails_before_the_swap_without_a_python(self):
        with tempfile.TemporaryDirectory() as d:
            b = self._tree(d, venv=False)
            with mock.patch.object(BasaltEngine, "server_python", return_value=("", "no Python has ...")):
                r = BasaltEngine().validate({**ECFG, "bin": b}, ENTRY, [])
        self.assertFalse(r["ok"])
        self.assertIn("Python", r["error"])


class TestBasaltEditor(unittest.TestCase):
    def setUp(self):
        _python_ok(self)

    def test_parse_help_both_formats(self):
        info = _fake_info()
        kv = info.entry("--kv")
        self.assertEqual(kv["options"], ["fp16", "int8", "nvfp4"])  # two lines, one flag
        self.assertEqual(info.entry("--no-kv-pool"), info.entry("--kv-pool"))
        self.assertFalse(info.takes_value("--kv-pool"))
        self.assertIsNone(info.takes_value("--vision"))           # [MODE|GPU]: optional value
        self.assertEqual(info.entry("--vision")["section"], "server")  # the server parses it first
        self.assertEqual(info.entry("--gpu")["section"], "server")
        self.assertTrue(info.takes_value("--top-p"))              # several flags on one line
        self.assertEqual(info.entry("--gap-warnings")["placeholder"], "[N|all]")
        self.assertEqual(info.entry("--reasoning-effort")["options"][:2], ["none", "low"])
        self.assertTrue(info.known("--spec"))                     # in --list-flags only
        for smp_flag in ("-c", "--temp", "--repeat-penalty"):     # SMP's spelling, renamed at launch
            self.assertTrue(info.known(smp_flag), smp_flag)

    def test_catalog_statuses_and_extras(self):
        from smp import basalt_help
        cat = basalt_help.catalog(_fake_info())
        by = {p["prefix"]: p for g in cat["groups"] for p in g["parameters"]}
        self.assertEqual(by["--kv"]["status"], "ok")
        self.assertEqual(by["--max-running"]["status"], "unknown")   # not in this fake build
        self.assertEqual(cat["version"], "v0.7.1")
        extra = cat["groups"][-1]["parameters"]
        self.assertIn("--gap-warnings", [p["prefix"] for p in extra])
        for hidden in ("--lazy", "--dump-routing", "--model", "-h"):
            self.assertNotIn(hidden, by)
        unchecked = basalt_help.catalog(None)
        self.assertFalse(unchecked["help_available"])
        self.assertTrue(all(p["status"] == "unchecked" for g in unchecked["groups"] for p in g["parameters"]))

    def test_switch_with_on_off_value_is_one_row(self):
        from smp import cmdline
        info = _fake_info()
        rows = cmdline.args_to_rows(["--kv-pool", "off", "--kv", "int8"], info.takes_value)
        self.assertEqual(rows[0], {"key": "--kv-pool", "value": "off"})   # not a switch + a dropped "off"
        rows = cmdline.args_to_rows(["--no-kv-pool", "--kv", "int8"], info.takes_value)
        self.assertEqual(rows[0], {"key": "--no-kv-pool", "value": None})

    def test_fix_rows(self):
        rows = [{"key": "--kv-pool", "value": "off"}, {"key": "--grammar", "value": "on"},
                {"key": "-np", "value": "4"}, {"key": "--kv", "value": "int8"}]
        fixed, notes = BasaltEngine().fix_rows(rows, _fake_info())
        self.assertEqual(fixed, [{"key": "--no-kv-pool", "value": None}, {"key": "--grammar", "value": None},
                                 {"key": "--max-running", "value": "4"}, {"key": "--kv", "value": "int8"}])
        self.assertEqual(len(notes), 3)

    def test_form(self):
        d = BasaltEngine().describe(ECFG)
        self.assertFalse(d["form"]["mmproj"])
        self.assertIn(".basalt", d["form"]["file_label"])
        self.assertTrue(d["form"]["static_validate"])
        self.assertTrue(engines.get("llamacpp").describe({})["form"]["mmproj"])
        self.assertFalse(engines.get("lmstudio").describe({})["form"]["mmproj"])

    def test_validate_rejects_bare_vision(self):
        with tempfile.TemporaryDirectory() as d:
            b = os.path.join(d, "basalt")
            with open(b, "w") as f:
                f.write("#!/bin/sh\n")
            os.chmod(b, 0o755)
            e = BasaltEngine()
            self.assertFalse(e.validate({**ECFG, "bin": b}, ENTRY, ["--vision", "--idle-sleep", "300"])["ok"])
            self.assertFalse(e.validate({**ECFG, "bin": b}, ENTRY, ["--kv", "int8", "--vision"])["ok"])
            self.assertTrue(e.validate({**ECFG, "bin": b}, ENTRY, ["--vision", "dynamic"])["ok"])
        fixed, _ = e.fix_rows([{"key": "--vision", "value": None}], None)
        self.assertEqual(fixed, [{"key": "--vision", "value": "dynamic"}])

    def test_validate_peer_exclusive_needs_peer_mode(self):
        with tempfile.TemporaryDirectory() as d:
            b = os.path.join(d, "basalt")
            with open(b, "w") as f:
                f.write("#!/bin/sh\n")
            os.chmod(b, 0o755)
            e, ec = BasaltEngine(), {**ECFG, "bin": b}
            base = ["--resident-experts", "--peer-exclusive", "--gpu", "0,1"]
            self.assertFalse(e.validate(ec, ENTRY, base + ["--gpu-mode", "split"])["ok"])
            self.assertFalse(e.validate(ec, ENTRY, ["--peer-exclusive"])["ok"])
            self.assertTrue(e.validate(ec, ENTRY, base + ["--gpu-mode", "peer"])["ok"])

    def test_validate_rejects_lazy(self):
        with tempfile.TemporaryDirectory() as d:
            b = os.path.join(d, "basalt")
            with open(b, "w") as f:
                f.write("#!/bin/sh\n")
            os.chmod(b, 0o755)
            r = BasaltEngine().validate({**ECFG, "bin": b}, ENTRY, ["--lazy"])
        self.assertFalse(r["ok"])
        self.assertIn("--lazy", r["error"])

    def test_import_basalt_serve_line(self):
        from smp import cmdline
        p = cmdline.parse_cmdline("CUDA_DEVICE_ORDER=PCI_BUS_ID ~/basalt/bin/basalt serve /m/q.basalt "
                                  "--kv int8 --max-context 65536")
        self.assertEqual((p["bin"], p["gguf"]), ("~/basalt/bin/basalt", "/m/q.basalt"))
        self.assertEqual(p["args"], ["--kv", "int8", "--max-context", "65536"])
        self.assertEqual(p["env"], {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
        llama = cmdline.parse_cmdline("llama-server -m /m/q.gguf -c 4096")
        self.assertEqual((llama["gguf"], llama["args"]), ("/m/q.gguf", ["-c", "4096"]))

    def test_strip_managed_extra(self):
        from smp import cmdline
        args, dropped = cmdline.strip_managed(["--alias", "x", "--kv", "int8", "--port", "1"],
                                              BasaltEngine.managed_flags)
        self.assertEqual(args, ["--kv", "int8"])
        self.assertEqual(sorted(dropped), ["--alias", "--port"])



class TestEngineSwitch(SandboxCase):
    """A swap from a llama.cpp model to a Basalt one: the active engine follows."""

    def _registry(self, basalt_port):
        import json
        reg = {"version": 2, "active_engine": "llamacpp",
               "engines": {"llamacpp": {"bin": "/x/llama-server", "port": 8080},
                           "basalt": {"bin": "/x/basalt", "port": basalt_port}},
               "models": [{"name": "llm", "engine": "llamacpp", "gguf": "/m/a.gguf", "args": []}, ENTRY]}
        path = self.home / "models.json"
        path.write_text(json.dumps(reg))
        tools.apply_cfg({"models_file": str(path)})
        return path

    def test_same_endpoint_is_required(self):
        self._registry(8090)
        same, url, active = tools.same_endpoint("basalt")
        self.assertEqual((same, url, active), (False, "http://127.0.0.1:8090", "http://127.0.0.1:8080"))
        self._registry(8080)
        self.assertTrue(tools.same_endpoint("basalt")[0])

    def test_activate_engine(self):
        path = self._registry(8080)
        with mock.patch.object(tools, "detect_servers", return_value=[]):
            r = tools.activate_engine("basalt")
        self.assertEqual((r["ok"], r["switched"]), (True, True))
        self.assertEqual(tools.active_engine_id(), "basalt")
        self.assertIn('"active_engine": "basalt"', path.read_text())
        self.assertFalse(tools.activate_engine("basalt")["switched"])   # already active

    def test_activate_refused_while_old_engine_serves(self):
        self._registry(8080)
        running = [{"mode": "smp", "pid": 1, "port": 8080}]
        with mock.patch.object(tools, "detect_servers", return_value=running), \
                mock.patch.object(tools, "describe_server", return_value="llama-server pid 1"):
            r = tools.activate_engine("basalt")
        self.assertFalse(r["ok"])
        self.assertEqual(tools.active_engine_id(), "llamacpp")


CONFIG = """{
  "version": 2,
  "models": [
    {"alias": "orcarouter", "model": "/m/orca.basalt", "gpu": "0,1", "gpu-mode": "peer", "kv": "int8",
     "max-context": 98304, "max-running": 1, "vision": "dynamic", "idle-sleep": 300},
    {"alias": "small", "model": "/m/small.basalt", "kv-pool": false, "gpu": [0, 1], "prefill": 8192}
  ],
  "engine": {"resident-experts": true, "peer-exclusive": true, "prefill": 16384, "mmap-experts": false,
             "control-vector-layer-range": [2, 30], "cors-origin": ["http://a", "http://b"]},
  "server": {"host": "127.0.0.1", "port": 9090}
}"""


class TestBasaltConfigImport(unittest.TestCase):
    def test_first_model_with_engine_section(self):
        from smp import basalt_help
        r = BasaltEngine().parse_import(CONFIG)
        self.assertEqual((r["name"], r["gguf"], r["port"]), ("orcarouter", "/m/orca.basalt", 9090))
        a = r["args"]
        self.assertEqual(a[:2], ["--resident-experts", "--peer-exclusive"])
        self.assertNotIn("--mmap-experts", a)                      # false: nothing
        self.assertEqual(a[a.index("--control-vector-layer-range") + 1:][:2], ["2", "30"])
        self.assertEqual(a.count("--cors-origin"), 2)              # repeatable: the flag again
        self.assertEqual(a[a.index("--max-context") + 1], "98304")
        for managed in ("--alias", "--model", "--host", "--port"):
            self.assertNotIn(managed, a)
        self.assertEqual(len(r["notes"]), 1)                       # the other model is named
        self.assertIn("small", r["notes"][0])
        self.assertTrue(basalt_help.looks_like_config(CONFIG))

    def test_model_picked_by_name_wins_over_engine(self):
        r = BasaltEngine().parse_import(CONFIG, prefer="small")
        a = r["args"]
        self.assertEqual(r["gguf"], "/m/small.basalt")
        self.assertIn("--no-kv-pool", a)                           # negatable switch
        self.assertEqual(a[a.index("--gpu") + 1], "0,1")           # a list of cards: one comma list
        self.assertEqual(a.count("--prefill"), 1)
        self.assertEqual(a[a.index("--prefill") + 1], "8192")      # the model entry wins

    def test_not_a_config_or_refused(self):
        e = BasaltEngine()
        self.assertIsNone(e.parse_import("basalt serve /m/q.basalt --kv int8"))
        with self.assertRaises(ValueError):
            e.parse_import('{"version": 1, "models": [{"model": "/m/q.basalt"}]}')
        with self.assertRaises(ValueError):
            e.parse_import('{"version": 2, "models": [{"model": "/m/q.basalt", "api-key": "x"}]}')
        with self.assertRaises(ValueError):
            e.parse_import('{"version": 2, "models": [ broken')
        self.assertIsNone(engines.get("llamacpp").parse_import(CONFIG))


if __name__ == "__main__":
    unittest.main()

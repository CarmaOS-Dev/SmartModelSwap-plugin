"""The primary did not come back (2026-12-17..20).

1. The release gate asked a Basalt primary for what its last load took: Basalt's expert
   cache fills the free VRAM, so that was "15 GiB of a 16 GiB card", and the idle restore
   waited for it for hours while another program held 1-2 GiB. The gate now asks Basalt
   (`--gpu-plan`) what a start needs; the footprint stays the measured one.
2. Two Hermes profiles ran SMP on the same engine with a state each: one took the other's
   unloads for crashes and loaded models over them. The state is now machine-wide.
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
import tools
from _env import SandboxCase
from smp import osproc
from smp.engines import basalt as basalt_mod
from smp.engines.basalt import BasaltEngine

GIB = 2**30
TEMPLATES = _env.PLUGIN_DIR / "skills" / "smart-model-routing" / "templates"

# The memory section of `basalt --gpu-plan` for the real primary (Basalt 0.8.0), trimmed.
PLAN = {
    "error": "", "devices": "0,1", "mode": "peer",
    "cards": [{"visible": 0, "smi": 0}, {"visible": 1, "smi": 1}],
    "memory": {"verdict": "ram", "cards": [
        {"device": 0, "visible": 0, "role": "main", "free": 14475223040, "used": 13740764820,
         "experts": {"bytes": 9409643776}},
        {"device": 1, "visible": 1, "role": "peer", "free": 5178605568, "used": 4547767576,
         "experts": {"bytes": 4443787008}}]},
}

# The engine runs Basalt with a minimal environment: the fake reads its script from a file.
FAKE_BASALT = textwrap.dedent("""\
    #!{py}
    import json, os, sys
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = json.load(open(os.path.join(here, "fake.json")))
    args = sys.argv[1:]
    with open(os.path.join(here, "plan_calls.jsonl"), "a") as f:
        f.write(json.dumps(args) + "\\n")
    for bad in cfg.get("unknown", []):
        if bad in args:
            print("basalt: error: unknown argument: " + bad, file=sys.stderr)
            sys.exit(2)
    print("some log line")
    print(json.dumps(cfg["plan"]))
""")


class _BasaltPlanCase(SandboxCase):
    def setUp(self):
        super().setUp()
        basalt_mod._plan_cache.clear()
        self.addCleanup(basalt_mod._plan_cache.clear)
        d = Path(self._tmp.name)
        self.bin = d / "basalt"
        self.bin.write_text(FAKE_BASALT.format(py=sys.executable), encoding="utf-8")
        self.bin.chmod(0o755)
        self.model = d / "swift.basalt"
        self.model.write_bytes(b"pack")
        self.calls = d / "plan_calls.jsonl"
        self.fake(PLAN)
        self.eng = BasaltEngine()
        self.ecfg = {"bin": str(self.bin), "host": "127.0.0.1", "port": 8090}
        self.entry = {"name": "Swift", "engine": "basalt", "gguf": str(self.model)}
        self.args = ["--gpu", "0,1", "--gpu-mode", "peer", "--kv", "int8", "--max-context", "98304",
                     "--vision", "dynamic", "--idle-sleep", "300", "--resident-experts",
                     "--ram-reserve-mib", "3072"]

    def fake(self, plan: dict, unknown: tuple = ()) -> None:
        (self.bin.parent / "fake.json").write_text(json.dumps({"plan": plan, "unknown": list(unknown)}))

    def plan_calls(self) -> list[list[str]]:
        if not self.calls.exists():
            return []
        return [json.loads(ln) for ln in self.calls.read_text().splitlines()]


@unittest.skipIf(osproc.IS_WIN, "the fake basalt is a POSIX script")
class BasaltStartFloor(_BasaltPlanCase):
    def test_floor_is_everything_but_the_expert_cache(self):
        floor = self.eng.start_floor(self.ecfg, self.entry, self.args, [0, 1], tools.cache_dir())
        self.assertAlmostEqual(floor[0], (13740764820 - 9409643776) / GIB, places=2)   # ~4.03
        self.assertAlmostEqual(floor[1], (4547767576 - 4443787008) / GIB, places=2)    # ~0.10

    def test_only_engine_memory_flags_reach_the_plan(self):
        self.eng.start_floor(self.ecfg, self.entry, self.args, [0, 1], None)
        argv = self.plan_calls()[0]
        self.assertEqual(argv[:3], ["--gpu-plan", "--model", str(self.model)])
        self.assertEqual(argv[3:], ["--gpu", "0,1", "--gpu-mode", "peer", "--kv", "int8",
                                    "--max-context", "98304"])

    def test_an_unknown_flag_is_dropped_and_the_plan_retried(self):
        self.fake(PLAN, unknown=("--kv",))
        floor = self.eng.start_floor(self.ecfg, self.entry, self.args, [0, 1], None)
        self.assertIsNotNone(floor)
        calls = self.plan_calls()
        self.assertEqual(len(calls), 2)
        self.assertNotIn("--kv", calls[1])
        self.assertNotIn("int8", calls[1])

    def test_cached_in_memory_and_on_disk(self):
        self.eng.start_floor(self.ecfg, self.entry, self.args, [0, 1], tools.cache_dir())
        self.eng.start_floor(self.ecfg, self.entry, self.args, [0, 1], tools.cache_dir())
        self.assertEqual(len(self.plan_calls()), 1)
        basalt_mod._plan_cache.clear()  # another process: the file answers
        self.eng.start_floor(self.ecfg, self.entry, self.args, [0, 1], tools.cache_dir())
        self.assertEqual(len(self.plan_calls()), 1)
        self.assertTrue(list(tools.cache_dir().glob("basalt-plan-*.json")))

    def test_no_floor_when_the_plan_cannot_say(self):
        fixed = self.args + ["--expert-cache", "4000"]  # a fixed cache: the footprint is the need
        self.assertIsNone(self.eng.start_floor(self.ecfg, self.entry, fixed, [0, 1], None))
        self.assertEqual(self.plan_calls(), [])
        self.fake(dict(PLAN, memory=None))  # model not covered
        self.assertIsNone(self.eng.start_floor(self.ecfg, self.entry, self.args, [0, 1], None))
        basalt_mod._plan_cache.clear()
        self.fake(dict(PLAN, error="no CUDA device"))
        self.assertIsNone(self.eng.start_floor(self.ecfg, self.entry, self.args, [0, 1], None))
        missing = dict(self.ecfg, bin=str(self.bin) + "-gone")
        self.assertIsNone(self.eng.start_floor(missing, self.entry, self.args, [0, 1], None))


@unittest.skipIf(osproc.IS_WIN, "the fake basalt is a POSIX script")
class ReleaseGate(_BasaltPlanCase):
    """The gate of 2026-12-19: GPU0 has 14.0 GiB free, the last load took 14.8 GiB."""

    def setUp(self):
        super().setUp()
        self.patch(tools, "model_engine", lambda entry, data=None: (self.eng, self.ecfg))
        self.patch(tools, "launch_args", lambda entry, data=None: list(self.args))
        self.patch(tools, "load_models", lambda: {"models": [self.entry]})
        self.patch(tools, "gpu_holders", lambda exclude_pids=None: [])
        self.patch(tools, "load_vram_profile", lambda: {"Swift": {
            "per_gpu_mib": {"0": 15117, "1": 5936}, "ctx": None,
            "history": [{"per_gpu_mib": {"0": 15117, "1": 5936}, "ctx": None}]}})
        self.patch(tools, "model_ctx", lambda entry: None)
        self.patch(tools, "model_split", lambda entry, gpus, data=None: None)
        self.vram = [{"gpu": 0, "free_mib": 14336, "total_mib": 16311, "used_mib": 1975},
                     {"gpu": 1, "free_mib": 16077, "total_mib": 16311, "used_mib": 234}]

    def test_a_basalt_primary_passes_the_gate_on_its_start_floor(self):
        rc = tools.release_check(self.entry, vram=self.vram)
        self.assertTrue(rc["ok"], rc["summary"])
        self.assertEqual(rc["source"], "planned")
        self.assertIn("GPU0 14.0/4.0 GiB", rc["summary"])

    def test_the_footprint_stays_the_measured_one(self):
        need = tools.model_gpu_need(self.entry, [0, 1])
        self.assertEqual(need["source"], "measured")
        self.assertAlmostEqual(need["per_gpu"][0], 15117 / 1024, places=2)

    def test_without_a_plan_the_gate_is_what_it_was(self):
        self.fake(dict(PLAN, memory=None))
        rc = tools.release_check(self.entry, vram=self.vram)
        self.assertFalse(rc["ok"])
        self.assertEqual(rc["source"], "measured")

    def test_a_card_below_the_floor_still_fails(self):
        vram = [dict(self.vram[0], free_mib=3000), self.vram[1]]
        self.assertFalse(tools.release_check(self.entry, vram=vram)["ok"])


class MachineWideState(SandboxCase):
    def test_a_profile_shares_the_root_state(self):
        root = self.home / ".hermes"
        prof = root / "profiles" / "agente_art"
        prof.mkdir(parents=True)
        self.patch(tools, "hermes_home", lambda: prof)
        self.assertEqual(tools.state_home(), root)
        self.assertEqual(tools.cache_dir(), root / "cache" / "smart-model-swap")

    def test_a_root_with_another_name_needs_its_config(self):
        root = self.home / "hh"
        prof = root / "profiles" / "p"
        prof.mkdir(parents=True)
        self.patch(tools, "hermes_home", lambda: prof)
        self.assertEqual(tools.state_home(), prof)  # not provably a Hermes root
        (root / "config.yaml").write_text("x: 1\n")
        self.assertEqual(tools.state_home(), root)

    def test_the_root_home_is_its_own_state_home(self):
        self.assertEqual(tools.state_home(), self.home)


class WrappersUseTheRootState(SandboxCase):
    """gpu_job's lock and marker must be the ones the plugin reads, from any profile."""

    def _run(self, wrapper: list[str]) -> Path:
        root = self.home / ".hermes"
        prof = root / "profiles" / "agente_art"
        prof.mkdir(parents=True)
        env = {**os.environ, "HERMES_HOME": str(prof), "HERMES_BIN": "false"}
        env.pop("GPU_JOB_LOG", None)
        # an invalid job: the wrapper logs and exits before calling hermes
        subprocess.run([*wrapper, "auto", "--", "cd", "/nowhere"], capture_output=True, env=env, timeout=60)
        return root

    @unittest.skipIf(osproc.IS_WIN, "gpu_job.sh is the Linux/WSL wrapper")
    def test_gpu_job_sh(self):
        root = self._run(["bash", str(TEMPLATES / "gpu_job.sh")])
        self.assertTrue(list((root / "cache" / "smart-model-swap").glob("gpu_job_*.log")))
        self.assertFalse((root / "profiles" / "agente_art" / "cache").exists())

    def test_gpu_job_py(self):
        root = self._run([sys.executable, str(TEMPLATES / "gpu_job.py")])
        self.assertTrue(list((root / "cache" / "smart-model-swap").glob("gpu_job_*.log")))
        self.assertFalse((root / "profiles" / "agente_art" / "cache").exists())


if __name__ == "__main__":
    unittest.main()

"""h_doctor: critical checks gate ok; warnings (swap busy, no VRAM) do not."""
from __future__ import annotations

import json
import unittest

import _env  # noqa: F401
import tools
from _env import SandboxCase


class Doctor(SandboxCase):
    def _stub(self, primary="Primary", bin_ok=True, state="idle", vram=None):
        self.patch(tools, "load_models", lambda: {"models": [{"name": primary}]})
        self.patch(tools, "get_cfg", lambda: {"primary_model": primary,
                                              "guard_tools": True})
        self.patch(tools, "engine_info", lambda data=None: {"id": "llamacpp",
                                                            "bin": "/bin/llama-server",
                                                            "bin_ok": bin_ok})
        self.patch(tools, "read_state", lambda: {"state": state})
        self.patch(tools, "get_vram", lambda: vram or [])

    def test_healthy(self):
        self._stub(vram=[{"index": 0}])
        out = json.loads(tools.h_doctor({}))
        self.assertTrue(out["ok"])
        self.assertTrue(all(c["ok"] for c in out["checks"]))

    def test_missing_engine_bin_is_critical(self):
        self._stub(bin_ok=False, vram=[{"index": 0}])
        out = json.loads(tools.h_doctor({}))
        self.assertFalse(out["ok"])
        self.assertIn("engine_bin", [c["name"] for c in out["checks"]])

    def test_busy_swap_and_no_vram_are_warnings_only(self):
        self._stub(state="swap", vram=[])
        out = json.loads(tools.h_doctor({}))
        self.assertTrue(out["ok"])
        by_name = {c["name"]: c for c in out["checks"]}
        self.assertFalse(by_name["swap_state"]["ok"])
        self.assertEqual(by_name["swap_state"]["severity"], "warning")
        self.assertFalse(by_name["vram"]["ok"])

    def test_unknown_primary_is_critical(self):
        self._stub(primary="Missing", vram=[{"index": 0}])
        self.patch(tools, "load_models", lambda: {"models": [{"name": "Other"}]})
        out = json.loads(tools.h_doctor({}))
        self.assertFalse(out["ok"])

    def test_missing_primary_file_is_critical(self):
        self._stub(vram=[{"index": 0}])
        self.patch(tools, "load_models",
                   lambda: {"models": [{"name": "Primary", "gguf": "/no/such/model.gguf"}]})
        out = json.loads(tools.h_doctor({}))
        self.assertFalse(out["ok"])
        by_name = {c["name"]: c for c in out["checks"]}
        self.assertFalse(by_name["model_files"]["ok"])
        self.assertEqual(by_name["model_files"]["severity"], "critical")

    def test_missing_secondary_file_is_warning_only(self):
        self._stub(vram=[{"index": 0}])
        self.patch(tools, "load_models",
                   lambda: {"models": [{"name": "Primary", "gguf": "/bin/true"},
                                        {"name": "Other", "gguf": "/no/such/model.gguf"}]})
        out = json.loads(tools.h_doctor({}))
        self.assertTrue(out["ok"])
        by_name = {c["name"]: c for c in out["checks"]}
        self.assertFalse(by_name["model_files"]["ok"])
        self.assertEqual(by_name["model_files"]["severity"], "warning")


if __name__ == "__main__":
    unittest.main()

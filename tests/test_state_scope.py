"""state_scope(): the diagnostic behind sms_status's shared-state flag."""
from __future__ import annotations

import unittest
from pathlib import Path

import _env  # noqa: F401
import tools
from _env import SandboxCase


class StateScope(SandboxCase):
    def test_root_home_is_not_shared(self):
        scope = tools.state_scope()
        self.assertEqual(scope["hermes_home"], str(self.home))
        self.assertEqual(scope["state_home"], str(self.home))
        self.assertFalse(scope["shared"])

    def test_profile_under_dot_hermes_is_shared(self):
        root = self.home / ".hermes"
        prof = root / "profiles" / "agente_art"
        prof.mkdir(parents=True)
        self.patch(tools, "hermes_home", lambda: prof)
        scope = tools.state_scope()
        self.assertEqual(scope["hermes_home"], str(prof))
        self.assertEqual(scope["state_home"], str(root))
        self.assertTrue(scope["shared"])

    def test_profile_under_custom_root_with_config_is_shared(self):
        root = self.home / "hh"
        prof = root / "profiles" / "p"
        prof.mkdir(parents=True)
        (root / "config.yaml").write_text("x: 1\n")
        self.patch(tools, "hermes_home", lambda: prof)
        self.assertTrue(tools.state_scope()["shared"])

    def test_profile_without_provable_root_stays_unshared(self):
        prof = self.home / "hh" / "profiles" / "p"
        prof.mkdir(parents=True)
        self.patch(tools, "hermes_home", lambda: prof)
        scope = tools.state_scope()
        self.assertEqual(scope["state_home"], str(prof))
        self.assertFalse(scope["shared"])


if __name__ == "__main__":
    unittest.main()

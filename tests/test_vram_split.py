"""Release gate after the user edits a model's flags: a measurement taken with
another -ts split or a larger context must not keep blocking a model that the
edit made fit (it can never be re-measured if it is never loaded)."""
from __future__ import annotations

import json

import _env  # noqa: F401
import tools
from _env import SandboxCase

GPUS = [0, 1]


class SplitAwareNeed(SandboxCase):
    def setUp(self):
        super().setUp()
        self.entry = {"name": "big", "engine": "llamacpp", "min_free_vram_gb": 27.4,
                      "args": ["-c", "65536", "--device", "CUDA0,CUDA1", "-mg", "0",
                               "-ts", "0.44,0.56"]}
        self.patch(tools, "load_models", lambda: {"models": [self.entry]})

    def profile(self, *rows):
        tools._atomic_json(tools.vram_profile_file(), {"big": {
            "per_gpu_mib": rows[-1]["per_gpu_mib"], "history": list(rows)}})

    def test_split_and_ctx_edit_moves_the_need(self):
        self.profile({"per_gpu_mib": {"0": 15389, "1": 12127}, "ctx": 77824,
                      "split": {"0": 0.498, "1": 0.502}})
        need = tools.model_gpu_need(self.entry, GPUS)
        self.assertEqual(need["source"], "measured-other-split")
        # GPU0 sheds 5.8% at the smaller MiB-per-share (GPU1: 12127/0.502)
        self.assertAlmostEqual(need["per_gpu"][0], (15389 - 12127 / 0.502 * 0.058) / 1024, places=2)
        # GPU1 takes it at the larger one (GPU0: 15389/0.498)
        self.assertAlmostEqual(need["per_gpu"][1], (12127 + 15389 / 0.498 * 0.058) / 1024, places=2)

    def test_smaller_ctx_is_an_upper_bound_not_scaled_up(self):
        self.entry["args"][-1] = "0.498,0.502"
        self.profile({"per_gpu_mib": {"0": 15389, "1": 12127}, "ctx": 77824,
                      "split": {"0": 0.498, "1": 0.502}})
        need = tools.model_gpu_need(self.entry, GPUS)
        self.assertEqual(need["source"], "measured-other-ctx")
        self.assertAlmostEqual(need["per_gpu"][0], 15389 / 1024, places=3)

    def test_larger_ctx_still_floored_by_declared_min(self):
        self.entry["args"][1] = "98304"
        self.entry["args"][-1] = "0.498,0.502"
        self.profile({"per_gpu_mib": {"0": 13000, "1": 12000}, "ctx": 77824,
                      "split": {"0": 0.498, "1": 0.502}})
        need = tools.model_gpu_need(self.entry, GPUS)
        self.assertAlmostEqual(sum(need["per_gpu"].values()), 27.4, places=2)

    def test_same_split_and_ctx_is_measured(self):
        self.entry["args"][-1] = "0.498,0.502"
        self.entry["args"][1] = "77824"
        self.profile({"per_gpu_mib": {"0": 15389, "1": 12127}, "ctx": 77824,
                      "split": {"0": 0.498, "1": 0.502}})
        self.assertEqual(tools.model_gpu_need(self.entry, GPUS)["source"], "measured")

    def test_legacy_rows_without_split_still_match(self):
        self.entry["args"][1] = "77824"
        self.profile({"per_gpu_mib": {"0": 15389, "1": 12127}, "ctx": 77824})
        self.assertEqual(tools.model_gpu_need(self.entry, GPUS)["source"], "measured")

    def test_record_stores_the_split(self):
        self.patch(tools, "find_model", lambda n: self.entry)
        self.patch(tools, "_raise_declared_min", lambda *a: None)
        before = [{"gpu": 0, "used_mib": 1500}, {"gpu": 1, "used_mib": 300}]
        after = [{"gpu": 0, "used_mib": 15500}, {"gpu": 1, "used_mib": 13800}]
        tools.record_vram_profile("big", before, after)
        row = json.loads(tools.vram_profile_file().read_text())["big"]["history"][-1]
        self.assertEqual(row["split"], {"0": 0.44, "1": 0.56})
        self.assertEqual(row["ctx"], 65536)


class RefusalReason(SandboxCase):
    def test_lists_failed_checks(self):
        out = {"ok": False, "error": "preflight failed", "preflight": {"checks": [
            {"check": "gguf exists", "ok": True, "detail": "x"},
            {"check": "heavy GPU processes released", "ok": False, "detail": "GPU0 14.4/15.3 ✗"}]}}
        self.assertEqual(tools.refusal_reason(out),
                         "preflight failed (heavy GPU processes released: GPU0 14.4/15.3 ✗)")

    def test_plain_error_untouched(self):
        self.assertEqual(tools.refusal_reason({"error": "busy"}), "busy")

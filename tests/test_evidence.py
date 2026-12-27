"""Cross-check archived totals without loading a model or accessing private audio."""

from pathlib import Path
import json
import unittest

from lab.plan import DENSE, EXPERT, GIB, LAYERS, SAVING, SLOTS

RESULTS = Path(__file__).resolve().parents[1] / "results"


class EvidenceTest(unittest.TestCase):
    def data(self, name):
        path = RESULTS / (name + ".json")
        if not path.is_file():
            self.skipTest("Optional evidence not available: " + name)
        return json.loads(path.read_text("utf-8-sig"))

    def test_checkpoint_dimensions(self):
        a = self.data("weights")
        self.assertEqual(a["expert_count"], SLOTS)
        self.assertEqual(a["expert_bytes"], EXPERT)
        self.assertEqual(a["tensor_bytes"], DENSE + SLOTS * EXPERT)
        self.assertEqual(a["nonrouted_bytes"], DENSE)
        self.assertEqual(a["compact_nonrouted_bytes"], DENSE - SAVING["compact"])
        self.assertEqual(a["head_bytes_saved"], SAVING["head"])
        self.assertEqual(a["embed_bytes_saved"], SAVING["embed"])
        self.assertEqual(a["expert_bytes_per_step"], LAYERS * 8 * EXPERT)
        self.assertEqual(sum(a["component_bytes"].values()), a["tensor_bytes"])

    def test_simulation_matches_heldout_loader(self):
        replay = self.data("pilot-replay")
        report = self.data("pilot-vs-eval1360")
        self.assertFalse(set(replay["evaluation"]) & set(replay["training"]))
        self.assertEqual({m["id"] for m in report["measurements"]}, set(replay["evaluation"]))
        self.assertEqual(sum(m["frames"] for m in report["measurements"]), replay["test_frames"])
        self.assertEqual(report["cases"], report["trace_equal"])
        self.assertEqual(report["cases"], report["frame_hash_equal"])
        for item in report["measurements"]:
            for stage in ("decode", "prefill"):
                self.assertEqual(item["estimated_" + stage], item["measured_" + stage])
        layer = replay["hot1360_per_layer"]
        self.assertEqual(sum(item["slots"] for item in layer), report["slots"])
        self.assertAlmostEqual(
            sum(item["hit_fraction"] for item in layer) / LAYERS,
            report["traffic"]["predicted_hits"],
        )
        for item in replay["curves"]:
            hits = item["cold_hits"]
            self.assertEqual(item["slots"], LAYERS * item["per_layer"])
            self.assertEqual(max(hits.values()), hits["belady_bypass"])
            for policy, fraction in hits.items():
                self.assertAlmostEqual(
                    (1 - fraction) * item["request_count"] * EXPERT / GIB,
                    item["cold_miss_gib"][policy],
                )

    def test_local_panel_curve(self):
        from lab.ui import read_profile

        self.data("pilot-hot")
        if not (RESULTS.parent / ".local" / "baseline.json").is_file():
            self.skipTest("Local snapshot not available")
        curve = read_profile()
        self.assertIsNotNone(curve)
        report = self.data("pilot-vs-eval1360")
        traffic = report["traffic"]
        self.assertEqual(curve["frames"] * 8 * LAYERS, traffic["requests"])
        self.assertEqual(
            (traffic["requests"] - curve["ranked"][report["slots"]]) * EXPERT,
            traffic["measured_decode"],
        )

    def test_archived_real_loads(self):
        data = self.data("baseline")
        for item in data["runs"].values():
            p = item.get("slot_plan")
            if p is None:
                continue
            self.assertEqual(sum(p["by_layer"]), p["slots"])
            self.assertEqual(p["actual_gpu_expert_bytes"], p["slots"] * EXPERT)
            if p.get("split_storage"):
                self.assertEqual(
                    p["actual_cpu_expert_bytes"] + p["actual_gpu_expert_bytes"], SLOTS * EXPERT
                )
            if "decode_requests" in item:
                self.assertAlmostEqual(
                    1 - item["staged_bytes"]["decode"] / EXPERT / item["decode_requests"],
                    item["decode_hit_fraction"],
                )

    def test_disjoint_storage_against_duplicated_banks(self):
        diff = self.data("eval1360-vs-split1360")
        n = len(diff["measurements"])
        self.assertGreater(n, 0)
        for field in ("cases", "finish_equal", "frame_hash_equal", "trace_equal", "pcm_equal"):
            self.assertEqual(diff[field], n, field)
        runs = self.data("baseline")["runs"]
        if not {"eval1360", "split1360"} <= runs.keys():
            self.skipTest("Paired run summaries not retained")
        before, after = runs["eval1360"], runs["split1360"]
        self.assertEqual(before["slot_plan"]["by_layer"], after["slot_plan"]["by_layer"])
        self.assertEqual(before["staged_bytes"], after["staged_bytes"])
        self.assertTrue(after["slot_plan"]["split_storage"])

    def test_paired_decoder(self):
        baseline = self.data("codec-full")
        candidate = self.data("codec-decode")
        diff = self.data("codec-diff")
        self.assertEqual(diff["mismatches"], [])
        self.assertEqual(diff["cases"], len(baseline["cases"]))
        self.assertEqual(
            sum(candidate["layout"]["removed"].values()),
            baseline["layout"]["loaded"] - candidate["layout"]["loaded"],
        )
        for ref, actual in zip(baseline["cases"], candidate["cases"], strict=True):
            for field in ("id", "frames", "samples", "frame_hash", "pcm_hash"):
                self.assertEqual(ref[field], actual[field])
            self.assertEqual(actual["samples"], actual["frames"] * 2048)

    def test_budget_series(self):
        from lab.plan import plan

        report = self.data("slot-series")
        for row in report["rows"]:
            choice = None if row["setting"] == "auto" else int(row["setting"])
            p = plan(row["budget_gib"], row["variant"], choice)
            self.assertEqual(p.slots, row["slots"])
            self.assertEqual(row["gpu_expert_bytes"] + row["cpu_expert_bytes"], SLOTS * EXPERT)
            self.assertEqual(row["trace_equal"], row["cases"])
            all_misses = row["frames_each"] * 8 * LAYERS * EXPERT / GIB
            self.assertAlmostEqual(
                row["decode_gib_each"], all_misses * (1 - row["decode_hit_fraction"])
            )

    def test_preview_on_same_frames(self):
        diff = self.data("preview_full-vs-preview_decode")
        self.assertEqual(diff["mismatches"], [])
        for mode in ("full", "decode"):
            result = diff[mode]
            self.assertEqual(diff["trials"], len(result["first_pcm_s"]))
            self.assertAlmostEqual(result["preview_audio_s"], 8 * 2048 / 44100)
            for first, finished in zip(result["first_pcm_s"], result["total_s"], strict=True):
                self.assertTrue(0 < first < finished)

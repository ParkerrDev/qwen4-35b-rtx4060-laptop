import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ask_document
import bench
import followup
import format_bench as fmt
import prefix_bench as prefix
import report


class OutputStudy(unittest.TestCase):
    def test_schedule_matches_records(self):
        counts = {"pilot": 56, "fresh": 120, "quick": 120, "validation": 160}
        for stage, want in counts.items():
            path = fmt.DATA / f"{stage}.jsonl"
            self.assertEqual(len(fmt.read_rows(stage, path)), want)
            for _, case, _ in fmt.schedule(stage):
                expected = case["expected"]
                text = json.dumps(expected) if case["test"] == "json" else expected
                self.assertTrue(bench.validate(case, text))
        summary = [
            r
            for r in fmt.summary("validation", fmt.DATA / "validation.jsonl")
            if r["category"] == "all"
        ]
        self.assertEqual(
            [(r["passed"], r["unfenced"]) for r in summary], [(73, 50), (78, 76)]
        )

    def test_crossover(self):
        arms = {}
        for trial, c, m in fmt.schedule("validation"):
            arms.setdefault((trial, c["name"]), []).append(m)
        for c in fmt.cases("validation"):
            self.assertEqual(arms[0, c["name"]], arms[1, c["name"]][::-1])
        self.assertEqual(fmt.options(6, "json"), ("low", fmt.RULE))
        self.assertEqual(fmt.options(6, "python"), ("off", fmt.SHORT))

    def test_no_answer_storage_and_fence_check(self):
        case = {"category": "python", "expected": "x = 11", "test": "python"}
        with patch.object(
            fmt, "request", return_value=({"finish": "stop"}, "```python\nx=11\n```")
        ):
            result = fmt.run_one(8082, 0, case, 6)
        self.assertTrue(result["passed"])
        self.assertFalse(result["raw_pass"])
        self.assertNotIn("x=11", json.dumps(result))
        with patch.object(fmt, "request", return_value=({"finish": "length"}, "x=11")):
            self.assertFalse(fmt.run_one(8082, 0, case, 6)["passed"])

    def test_reject_partial_results(self):
        with tempfile.TemporaryDirectory() as root:
            f = Path(root) / "partial.jsonl"
            f.write_text("")
            with self.assertRaises(ValueError):
                fmt.read_rows("fresh", f)
            with self.assertRaises(ValueError):
                list(prefix.summary(f, "short"))


class PrefixStudy(unittest.TestCase):
    def test_characters_and_request(self):
        doc = "noël 🪴\n水"
        payload = ask_document.fields(doc, "which?")
        self.assertEqual(payload["strata_prefix"], {"message": 0, "chars": len(doc)})
        self.assertEqual(payload["messages"][0]["content"], doc + "\n\nwhich?")
        self.assertNotIn("strata_prefix", ask_document.fields(doc, "which?", False))
        with self.assertRaises(ValueError):
            ask_document.fields(" ", "q")

    def test_no_primed_first_turn(self):
        for stage in prefix.STAGES:
            path = prefix.DATA / f"{stage}.jsonl"
            rows = list(prefix.summary(path, stage))
            self.assertEqual(len(rows), 6)
            if stage in ("short", "long", "long-repeat"):
                self.assertTrue(
                    all(row["cached"] == 0 for row in rows if row["phase"] == "first")
                )
                pairs = {}
                for block, mode, i, text, code, params in prefix.schedule(stage):
                    self.assertEqual("strata_prefix" in params, mode == "pinned")
                    pairs.setdefault((block, i), []).append((text, code))
                for (a, c), (b, d) in pairs.values():
                    self.assertNotEqual(a, b)
                    self.assertEqual((a[5:], c), (b[5:], d))

    def test_lookup_measurements(self):
        for profile, tps in [("chain3-observed", 122.83), ("chain3-lookup4", 129.42)]:
            rows = followup.ledger(profile)
            self.assertEqual(next(report.breakdown(profile, rows))["tok_s"], tps)
        self.assertEqual(followup.combined()[0]["tok_s"], 128.0)

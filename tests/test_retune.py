import json
import tempfile
import unittest
from pathlib import Path

import bench
import report
import retune
import scorecard
import serve


class Retune(unittest.TestCase):
    def test_vocabulary(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)
            models = run / "weights"
            serve.link_short_head(models, run)
            folder = run / "mtp-short"
            self.assertEqual(
                (folder / "draft_vocab.bin").readlink(),
                models / "qwen4-35b-a3b-geode-q4i/mtp/draft_vocab.bin",
            )
            self.assertEqual(
                (folder / "experts.bin").readlink(),
                models / "qwen4-chaintuned/strata-v5/experts.bin",
            )
            self.assertEqual(len(list(folder.iterdir())), 5)

    def test_reports(self):
        for name, rows in (
            ("runs", retune.summaries()),
            ("pooled", list(retune.pooled())),
        ):
            self.assertEqual(
                report.table(rows), (retune.DATA / (name + ".csv")).read_text()
            )
        self.assertTrue(
            all(s["cold_ok"] and s["cold_s"] > 0 for s in retune.summaries())
        )

    def test_no_missing_or_double_counted_rows(self):
        starts, groups = retune.records()
        self.assertEqual(len({s["run"] for s in starts}), len(starts))
        for rows in groups.values():
            self.assertTrue(all(r["dms"] > 0 and r["wall"] > 0 for r in rows))
            self.assertEqual(sum(r["case"] in report.CASES for r in rows), 15)

    def test_scorecard_from_raw(self):
        scores = list(scorecard.comparison())
        self.assertEqual(
            report.table(scores), (retune.DATA / "scorecard.csv").read_text()
        )
        self.assertTrue(any(r["eligible"] for r in scores))
        for r in scores:
            if r["eligible"]:
                self.assertGreaterEqual(r["weakest_ratio_pct"], 100)
                self.assertLessEqual(r["cold_max_s"], 10)
                self.assertGreaterEqual(r["full_sampled_suites"], 3)

    def test_holdout(self):
        tasks = list(bench.tasks("holdout"))
        self.assertEqual(len(tasks), 12)
        for *_, check in tasks:
            expected = check["expected"]
            self.assertTrue(
                bench.validate(
                    check,
                    expected if isinstance(expected, str) else json.dumps(expected),
                )
            )
            self.assertFalse(bench.validate(check, "unrelated answer"))
        rows = report.read(retune.DATA / "holdout.jsonl")
        for name in ("baseE", "lazyC", "baseF", "seenC"):
            self.assertCountEqual(
                [r["case"] for r in rows if r["run"] == name], [t[0] for t in tasks]
            )

    def test_balanced_index(self):
        rates = {
            key: {"tok_s": 100, "wall_s": 10, "requests": 10} for key in scorecard.CASES
        }
        self.assertEqual(scorecard.score(rates, rates), (100, 100))
        faster = {key: {"tok_s": 200, "wall_s": 5, "requests": 10} for key in rates}
        overall, worst = scorecard.score(faster, rates)
        self.assertAlmostEqual(overall, 200)
        self.assertAlmostEqual(worst, 200)
        faster["short"]["wall_s"] = 12
        self.assertLess(scorecard.score(faster, rates)[1], 100)
        self.assertFalse(scorecard.eligible([], {}, {}))

    def test_tools_and_context(self):
        rows = report.read(retune.DATA / "context.jsonl")
        for name in ("wideB", "lazyC", "seenC"):
            run = [r for r in rows if r["run"] == name]
            self.assertEqual(
                [r["case"] for r in run],
                ["recall", "recall", "tool", "image", "recall", "tool"],
            )
            self.assertEqual(run[-2]["prompt"] + run[-2]["cached"], 125347)
            self.assertTrue(
                all(isinstance(r.get("ok", r.get("tool_ok")), bool) for r in run)
            )

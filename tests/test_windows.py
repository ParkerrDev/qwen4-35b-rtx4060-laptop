import unittest
from unittest.mock import patch

import loading
import report
import window_bench


class GraphPreparation(unittest.TestCase):
    def test_tables(self):
        for name, rows in (
            ("runs", window_bench.runs()),
            ("pooled", window_bench.pooled()),
            ("all-controls", loading.controls(window_bench.archive())),
        ):
            self.assertEqual(
                report.table(list(rows)),
                (window_bench.ROOT / (name + ".csv")).read_text(),
            )

    def test_fresh_runs_and_settings(self):
        data = list(window_bench.archive())
        self.assertEqual(len(data), 8)
        self.assertEqual(sum(len(rows) for _, rows in data), 152)
        for (a, _), (b, _) in zip(data[::2], data[1::2], strict=True):
            self.assertNotEqual(a["profile"], b["profile"])
        for i, rows in data:
            self.assertEqual(i["resident"], 0)
            self.assertEqual(i["warmup_ms"] == 0, i["profile"] == "ondemand")
            if len(rows) > 1:
                self.assertEqual(
                    [r["case"] for r in rows[:3]], ["cold", "warm", "edit"]
                )
        summary = list(loading.controls(window_bench.archive()))
        self.assertEqual(summary[0]["starts"], 21)
        self.assertEqual(summary[0]["requests"], 165)
        self.assertEqual(summary[-1]["requests"], 88)

    def test_reject_invalid_metadata(self):
        read = report.read
        for change in ({"warmup_ms": 100}, {"resident": 4096}, {"profile": "control"}):
            index = read(window_bench.ROOT / "index.jsonl")
            index[0].update(change)
            with (
                patch.object(
                    report,
                    "read",
                    side_effect=lambda p, index=index: (
                        index if p.name == "index.jsonl" else read(p)
                    ),
                ),
                self.assertRaises(ValueError),
            ):
                list(window_bench.archive())

    def test_published_results_and_checks(self):
        summary = list(window_bench.runs())
        checked = [(r["checks"], r["missed"]) for r in summary if r["checks"]]
        self.assertEqual(checked, [("17/20", "arithmetic,filter,chinese")] * 2)
        self.assertEqual(
            [r["first_three_s"] for r in summary if r["first_three_s"]],
            [13.046, 12.770, 15.334, 13.799],
        )
        mixed = [
            (r["profile"], r["within_target"], r["tok_s"])
            for r in window_bench.pooled()
            if r["category"] == "mixed"
        ]
        self.assertEqual(mixed, [("control", 0, 126.34), ("ondemand", 2, 125.91)])

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import bench
import report
import serve


def render(name):
    return serve.profile(name, Path("a path"), Path("weights"), Path("run"), 8090)


class Profiles(unittest.TestCase):
    def test_only_two_changes(self):
        config = render("lookup16")
        self.assertEqual(config["args"][-2:], ["--lookup-max-t", "16"])
        self.assertFalse(config["vision"]["preload"])
        del config["args"][-2:]
        config["vision"]["preload"] = True
        self.assertEqual(config, render("original"))

    def test_preserved_settings(self):
        for name in serve.PROFILES:
            cfg = render(name)
            self.assertEqual((cfg["host"], cfg["port"]), ("127.0.0.1", 8090))
            self.assertNotIn("$", json.dumps(cfg))
            self.assertTrue(cfg["exe"].startswith("a path/"))
            args = cfg["args"]
            for flag, value in [
                ("--max-context", "131072"),
                ("--kv", "int8"),
                ("--prefill", "4096"),
                ("--vram-reserve-mib", "700"),
            ]:
                self.assertEqual(args[args.index(flag) + 1], value)
            self.assertIn("Q4_K_M-00002", args[args.index("--ple-gguf") + 1])
            self.assertEqual(cfg["plan"]["spec"], 6 if name == "df6" else 2)

    def test_benchmark_inputs(self):
        self.assertEqual(len(list(bench.tasks("warm"))), 18)
        self.assertEqual(len(list(bench.tasks("sampled"))), 8)
        for *_, check in bench.tasks("checks"):
            target = check["expected"]
            answer = target if isinstance(target, str) else json.dumps(target)
            self.assertTrue(bench.validate(check, answer))
            self.assertFalse(bench.validate(check, "Incorrect output"))

    def test_cold_requires_unloaded_model(self):
        with patch.object(
            bench, "api", return_value={"live": {"state": "idle", "queued": 0}}
        ) as api:
            with self.assertRaises(RuntimeError):
                bench.trial(8082, *next(bench.tasks("cold")))
            api.assert_called_once_with(8082, "metrics")

    def test_mixed_excludes_extra_cases(self):
        rows = list(report.published())
        results = {(r["profile"], r["category"]): r for r in rows}
        for key, expected in (("Original", 118.91), ("Lookup 16", 120.00)):
            row = results[key, "mixed"]
            self.assertEqual(row["requests"], 30)
            self.assertEqual(row["tok_s"], expected)
            self.assertEqual(results[key, "sampled"]["requests"], 8)
        self.assertEqual(
            report.table(rows), (report.RESULTS / "summary.csv").read_text()
        )
        chart = report.chart(rows)
        ET.fromstring(chart)
        self.assertEqual(chart, (report.RESULTS / "throughput.svg").read_text())

    def test_weighted_decode(self):
        rows = [
            {"dms": 1000, "tps": 10, "wall": 2, "out": 15, "draft": 0, "accepted": 0},
            {"dms": 3000, "tps": 30, "wall": 4, "out": 90, "draft": 12, "accepted": 6},
        ]
        result = report.summarize(rows)
        self.assertEqual(result["tok_s"], 25)
        self.assertEqual(result["wall_s"], 6)
        self.assertEqual(result["accept_pct"], 50)

    def test_traces(self):
        cold = report.read(report.RAW / "cold.jsonl")
        self.assertTrue(all(r["ok"] and r["ctx"] == 131072 for r in cold))
        long = report.read(report.RAW / "long.jsonl")
        self.assertEqual(long[-1]["cached"] + long[-1]["prompt"], 125347)
        self.assertTrue(all(r["ok"] for r in long))
        self.assertEqual(
            len((serve.CONFIG / "SHA256SUMS").read_text().splitlines()), 21
        )

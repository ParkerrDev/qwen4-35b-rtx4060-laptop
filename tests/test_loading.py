import hashlib
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import ahead
import build_reader
import loading
import report
import serve
import threshold
import window_bench


class StartupTrials(unittest.TestCase):
    def test_summaries_match_trials(self):
        table = list(loading.summarize())
        self.assertEqual(report.table(table), (loading.ROOT / "runs.csv").read_text())
        self.assertEqual(len(table), 14)
        self.assertEqual(
            [r["reply_s"] for r in table if r["reused_arena"]], [6.315, 5.568, 5.784]
        )
        self.assertEqual(
            [
                r["reply_s"]
                for r in table
                if r["expert_file_cached_bytes"] == 0 and r["reader"] == "control"
            ],
            [10.328, 10.326],
        )
        self.assertEqual(
            report.table(threshold.archived()),
            (loading.ROOT / "thresholds.csv").read_text(),
        )

    def test_invalid_data(self):
        data = report.read(loading.ROOT / "repeat.jsonl")
        for invalid in (
            data[:-1],
            data + data[:1],
            data[::-1],
            [dict(data[0], dms=-1), *data[1:]],
        ):
            with self.assertRaises(ValueError):
                list(threshold.summary("repeat", invalid))
        bad = report.read(loading.ROOT / "index.jsonl")
        bad[-1]["reused_arena"] = False
        read = report.read
        with (
            patch.object(
                report,
                "read",
                side_effect=lambda p: bad if p.name == "index.jsonl" else read(p),
            ),
            self.assertRaises(ValueError),
        ):
            list(loading.archive())

    def test_balanced_prompts(self):
        for panel in ("repeat", "pcie", "validation"):
            trials = list(threshold.schedule(panel))
            groups = {g for e, g, task in trials}
            baseline = None
            for gate in groups:
                prompts = sorted(
                    (t[0], t[1], t[2], t[3]) for _, g, t in trials if g == gate
                )
                self.assertEqual(len(prompts), len(set(prompts)))
                if baseline is not None:
                    self.assertEqual(prompts, baseline)
                baseline = prompts
        self.assertEqual(len(list(threshold.schedule("validation"))), 48)

    def test_all_public_requests_safe(self):
        fields = {
            "gate",
            "epoch",
            "cpu_wait",
            "run",
            "profile",
            "suite",
            "case",
            "i",
            "wall",
            "prompt",
            "cached",
            "pms",
            "out",
            "dms",
            "tps",
            "draft",
            "accepted",
            "hash",
            "finish",
            "ok",
            "passed",
            "patch",
            "tool_ok",
            "retained",
            "arena_bytes",
        }
        for path in (*loading.ROOT.glob("*.jsonl"), *window_bench.ROOT.glob("*.jsonl")):
            for row in report.read(path):
                if path.stem == "index":
                    self.assertNotIn("/home/", json.dumps(row))
                else:
                    self.assertTrue(set(row) <= fields)
                    self.assertIsInstance(row["prompt"], int)
                    self.assertRegex(row["hash"], r"^[0-9a-f]{14}$")

    def test_arena_lifetime_and_capacity(self):
        config = {"args": []}
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(serve.shutil, "disk_usage") as usage,
        ):
            root = Path(d)
            with ExitStack() as stack:
                usage.return_value.free = 1000
                with self.assertRaises(ValueError):
                    serve.retain_experts(config, stack, root)
                self.assertEqual(config["args"], [])
                usage.return_value.free = 24 << 30
                serve.retain_experts(config, stack, root)
                flag, location = config["args"]
                self.assertEqual(flag, "--shared-expert-arena")
                arena = Path(location)
                self.assertEqual(arena.parent.stat().st_mode & 0o077, 0)
                arena.write_bytes(b"test")
            self.assertFalse(arena.parent.exists())

    def test_short_block_and_manifest_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "experts.bin"
            f.write_bytes(b"abcdxyz")
            with f.open("rb") as stream:
                ahead.read_range(stream.fileno(), 0, 7)
                with self.assertRaises(OSError):
                    ahead.read_range(stream.fileno(), 0, 8)
            with self.assertRaises(ValueError):
                build_reader.manifest(f)
            with (
                patch.object(build_reader, "SIZE", 7),
                patch.object(build_reader, "BLOCK", 4),
                patch.object(
                    build_reader, "EXPECTED", hashlib.sha256(b"abcdxyz").hexdigest()
                ),
            ):
                self.assertEqual(
                    build_reader.manifest(f),
                    [hashlib.sha256(b).hexdigest() for b in (b"abcd", b"xyz")],
                )
                f.write_bytes(b"abcdxy0")
                with self.assertRaises(ValueError):
                    build_reader.manifest(f)

    def test_public_launcher_first_and_second(self):
        first, second = report.read(loading.ROOT / "retention.jsonl")
        self.assertEqual([first["retained"], second["retained"]], [False, True])
        self.assertEqual(first["hash"], second["hash"])
        self.assertTrue(first["ok"] and second["ok"])
        self.assertEqual([first["wall"], second["wall"]], [12.573, 6.209])
        self.assertEqual(first["arena_bytes"], 18_121_330_704)

    def test_aggregate_includes_all_controls(self):
        data = list(loading.controls())
        self.assertEqual(
            report.table(data), (loading.ROOT / "all-controls.csv").read_text()
        )
        self.assertEqual(
            [(r["at_most_10s"], r["starts"]) for r in data], [(11, 17)] * 7
        )
        counts = {r["category"]: r["requests"] for r in data}
        self.assertEqual((counts["mixed"], counts["sampled"]), (135, 72))

    def test_reader_rejects_changed_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            exe = root / "strata"
            manifest = root / "blocks.sha256"
            with self.assertRaises(ValueError):
                serve.verified_reader(root)
            exe.write_bytes(b"test")
            (root / "binary.sha256").write_text(hashlib.sha256(b"test").hexdigest())
            manifest.write_bytes(b"abc")
            with patch.object(
                build_reader, "MANIFEST_SHA256", hashlib.sha256(b"abc").hexdigest()
            ):
                self.assertEqual(serve.verified_reader(root), exe)
                manifest.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    serve.verified_reader(root)
                manifest.write_bytes(b"abc")
                exe.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    serve.verified_reader(root)

    def test_paired_validation(self):
        rows = report.read(loading.ROOT / "validation.jsonl")
        stats = list(threshold.paired(rows))
        self.assertEqual(report.table(stats), (loading.ROOT / "paired.csv").read_text())
        check = stats[-1]
        self.assertEqual(
            (check["wins_035"], check["wins_085"], check["ties"]), (0, 3, 9)
        )
        self.assertEqual(check["p_two_sided"], 0.25)
        for r in rows:
            r["wall"] = 1
        self.assertEqual(next(threshold.paired(rows))["p_two_sided"], 1)

    def test_short_reply_hash(self):
        replies = [rows[0] for _, rows in loading.archive()]
        replies.extend(report.read(loading.ROOT / "retention.jsonl"))
        self.assertEqual(len(replies), 16)
        self.assertEqual(
            {r["hash"] for r in replies}, {hashlib.sha256(b"63").hexdigest()[:14]}
        )

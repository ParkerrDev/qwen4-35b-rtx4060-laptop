import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_lab
import policy
import report
import serve


def reference():
    return serve.profile(
        "chain3-observed", Path("build"), Path("weights"), Path("run"), 8082
    )


class Policies(unittest.TestCase):
    def test_rebuild_from_exact_suites(self):
        archive = list(policy.archive())
        rows = [policy.measurements(*item) for item in archive]
        self.assertEqual(report.table(rows), (policy.ROOT / "runs.csv").read_text())
        self.assertTrue(
            all(r["cold_answer"] and r["tools_ok"] and r["recall_ok"] for r in rows)
        )
        for item, data in archive:
            answers = [r for r in data if "passed" in r]
            self.assertEqual(
                len(answers), 20 if item["mode"] in ("full", "capacity") else 0
            )
            if "projection_sha256" in item:
                self.assertEqual(item["mode"], "full")
                self.assertEqual(len(item["projection_sha256"]), 64)
                if item["profile"] == "q4":
                    self.assertEqual(item["projection_sha256"], build_lab.REFERENCE)

    def test_seven_unchanged_controls(self):
        pooled = {r["category"]: r for r in policy.live_profiles()}
        mixed = pooled["mixed"]
        self.assertEqual(mixed["requests"], 105)
        self.assertEqual(mixed["tok_s"], 127.06)
        self.assertEqual(mixed["cold_passes"], 7)
        self.assertEqual(mixed["cold_median_s"], 8.791)
        self.assertEqual(mixed["cold_max_s"], 9.528)
        self.assertEqual(pooled["sampled"]["requests"], 56)
        self.assertEqual(pooled["sampled"]["tok_s"], 108.14)
        self.assertEqual(
            max(policy.measurements(*a)["mixed"] for a in policy.archive()), 132.86
        )

    def test_failed_validation(self):
        item, rows = next(policy.archive())
        for invalid in (
            rows[:-1],
            rows + rows[:1],
            rows[::-1],
            [dict(rows[0], dms=0), *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                policy.checked(invalid, item["profile"], item["name"], item["mode"])

    def test_only_policy_changes(self):
        for name, settings in serve.POLICIES.items():
            config = reference()
            serve.apply_policy(config, name)
            self.assertEqual({k: config["env"].pop(k) for k in settings}, settings)
            if name == "cost4":
                i = config["args"].index("--spec") + 1
                self.assertEqual(config["args"][i], "4")
                self.assertEqual(config["plan"]["spec"], 4)
                config["args"][i] = "3"
                config["plan"]["spec"] = 3
            self.assertEqual(config, reference())

    def test_projection_rejects_changed_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            binary = root / "strata"
            binary.write_bytes(b"example")
            (root / "binary.sha256").write_text(build_lab.digest(binary))
            raw = root / "runtime.q4"
            raw.write_bytes(bytes(2048 * 64 * 18))
            with self.assertRaisesRegex(ValueError, "Wrong v5"):
                serve.projection(reference(), root, None)
            with patch.object(build_lab, "REFERENCE", build_lab.digest(raw)):
                cfg = reference()
                serve.projection(cfg, root, None)
                self.assertEqual(cfg["exe"], str(binary))
                self.assertEqual(cfg["env"]["STRATA_LAB_FC_REFERENCE"], str(raw))
                self.assertEqual(cfg["env"]["STRATA_LAB_FC_REPLACEMENT"], str(raw))
                other = root / "short.q4"
                other.write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "2048 by 2048"):
                    serve.projection(reference(), root, other)
                binary.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "binary changed"):
                    serve.projection(reference(), root, None)

    def test_no_raw_answers_in_ledger(self):
        for item, rows in policy.archive():
            self.assertNotIn("/home/", json.dumps(item))
            for r in rows:
                self.assertIsInstance(r["prompt"], int)
                self.assertFalse(
                    set(r)
                    & {
                        "answer",
                        "content",
                        "messages",
                        "text",
                        "reasoning",
                        "prompt_text",
                    }
                )

    def test_live_recheck(self):
        for name, suites in [
            ("verifyLive", ("checks", "holdout")),
            ("contextLive", ("long",)),
        ]:
            data = report.read(policy.ROOT / f"{name}.jsonl")
            expected = [
                (stage, *task[:2])
                for stage in suites
                for task in policy.bench.tasks(stage)
            ]
            self.assertEqual([(r["suite"], r["case"], r["i"]) for r in data], expected)
            if name == "verifyLive":
                self.assertEqual(
                    [r["case"] for r in data if not r["passed"]],
                    ["arithmetic", "filter", "chinese"],
                )
            else:
                self.assertTrue(all(r.get("ok", r.get("tool_ok")) for r in data))
                self.assertEqual(max(r["prompt"] + r["cached"] for r in data), 125347)
        for name, elapsed in [("launch", 12.052), ("restartLive", 10.941)]:
            (row,) = report.read(policy.ROOT / f"{name}.jsonl")
            self.assertEqual(row["case"], "cold")
            self.assertTrue(row["ok"])
            self.assertEqual(row["wall"], elapsed)

    def test_read_ahead_ledger(self):
        import cold_bench

        data = report.read(cold_bench.LEDGER)
        rows = list(cold_bench.summary(data))
        self.assertEqual([r["correct"] for r in rows], [1, 4, 4])
        self.assertEqual(len({r["hash"] for r in data}), 1)
        with self.assertRaises(ValueError):
            list(cold_bench.summary(data[:-1]))
        with self.assertRaises(ValueError):
            list(cold_bench.summary([*data[:1], *reversed(data[1:])]))

    def test_readers_do_not_rewrite_weights_or_requests(self):
        import cold_bench

        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "sample"
            file.write_bytes(b"abcd" * 300000)
            payload = {"test": 123}
            with patch.object(
                cold_bench.bench, "api", return_value={"ok": True}
            ) as api:
                result = cold_bench.send_with_readers([file], 8082, "test", payload)
                api.assert_called_once_with(8082, "test", payload)
                self.assertTrue(result["ok"])
            self.assertEqual(file.read_bytes(), b"abcd" * 300000)
            with self.assertRaises(EOFError):
                cold_bench.read_span(file, 0, file.stat().st_size + 1)

    def test_all_control_starts(self):
        result = policy.starts()
        self.assertEqual((result["at_most_10s"], result["starts"]), (11, 13))
        self.assertEqual((result["min_s"], result["max_s"]), (6.825, 10.941))

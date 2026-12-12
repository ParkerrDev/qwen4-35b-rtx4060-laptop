"""Audit cold startup and the next requests when verification graphs are built on demand."""

import argparse
from statistics import median

import loading
import policy
import report

ROOT = report.RESULTS / "windows"
ORDER = [
    ("winA", "ondemand", "cold"),
    ("winB", "control", "speed"),
    ("winC", "control", "cold"),
    ("winD", "ondemand", "speed"),
    ("winE", "control", "cold"),
    ("winF", "ondemand", "full"),
    ("winG", "ondemand", "cold"),
    ("winH", "control", "full"),
]


def archive():
    index = report.read(ROOT / "index.jsonl")
    if [(i["name"], i["profile"], i["mode"]) for i in index] != ORDER:
        raise ValueError("Unexpected verification experiment")
    for item in index:
        name, profile, mode = item["name"], item["profile"], item["mode"]
        rows = report.read(ROOT / (name + ".jsonl"))
        if mode != "cold":
            policy.checked(rows, profile, name, mode)
        elif len(rows) != 1:
            raise ValueError("Expected one request")
        r = rows[0]
        if (
            (r["run"], r["profile"], r["case"], r["suite"], r["i"])
            != (name, profile, "cold", "cold", 0)
            or r["cached"] != 0
            or r["wall"] <= 0
            or not r["ok"]
            or r["hash"] != "da4ea2a5506f26"
            or item["resident"] != 0
            or item["warmup_ms"] < 0
            or (item["warmup_ms"] > 0) != (profile == "control")
        ):
            raise ValueError("Unverified starting state or reply")
        yield item, rows


def runs():
    for item, rows in archive():
        data = {s["category"]: s for s in report.breakdown(item["profile"], rows)}
        checks = [r for r in rows if "passed" in r]
        yield {
            "run": item["name"],
            "profile": item["profile"],
            "warmup_ms": item["warmup_ms"],
            "reply_s": rows[0]["wall"],
            "prompt_ms": rows[0]["pms"],
            "decode_ms": rows[0]["dms"],
            "next_s": rows[1]["wall"] if data else None,
            "first_edit_s": rows[2]["wall"] if data else None,
            "first_three_s": round(sum(r["wall"] for r in rows[:3]), 3)
            if data
            else None,
            "mixed": data.get("mixed", {}).get("tok_s"),
            "sampled": data.get("sampled", {}).get("tok_s"),
            "checks": f"{sum(r['passed'] for r in checks)}/{len(checks)}"
            if checks
            else None,
            "min_free_mib": item["min_free_mib"],
            "cold_cpu_wait": item["cold_cpu_wait"],
            "read_gib_s": item["read_gib_s"],
            "warm_cpu_wait": item.get("warm_cpu_wait"),
            "sampled_cpu_wait": item.get("sampled_cpu_wait"),
            "missed": ",".join(r["case"] for r in checks if not r["passed"]),
        }


def pooled():
    data = list(archive())
    for profile in ("control", "ondemand"):
        subset = [rows for item, rows in data if item["profile"] == profile]
        starts = [r[0]["wall"] for r in subset]
        vram = min(
            i["min_free_mib"]
            for i, rows in data
            if i["profile"] == profile and len(rows) > 1
        )
        for row in report.breakdown(profile, [r for run in subset for r in run]):
            yield {
                **row,
                "min_free_mib": vram,
                "starts": len(starts),
                "within_target": sum(t <= 10 for t in starts),
                "min_s": min(starts),
                "median_s": round(median(starts), 4),
                "max_s": max(starts),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--pooled", action="store_true", help="Only the matched verification runs"
    )
    group.add_argument(
        "--controls", action="store_true", help="Include the earlier unmodified trials"
    )
    args = p.parse_args()
    rows = (
        loading.controls(archive())
        if args.controls
        else pooled()
        if args.pooled
        else runs()
    )
    print(report.table(list(rows)), end="")

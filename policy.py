"""Inspect each timed policy run. With --run, write a fresh trial against a local, unloaded server."""

import argparse
import json
import statistics
from pathlib import Path

import bench
import cold_bench
import followup
import report

ROOT = report.RESULTS / "policy"
STAGES = {
    "speed": ("cold", "warm", "sampled"),
    "full": ("cold", "warm", "sampled", "checks", "holdout"),
    "capacity": ("cold", "warm", "sampled", "checks", "holdout", "long"),
}


def tasks(mode):
    for suite in STAGES[mode]:
        for task in bench.tasks(suite):
            yield suite, task


def checked(rows, profile, name, mode):
    for r, (suite, task) in zip(rows, tasks(mode), strict=True):
        if (r["profile"], r["run"], r["suite"], r["case"], r["i"]) != (
            profile,
            name,
            suite,
            *task[:2],
        ):
            raise ValueError(f"Out of order trial {name}")
        if r["wall"] <= 0 or r["dms"] <= 0 or r["tps"] <= 0 or r["cached"] < 0:
            raise ValueError(f"Bad measurement in {name}")
        if suite in ("checks", "holdout") and type(r.get("passed")) is not bool:
            raise ValueError(f"Missing answer check in {name}")
    return rows


def archive():
    index = report.read(ROOT / "index.jsonl")
    if len(index) != len({r["name"] for r in index}):
        raise ValueError("Duplicate run")
    for item in index:
        name = item["name"]
        rows = report.read(ROOT / (name + ".jsonl"))
        yield item, checked(rows, item["profile"], name, item["mode"])


def measurements(item, rows):
    stats = {r["category"]: r for r in report.breakdown(item["profile"], rows)}
    mixed = stats["mixed"]
    answers = [r for r in rows if r["suite"] in ("checks", "holdout")]
    checks = sum(r["passed"] for r in answers)
    tools = [r["tool_ok"] for r in rows if r["case"] == "tool"]
    recall = [r["ok"] for r in rows if r["case"] == "recall"]
    return {
        "run": item["name"],
        "profile": item["profile"],
        "cold_s": rows[0]["wall"],
        "cold_answer": rows[0]["ok"],
        "mixed": mixed["tok_s"],
        "mixed_s": mixed["wall_s"],
        **{k: stats[k]["tok_s"] for k in (*report.CASES, "sampled")},
        "accept_pct": mixed["accept_pct"],
        "sampled_accept_pct": stats["sampled"]["accept_pct"],
        "checks": f"{checks}/{len(answers)}" if answers else None,
        "misses": ",".join(r["case"] for r in answers if not r["passed"])
        if answers
        else None,
        "tools_ok": all(tools),
        "recall_ok": all(recall),
        "min_free_mib": item.get("min_free_mib"),
    }


def run(port, path, mode):
    with path.open("x") as f:
        for suite, task in tasks(mode):
            r = bench.trial(port, *task)
            r.update(suite=suite, profile="local", run=path.stem)
            print(json.dumps(r), file=f, flush=True)
    rows = checked(report.read(path), "local", path.stem, mode)
    return measurements({"name": path.stem, "profile": "local"}, rows)


def control_runs():
    """Pool only repeat runs of the unchanged deployed binary and settings."""
    previous = report.RESULTS / "retune"
    old = report.read(previous / "requests.jsonl")
    cold = report.read(previous / "starts.jsonl")
    expected = [
        task[:2] for stage in ("warm", "sampled") for task in bench.tasks(stage)
    ]
    selected, times = [], []
    for name in ("seenA", "seenB", "seenC"):
        rows = [r for r in old if r["run"] == name]
        (start,) = [r for r in cold if r["run"] == name]
        if (
            start["profile"] != followup.LIVE
            or not start["ok"]
            or [(r["case"], r["i"]) for r in rows] != expected
        ):
            raise ValueError(f"Unexpected control {name}")
        selected.extend(rows)
        times.append(start["cold_wall"])
    controls = [followup.ledger(followup.LIVE)]
    controls.extend(rows for item, rows in archive() if item["profile"] == "control")
    for rows in controls:
        if not rows[0]["ok"] or rows[0]["case"] != "cold":
            raise ValueError("Missing correct cold reply")
        times.append(rows[0]["wall"])
        selected.extend(rows)
    return selected, times


def starts():
    _, core = control_runs()
    (restart,) = report.read(ROOT / "restartLive.jsonl")
    pilot = report.read(cold_bench.LEDGER)
    list(cold_bench.summary(pilot))
    extra = [restart, *(r for r in pilot if not r["early"])]
    if not all(r["case"] == "cold" and r["ok"] for r in extra):
        raise ValueError("Invalid independent cold start")
    times = core + [r["wall"] for r in extra]
    return {
        "profile": followup.LIVE,
        "starts": len(times),
        "at_most_10s": sum(t <= 10 for t in times),
        "min_s": min(times),
        "median_s": statistics.median(times),
        "max_s": max(times),
    }


def live_profiles():
    selected, times = control_runs()
    for row in report.breakdown(followup.LIVE, selected):
        yield {
            **row,
            "starts": len(times),
            "cold_median_s": statistics.median(times),
            "cold_max_s": max(times),
            "cold_passes": sum(t <= 10 for t in times),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", choices=STAGES)
    p.add_argument("--out", type=Path)
    p.add_argument("--port", type=int, default=8082)
    tables = p.add_mutually_exclusive_group()
    tables.add_argument(
        "--starts", action="store_true", help="Include independent control starts"
    )
    tables.add_argument(
        "--pooled",
        action="store_true",
        help="Pool unchanged chain3-observed runs across rounds",
    )
    args = p.parse_args()
    if args.pooled or args.starts:
        if args.out or args.run:
            p.error("Summary options only use recorded runs")
        print(
            report.table([starts()] if args.starts else list(live_profiles())), end=""
        )
        return
    if bool(args.run) != bool(args.out):
        p.error("Use --run and --out together")
    if args.run:
        print(json.dumps(run(args.port, args.out, args.run)))
    else:
        print(report.table([measurements(*a) for a in archive()]), end="")


if __name__ == "__main__":
    main()

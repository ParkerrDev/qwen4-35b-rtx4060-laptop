"""Compare only like startup states. Engine unloads can leave a host arena in place."""

import policy
import report

ROOT = report.RESULTS / "loader"
ORDER = [
    ("layerA", "reg"),
    ("standardA", "control"),
    ("readB", "buffered"),
    ("directB", "direct"),
    ("originalB", "control"),
    ("front8", "early8"),
    ("front17", "early17"),
    ("originalC", "control"),
    ("coupledA", "coupled"),
    ("controlD", "control"),
    ("fillA", "shared"),
    ("keep1", "shared"),
    ("keep2", "shared"),
    ("keep3", "shared"),
]


def archive():
    index = report.read(ROOT / "index.jsonl")
    if [(i["name"], i["profile"]) for i in index] != ORDER:
        raise ValueError("Unexpected loader sequence")
    for item in index:
        run = item["name"]
        rows = report.read(ROOT / (run + ".jsonl"))
        if item["mode"] == "speed":
            policy.checked(rows, item["profile"], run, "speed")
        elif item["mode"] != "cold" or len(rows) != 1:
            raise ValueError("Incomplete startup")
        start = rows[0]
        if (
            start["case"],
            start["profile"],
            start["run"],
            start["suite"],
            start["i"],
        ) != ("cold", item["profile"], run, "cold", 0):
            raise ValueError("Unexpected cold task")
        if start["wall"] <= 0 or not start["ok"]:
            raise ValueError("Cold task failed")
        if bool(item.get("reused_arena")) != run.startswith("keep"):
            raise ValueError("Reuse must match the engine log")
        if run in ("readB", "directB") and item.get("blocks_checked") != 1081:
            raise ValueError("Missing digests")
        yield item, rows


def summarize():
    for item, rows in archive():
        stats = {s["category"]: s for s in report.breakdown(item["profile"], rows)}
        start = rows[0]
        yield {
            "run": item["name"],
            "reader": item["profile"],
            "reused_arena": item.get("reused_arena", False),
            "expert_file_cached_bytes": item.get("resident"),
            "reply_s": start["wall"],
            "mixed": stats.get("mixed", {}).get("tok_s"),
            "sampled": stats.get("sampled", {}).get("tok_s"),
            "accept_pct": stats.get("sampled", {}).get("accept_pct"),
            "minimum_free_mib": item["min_free_mib"],
            "cpu_wait_start_pct": item.get("cold_cpu_wait"),
            "cpu_wait_warm_pct": item.get("warm_cpu_wait"),
            "cpu_wait_sampled_pct": item.get("sampled_cpu_wait"),
        }


def control_data():
    historic, starts = policy.control_runs()
    for item, rows in archive():
        if item["profile"] == "control":
            starts.append(rows[0]["wall"])
            if item["mode"] == "speed":
                historic.extend(rows)
    # Include the earlier pilot, a separate restart and four unassisted paired starts.
    starts.append(report.read(policy.ROOT / "restartLive.jsonl")[0]["wall"])
    starts.extend(
        r["wall"]
        for r in report.read(policy.ROOT / "coldpilot.jsonl")
        if not r["early"]
    )
    return historic, starts


def controls(extra=()):
    historic, starts = control_data()
    new_minima = []
    for item, rows in extra:
        if item["profile"] == "control":
            starts.append(rows[0]["wall"])
            if item["mode"] != "cold":
                historic.extend(rows)
                new_minima.append(item["min_free_mib"])
    for r in report.breakdown("all control loads", historic):
        # These minima cover a complete monitored run, including setup.
        if new_minima:
            minimum = r.get("min_free_mib")
            r["min_free_mib"] = min(
                new_minima + ([minimum] if minimum is not None else [])
            )
        yield {
            **r,
            "starts": len(starts),
            "at_most_10s": sum(s <= 10 for s in starts),
            "min_s": min(starts),
            "max_s": max(starts),
        }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--controls",
        action="store_true",
        help="Include even the heavily contended production run",
    )
    args = p.parse_args()
    print(report.table(list(controls() if args.controls else summarize())), end="")

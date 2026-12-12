"""Compare each repeated profile against lookup16 using the raw second-round measurements."""

import statistics
from collections import defaultdict

import report
import retune

CONTROL = "lookup16"
CASES = [*report.CASES, "sampled"]


def checks(starts):
    profile = {s["run"]: s["profile"] for s in starts}
    data = defaultdict(lambda: defaultdict(list))
    for group in ("quality", "holdout", "context"):
        for r in report.read(retune.DATA / (group + ".jsonl")):
            p = profile[r["run"]]
            passed = r.get("passed", r.get("ok", r.get("tool_ok")))
            data[p][group].append((r["case"], passed))
    return data


def rates(rows):
    return {
        key: (rows[key]["tok_s"], rows[key]["wall_s"] / rows[key]["requests"])
        for key in CASES
    }


def relative_rates(rows, base):
    values = rates(rows)
    reference = rates(base)
    return [values[k][0] / reference[k][0] for k in CASES], [
        reference[k][1] / values[k][1] for k in CASES
    ]


def score(rows, base):
    speed, time = relative_rates(rows, base)
    # One vote per workload, half for decode and half for elapsed time.
    equal = statistics.geometric_mean(speed + time)
    worst = min(speed + time)
    return 100 * equal, 100 * worst


def eligible(runs, results, control):
    if sum(bool(r["mixed"] and r["sampled"]) for r in runs) < 3 or any(
        not r["cold_ok"] or r["cold_s"] > 10 for r in runs
    ):
        return False
    if any(not r["free_mib"] or r["free_mib"] < 700 for r in runs if r["mixed"]):
        return False
    for key in ("quality", "holdout"):
        baseline = control[key]
        tested = results[key]
        if not baseline or {c for c, _ in tested} != {c for c, _ in baseline}:
            return False
        for case in {c for c, _ in baseline}:
            if statistics.mean(ok for c, ok in tested if c == case) < statistics.mean(
                ok for c, ok in baseline if c == case
            ):
                return False
    return (
        {c for c, _ in results["context"]} == {"recall", "image", "tool"}
        and len(results["context"]) >= 6
        and all(ok for _, ok in results["context"])
    )


def comparison():
    starts, _ = retune.records()
    outcomes = checks(starts)
    profiles = defaultdict(dict)
    for r in retune.pooled():
        profiles[r["profile"]][r["category"]] = r
    trials = retune.summaries()
    for name, rows in profiles.items():
        complete = [
            r for r in trials if r["profile"] == name and r["mixed"] and r["sampled"]
        ]
        if not complete:
            continue
        score100, low = score(rows, profiles[CONTROL])
        cold = [r["cold_s"] for r in trials if r["profile"] == name]
        yield {
            "profile": name,
            "full_sampled_suites": len(complete),
            "balanced_index": round(score100, 2),
            "weakest_ratio_pct": round(low, 2),
            "cold_median_s": round(statistics.median(cold), 4),
            "cold_max_s": max(cold),
            "eligible": name != CONTROL
            and low >= 100
            and eligible(
                [r for r in trials if r["profile"] == name],
                outcomes[name],
                outcomes[CONTROL],
            ),
        }


if __name__ == "__main__":
    print(report.table(list(comparison())), end="")

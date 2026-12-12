"""Recompute the lookup comparison and the four-run estimate from original request records."""

import json

import bench
import report

LIVE = "chain3-observed"
EXPERIMENT = "chain3-lookup4"
FOLDER = report.RESULTS / "lookup"


def ledger(profile):
    rows = report.read(FOLDER / f"{profile}.jsonl")
    expected = [
        (s, t[0], t[1])
        for s in ("cold", "warm", "sampled", "checks", "holdout")
        for t in bench.tasks(s)
    ]
    if [(r["suite"], r["case"], r["i"]) for r in rows] != expected:
        raise ValueError(f"Incomplete run for {profile}")
    return rows


def combined():
    previous = report.read(report.RESULTS / "retune/requests.jsonl")
    old = [r for r in previous if r["run"] in ("seenA", "seenB", "seenC")]
    if len(old) != 78:
        raise ValueError("Unexpected size of the previous cohort")
    return list(report.breakdown("four runs", old + ledger(LIVE)))


if __name__ == "__main__":
    for profile in (EXPERIMENT, LIVE):
        rows = ledger(profile)
        print(
            json.dumps(
                {
                    "profile": profile,
                    "cold_s": rows[0]["wall"],
                    "cold_ok": rows[0]["ok"],
                    "misses": [r["case"] for r in rows if not r.get("passed", True)],
                }
            )
        )
        for r in report.breakdown(profile, rows):
            print(json.dumps(r))
    for r in combined():
        print(json.dumps(r))

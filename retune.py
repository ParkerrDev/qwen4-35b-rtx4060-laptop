"""Summarize the second round and check the evidence behind each profile."""

import argparse
import statistics
from collections import Counter, defaultdict

import report

DATA = report.RESULTS / "retune"
EXPECTED = Counter((case, i) for case in report.CASES for i in range(3))
SAMPLED = Counter(
    ("sample-" + case, i) for case in report.CASES if case != "short" for i in (3, 4)
)


def records(folder=DATA):
    starts = report.read(folder / "starts.jsonl")
    runs = {s["run"]: s for s in starts}
    if not starts or len(runs) != len(starts):
        raise ValueError("Missing starts or duplicate run name")
    groups = defaultdict(list)
    for r in report.read(folder / "requests.jsonl"):
        if r["run"] not in runs:
            raise ValueError("Request has no startup")
        groups[r["run"]].append(r)
    for trial, rows in groups.items():
        cases = Counter((r["case"], r["i"]) for r in rows if r["case"] in report.CASES)
        sampled = Counter(
            (r["case"], r["i"]) for r in rows if r["case"].startswith("sample-")
        )
        if cases != EXPECTED or (sampled and sampled != SAMPLED):
            raise ValueError(f"Unexpected workload in {trial}")
    return starts, groups


def summaries(folder=DATA):
    starts, groups = records(folder)
    rows = []
    for s in starts:
        run = s["run"]
        trials = groups.get(run, [])
        points = {k["category"]: k for k in report.breakdown(s["profile"], trials)}
        mixed = points.get("mixed", {})
        rows.append(
            dict(
                profile=s["profile"],
                run=run,
                cold_s=s["cold_wall"],
                cold_ok=s["ok"],
                wall_s=mixed.get("wall_s"),
                **{
                    key: points.get(key, {}).get("tok_s")
                    for key in ["mixed", *report.CASES, "sampled"]
                },
                free_mib=mixed.get("min_free_mib"),
                accepted_pct=mixed.get("accept_pct"),
            )
        )
    return rows


def pooled(folder=DATA):
    starts, groups = records(folder)
    for profile in dict.fromkeys(r["profile"] for r in starts):
        chosen = [s for s in starts if s["profile"] == profile]
        trials = [r for s in chosen for r in groups.get(s["run"], [])]
        cold = [s["cold_wall"] for s in chosen]
        for row in report.breakdown(profile, trials):
            yield {
                **row,
                "starts": len(cold),
                "cold_median_s": round(statistics.median(cold), 4),
                "cold_max_s": max(cold),
                "cold_passes": sum(s["ok"] and s["cold_wall"] <= 10 for s in chosen),
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Rebuild both CSV files")
    args = p.parse_args()
    for name, rows in (("runs", summaries()), ("pooled", list(pooled()))):
        text = report.table(rows)
        file = DATA / (name + ".csv")
        if args.write:
            file.write_text(text)
        elif file.read_text() != text:
            raise SystemExit(f"Stale results in {file.name}")
    print(
        f"Checked {len(summaries())} starts and {sum(bool(r['mixed']) for r in summaries())} full warm suites."
    )


if __name__ == "__main__":
    main()

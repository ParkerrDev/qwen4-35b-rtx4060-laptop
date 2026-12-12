"""Audit the tuning screens, or repeat a panel on a loaded Strata server."""

import argparse
import json
import time
from math import comb
from pathlib import Path

import bench
import report
from threshold_cases import PAR, pairs

ROOT = report.RESULTS / "loader"
OPTIONS = {
    "gates": (0.0, 0.35, 0.60, 0.85),
    "repeat": (0.0, 0.35, 0.60, 0.85),
    "pcie": (0.0, 0.16, 0.35, 0.55),
}
PANELS = (*OPTIONS, "extreme", "validation")


def schedule(name):
    if name == "validation":
        for gate, (case, i, text, count, check) in pairs():
            yield None, gate, (case, i, text, count, PAR, check)
        return
    prompts = list(bench.tasks("sampled"))
    if name == "extreme":
        for epoch, gate in enumerate((1.0, 0.0, 0.0, 1.0)):
            yield epoch, gate, (*prompts[1], None)
        return
    for epoch, shift in enumerate((0, 1, 3, 2)):
        for pos in range(8):
            i = (pos + epoch * 2) % 8
            yield epoch, OPTIONS[name][(i + shift) % 4], (*prompts[i], None)


def pressure():
    words = Path("/proc/pressure/cpu").read_text().splitlines()[0].split()
    return float(words[1].split("=")[1]), int(words[-1].split("=")[1])


def run(port, name, path):
    with path.open("x") as out:
        for epoch, gate, task in schedule(name):
            for _ in range(240):
                live = bench.api(port, "metrics")["live"]
                if (
                    not live["queued"]
                    and live["state"] == "idle"
                    and (name == "gates" or pressure()[0] <= 1.5)
                ):
                    break
                time.sleep(1)
            else:
                raise RuntimeError("No idle window")
            case, i, text, count, options, check = task
            tune = {"pcie_frac" if name == "pcie" else "spec_min_p": gate}
            before = pressure()[1]
            start = time.monotonic()
            r = bench.trial(
                port, case, i, text, count, {**options, "strata_tune": tune}, check
            )
            if name != "gates":
                r["cpu_wait"] = round(
                    (pressure()[1] - before) / 10000 / (time.monotonic() - start), 2
                )
            if epoch is not None:
                r["epoch"] = epoch
            print(json.dumps({**r, "gate": gate}), file=out, flush=True)
    return report.read(path)


def summary(name, rows):
    for row, (epoch, gate, task) in zip(rows, schedule(name), strict=True):
        if (row.get("epoch"), row["gate"], row["case"], row["i"]) != (
            epoch,
            gate,
            *task[:2],
        ):
            raise ValueError("Invalid trial sequence")
        if (
            row["wall"] <= 0
            or row["dms"] <= 0
            or row["tps"] <= 0
            or row["accepted"] > row["draft"]
        ):
            raise ValueError("Invalid measurement")
        if task[-1] and type(row.get("passed")) is not bool:
            raise ValueError("Missing answer check")
        if not task[-1] and "passed" in row:
            raise ValueError("Unexpected answer check")
    for gate in sorted({r["gate"] for r in rows}):
        sub = [r for r in rows if r["gate"] == gate]
        checks = [r for r in sub if "passed" in r]
        speed = [r for r in sub if "passed" not in r]
        passed = sum(r["passed"] for r in checks)
        yield {
            "panel": name,
            "value": gate,
            **report.summarize(speed),
            "checks": f"{passed}/{len(checks)}" if checks else None,
            "checks_wall_s": round(sum(r["wall"] for r in checks), 3)
            if checks
            else None,
            "max_cpu_wait_pct": max(
                (r["cpu_wait"] for r in sub if "cpu_wait" in r), default=None
            ),
        }


def paired(rows):
    """Exact two-sided sign tests. Positive means the higher gate won."""
    list(summary("validation", rows))
    pairs = {}
    for row in rows:
        pairs.setdefault((row["case"], row["i"]), {})[row["gate"]] = row
    for measure, checked in (
        ("open_wall", False),
        ("checks_wall", True),
        ("correct", True),
    ):
        differences = []
        for pair in pairs.values():
            low, high = pair[0.35], pair[0.85]
            if ("passed" in low) != checked:
                continue
            if measure == "correct":
                delta = int(high["passed"]) - int(low["passed"])
            else:
                delta = round(1000 * low["wall"]) - round(1000 * high["wall"])
            differences.append(delta)
        high_wins = sum(d > 0 for d in differences)
        low_wins = sum(d < 0 for d in differences)
        n = high_wins + low_wins
        tail = sum(comb(n, j) for j in range(min(high_wins, low_wins) + 1))
        yield {
            "measure": measure,
            "pairs": len(differences),
            "wins_035": low_wins,
            "wins_085": high_wins,
            "ties": len(differences) - n,
            "p_two_sided": min(1, 2 * tail / (2**n)),
        }


def archived():
    return [
        r
        for name in PANELS
        for r in summary(name, report.read(ROOT / (name + ".jsonl")))
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", choices=PANELS)
    mode.add_argument(
        "--paired", action="store_true", help="Compare matched validation prompts"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", default=8082, type=int)
    args = parser.parse_args()
    if bool(args.run) != bool(args.out):
        parser.error("Use --run and --out together")
    if args.run:
        result = list(summary(args.run, run(args.port, args.run, args.out)))
    elif args.paired:
        result = list(paired(report.read(ROOT / "validation.jsonl")))
    else:
        result = archived()
    print(report.table(result), end="")

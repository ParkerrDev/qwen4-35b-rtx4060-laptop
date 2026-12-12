"""Compare assisted and ordinary cold requests, including all read-ahead in the clock."""

import argparse
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import bench
import report

ORDER = ("sameA", "leadA", "leadB", "sameB", "leadC", "sameC", "sameD", "leadD")
LEDGER = report.RESULTS / "policy" / "coldpilot.jsonl"


def read_span(path, start, length):
    with path.open("rb", buffering=0) as f:
        f.seek(start)
        while length:
            data = f.read(min(length, 1 << 20))
            if not data:
                raise EOFError(path)
            length -= len(data)


def send_with_readers(files, port, route, payload):
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = []
        for path in files:
            size = path.stat().st_size
            for start in range(0, size, 64 << 20):
                length = min(size - start, 64 << 20)
                jobs.append(pool.submit(read_span, path, start, length))
        answer = bench.api(port, route, payload)
        for job in jobs:
            job.result()
    return answer


def measure(port, models):
    send = None
    if models is not None:
        head = models / "qwen4-chaintuned/strata-v5"
        files = [
            models / "qwen4-35b-a3b-geode-q4i/qwen4-geode-q4i-dense.gguf",
            head / "dense.bin",
            head / "experts.bin",
        ]
        if any(not f.is_file() for f in files):
            raise ValueError("Missing local weights")
        send = partial(send_with_readers, files)
    row = bench.trial(port, *next(bench.tasks("cold")), send=send)
    return {**row, "early": models is not None}


def summary(rows):
    pilot, *pairs = rows
    if pilot["run"] != "same1" or [r["run"] for r in pairs] != list(ORDER):
        raise ValueError("Expected a pilot and four counterbalanced pairs")
    for row in rows:
        if (
            row["case"] != "cold"
            or row["wall"] <= 0
            or row["early"] != row["run"].startswith("lead")
        ):
            raise ValueError("Invalid cold trial")
    for name, group in [
        ("pilot", [pilot]),
        ("control", [r for r in pairs if not r["early"]]),
        ("read-ahead", [r for r in pairs if r["early"]]),
    ]:
        times = [r["wall"] for r in group]
        yield {
            "method": name,
            "trials": len(times),
            "correct": sum(r["ok"] for r in group),
            "at_most_10s": sum(t <= 10 for t in times),
            "mean_s": round(statistics.mean(times), 4),
            "median_s": round(statistics.median(times), 4),
            "max_s": max(times),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Send one request to an unloaded local server",
    )
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument(
        "--read-ahead",
        type=Path,
        metavar="MODELS",
        help="Read these local weights alongside the request",
    )
    args = parser.parse_args()
    if args.run:
        print(json.dumps(measure(args.port, args.read_ahead)))
    elif args.read_ahead:
        parser.error("--read-ahead requires --run")
    else:
        print(report.table(list(summary(report.read(LEDGER)))), end="")

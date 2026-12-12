"""Measure repeated lookups on a fixed synthetic document without exposing any real context."""

import argparse
import json
import random
import time
from pathlib import Path

import bench
from ask_document import fields

DATA = Path(__file__).resolve().parent / "results/prefix"
STAGES = ("order", "carryover", "short", "long", "long-repeat")


def order_test():
    """Counterbalance order with a new document per pair. Index zero is a warm-up for each arm."""
    for block in range(4):
        rng = random.Random(1489 + block)
        codes = rng.sample(range(100000, 1000000), 240)
        doc = "Dispatch log.\n" + "\n".join(
            f"Entry {n:03d} has tracking code {code}." for n, code in enumerate(codes)
        )
        keys = rng.sample(range(240), 4)
        modes = ["question-first", "document-first"]
        for mode in modes if block % 2 == 0 else modes[::-1]:
            for i, key in enumerate(keys):
                q = f"Find the tracking code for entry {key:03d}. Return only its six digits."
                prompt = q + "\n\n" + doc if mode == modes[0] else doc + "\n\n" + q
                yield (
                    block,
                    mode,
                    i,
                    prompt,
                    str(codes[key]),
                    {"reasoning_effort": "low"},
                )


def schedule(stage):
    if stage == "order":
        yield from order_test()
        return
    size = 1152 if stage.startswith("long") else 240
    seed = {"short": 8600, "long": 9600, "long-repeat": 10600, "carryover": 7488}[stage]
    for leg in range(2):
        for block in range(2 if stage.startswith("long") else 4):
            rng = random.Random(seed + block)
            codes = rng.sample(range(100000, 1000000), size)
            header = (
                "Dispatch log." if stage == "carryover" else f"Run {leg}, dispatch log."
            )
            document = (
                header
                + "\n"
                + "\n".join(
                    f"Entry {n:03d} has tracking code {code}."
                    for n, code in enumerate(codes)
                )
            )
            mode = ("ordinary", "pinned")[(block + leg) % 2]
            for i, key in enumerate(rng.sample(range(size), 4)):
                q = f"Find the tracking code for entry {key:03d}. Return only its six digits."
                params = fields(document, q, pin=mode == "pinned")
                prompt = params.pop("messages")[0]["content"]
                params["reasoning_effort"] = "low"
                yield block, mode, i, prompt, str(codes[key]), params


def run(port, out, stage):
    with out.open("x") as f:
        for block, mode, i, prompt, code, params in schedule(stage):
            for delay in (0.05, 0.1, 0.2, 0.4):
                live = bench.api(port, "metrics")["live"]
                if live["queued"] or live["state"] == "unloaded":
                    raise RuntimeError(
                        "Use a dedicated loaded server with no queued jobs"
                    )
                if live["state"] == "idle":
                    break
                time.sleep(delay)
            r = bench.trial(
                port,
                mode,
                i,
                prompt,
                160,
                params,
                {"test": "exact", "expected": code},
            )
            print(json.dumps(dict(r, block=block)), file=f, flush=True)


def summary(path, stage):
    data = [json.loads(s) for s in path.read_text().splitlines()]
    for row, (block, mode, i, _, _, _) in zip(data, schedule(stage), strict=True):
        if (row["block"], row["case"], row["i"]) != (block, mode, i):
            raise ValueError("Wrong document, order, or request")
    for mode in (
        ("question-first", "document-first")
        if stage == "order"
        else ("ordinary", "pinned")
    ):
        for phase in ("first", "follow-up", "all"):
            rows = [
                r
                for r in data
                if r["case"] == mode
                and (phase == "all" or (r["i"] == 0) == (phase == "first"))
            ]
            ms = sum(r["dms"] for r in rows)
            n = sum(round(r["tps"] * r["dms"] / 1000) for r in rows)
            yield {
                "stage": stage,
                "mode": mode,
                "phase": phase,
                "n": len(rows),
                "passed": sum(r["passed"] for r in rows),
                "cached": sum(r["cached"] for r in rows),
                "read": sum(r["prompt"] for r in rows),
                "prefill_s": round(sum(r["pms"] for r in rows) / 1000, 3),
                "decode_s": round(ms / 1000, 3),
                "tok_s": round(n * 1000 / ms, 2),
                "wall_s": round(sum(r["wall"] for r in rows), 3),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8082)
    p.add_argument(
        "--out", type=Path, help="Run the experiment live, writing a new JSONL file"
    )
    p.add_argument("--run", choices=STAGES)
    args = p.parse_args()
    if bool(args.out) != bool(args.run):
        p.error("Use --run with --out for a new run")
    if args.out:
        run(args.port, args.out, args.run)
    for stage in [args.run] if args.run else STAGES:
        for row in summary(args.out or DATA / f"{stage}.jsonl", stage):
            print(json.dumps(row))

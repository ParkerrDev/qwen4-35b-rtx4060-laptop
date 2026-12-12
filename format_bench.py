"""Replay short, synthetic output-format trials, or summarize the recorded runs offline."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import bench

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/format"
RULE = (
    "Follow the requested output format exactly. If asked for only a value, emit the bare value, "
    "preserving its spelling, case and digits. Omit explanation, labels, Markdown and punctuation "
    "unless explicitly requested. For data or code, output only the requested data or code."
)
SHORT = "Return only the requested output. No extra words or Markdown fences."
SETTINGS = {
    0: ("low", None),
    1: ("off", RULE),
    2: ("low", RULE),
    3: ("off", None),
    4: ("low", SHORT),
    5: ("off", SHORT),
}
STAGES = {"pilot": (0, 1, 2, 3), "fresh": (0, 2), "quick": (4, 5), "validation": (0, 6)}


def options(mode, category):
    """Mode 6 requires the caller to know which requests are small Python edits."""
    if mode == 6:
        mode = 5 if category == "python" else 2
    return SETTINGS[mode]


def cases(name):
    return json.loads((ROOT / "config" / f"{name}.json").read_text())


def schedule(stage):
    modes = STAGES[stage]
    if stage == "pilot":
        rows = [c for c in cases("checks") if c["name"] in ("arithmetic", "extraction")]
        for n, c in enumerate(rows + cases("holdout")):
            j = n % 4
            for mode in modes[j:] + modes[:j]:
                yield 0, c, mode
        return
    rows = cases("fresh" if stage == "quick" else stage)
    for trial in range(2):
        order = list(enumerate(rows))
        random.Random(1844 + trial).shuffle(order)
        for i, c in order:
            for mode in modes if (i + trial) % 2 == 0 else modes[::-1]:
                yield trial, c, mode


def request(port, case, mode):
    effort, system = options(mode, case.get("category"))
    metrics = bench.api(port, "metrics")
    live = metrics["live"]
    if live["state"] != "idle" or live["queued"]:
        raise RuntimeError("Use a dedicated, loaded, idle server.")
    messages = [{"role": "user", "content": case["prompt"]}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    payload = {
        "model": metrics["engine"]["model"],
        "messages": messages,
        "max_tokens": case["limit"],
        "reasoning_effort": effort,
        "temperature": 0,
        "seed": 1234,
        "stream": False,
    }
    start = time.monotonic()
    response = bench.api(port, "v1/chat/completions", payload)
    elapsed = round(time.monotonic() - start, 4)
    t = response["timings"]
    choice = response["choices"][0]
    r = {
        "finish": choice["finish_reason"],
        "wall": elapsed,
        "tps": t["predicted_per_second"],
        "out": t["predicted_n"],
        "prompt_ms": t["prompt_ms"],
        "cached": t["cache_n"],
        "decode_ms": t["predicted_ms"],
        "reasoning_tokens": response.get("usage", {})
        .get("completion_tokens_details", {})
        .get("reasoning_tokens"),
        "case": case["name"],
        "mode": mode,
    }
    return r, choice["message"].get("content") or ""


def run_one(port, trial, case, mode):
    r, answer = request(port, case, mode)
    passed = r["finish"] == "stop" and bench.validate(case, answer)
    if "category" not in case:
        return dict(r, pass_exact=passed, answer_chars=len(answer))
    text = answer.strip()
    return dict(
        r,
        trial=trial,
        category=case["category"],
        passed=passed,
        raw_pass=passed and not text.startswith("```"),
        answer_chars=len(text),
        hash=hashlib.sha256(text.encode()).hexdigest()[:14],
    )


def read_rows(stage, path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for r, (trial, c, mode) in zip(rows, schedule(stage), strict=True):
        key = (r.get("trial", 0), r["case"], r["mode"], r.get("category"))
        if key != (trial, c["name"], mode, c.get("category")):
            raise ValueError(f"Unexpected trial in {path}: {key}")
        if r["wall"] <= 0 or r["decode_ms"] <= 0:
            raise ValueError("Invalid timing")
    return rows


def summary(stage, path):
    rows = read_rows(stage, path)
    for mode in STAGES[stage]:
        group = [r for r in rows if r["mode"] == mode]
        for category in [
            "all",
            *sorted({r["category"] for r in group if "category" in r}),
        ]:
            sample = [
                r for r in group if category == "all" or r["category"] == category
            ]
            yield {
                "stage": stage,
                "mode": mode,
                "category": category,
                "n": len(sample),
                "passed": sum(r.get("passed", r.get("pass_exact")) for r in sample),
                "unfenced": None
                if stage == "pilot"
                else sum(r["raw_pass"] for r in sample),
                "wall": round(sum(r["wall"] for r in sample), 4),
                "tokens": sum(r["out"] for r in sample),
                "cached": sum(r["cached"] for r in sample),
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run", choices=STAGES, help="Run one stage on a loaded local server"
    )
    p.add_argument("--out", type=Path, help="New JSONL file for a live run")
    p.add_argument("--port", type=int, default=8082)
    args = p.parse_args()
    if bool(args.run) != bool(args.out):
        p.error("Use --run and --out together")
    if args.run:
        with args.out.open("x") as file:
            for trial, c, mode in schedule(args.run):
                print(
                    json.dumps(run_one(args.port, trial, c, mode)),
                    file=file,
                    flush=True,
                )
    for stage in [args.run] if args.run else STAGES:
        for r in summary(stage, args.out or DATA / f"{stage}.jsonl"):
            print(json.dumps(r))


if __name__ == "__main__":
    main()

"""Run bounded synthetic tests against a local Strata server. Never execute model output."""

import argparse
import ast
import hashlib
import json
import re
import sys
import time
import urllib.request
from contextlib import nullcontext
from pathlib import Path

from workloads import sampled, special, warm

CHECKS = Path(__file__).resolve().parent / "config/checks.json"
COLD = "For a protocol test, return the product of 7 and 9 as a number."


def validate(row, text):
    blocks = re.findall(r"```(?:python|json|py)?\s*([\s\S]*?)```", text)
    answer = (blocks[-1] if blocks else text).strip()
    expected = row["expected"]
    try:
        if row["test"] == "python":
            return ast.dump(ast.parse(answer)) == ast.dump(ast.parse(expected))
        if row["test"] == "json":
            return json.loads(answer) == expected
        return answer == expected
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return False


def api(port, route, data=None):
    payload = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{route}",
        payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=270) as resp:
        return json.load(resp)


def trial(port, case, i, prompt, limit, params, check=None, *, send=None):
    metrics = api(port, "metrics")
    live = metrics["live"]
    if live["queued"] or live["state"] not in ("unloaded", "idle"):
        raise RuntimeError("Server busy. Run on a dedicated idle instance.")
    if case == "cold" and live["state"] != "unloaded":
        raise RuntimeError("Cold run requires a fresh, unloaded server.")
    payload = {
        "model": metrics["engine"]["model"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 1234,
        "stream": False,
        "max_tokens": limit,
        "reasoning_effort": "off",
        **params,
    }
    t = time.monotonic()
    reply = (send or api)(port, "v1/chat/completions", payload)
    elapsed = time.monotonic() - t
    a = reply["timings"]
    choice = reply["choices"][0]
    msg = choice["message"]
    text = msg.get("content") or ""
    row = {
        "case": case,
        "i": i,
        "wall": round(elapsed, 3),
        "prompt": a["prompt_n"],
        "cached": a["cache_n"],
        "pms": a["prompt_ms"],
        "out": a["predicted_n"],
        "dms": a["predicted_ms"],
        "tps": a["predicted_per_second"],
        "draft": a.get("draft_n"),
        "accepted": a.get("draft_n_accepted"),
        "hash": hashlib.sha256(text.encode()).hexdigest()[:14],
        "finish": choice["finish_reason"],
    }
    if check:
        row["passed"] = choice["finish_reason"] == "stop" and validate(check, text)
    elif case == "tool":
        calls = msg.get("tool_calls") or []
        row["tool_ok"] = False
        if calls:
            f = calls[0]["function"]
            try:
                args = json.loads(f["arguments"])
                row["tool_ok"] = (
                    f["name"] == "get_weather"
                    and isinstance(args, dict)
                    and args.get("city") == "Paris"
                )
            except (TypeError, ValueError):
                pass
    elif case in ("cold", "image", "recall"):
        expected = {"cold": "63", "image": "blue", "recall": "TULIP-417"}[case]
        row["ok"] = expected.lower() in text.lower()
    elif case == "edit":
        row["patch"] = (
            'row.get("name", "NONE")' in text or "row.get('name', 'NONE')" in text
        )
    return row


def tasks(group):
    if group == "warm":
        yield from warm()
    elif group == "sampled":
        yield from sampled()
    elif group == "cold":
        yield "cold", 0, COLD, 90, {"reasoning_effort": "low"}
    elif group in ("checks", "holdout"):
        path = CHECKS if group == "checks" else CHECKS.with_name("holdout.json")
        for c in json.loads(path.read_text()):
            yield c["name"], 0, c["prompt"], c["limit"], {"reasoning_effort": "low"}, c
    elif group == "long":
        for name in ("recall950", "recall2100", "tool", "image", "recall7900", "tool"):
            yield special(name)
    else:
        yield special(group)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "suite",
        choices=[
            "cold",
            "warm",
            "sampled",
            "checks",
            "holdout",
            "long",
            "image",
            "tool",
        ],
    )
    p.add_argument("--port", type=int, default=8082)
    p.add_argument(
        "--out", type=Path, help="Create a new JSONL file instead of writing to stdout"
    )
    args = p.parse_args()
    with args.out.open("x") if args.out else nullcontext(sys.stdout) as out:
        for task in tasks(args.suite):
            row = trial(args.port, *task)
            print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()

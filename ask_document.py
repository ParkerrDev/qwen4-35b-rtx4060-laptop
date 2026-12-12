#!/usr/bin/env python3
"""Ask multiple independent questions about one text file on a local Strata server."""

import argparse
from pathlib import Path

import bench


def fields(document, question, pin=True):
    if not document.strip() or not question.strip():
        raise ValueError("Provide a nonempty document and question")
    payload = {"messages": [{"role": "user", "content": document + "\n\n" + question}]}
    if pin:
        payload["strata_prefix"] = {"message": 0, "chars": len(document)}
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--no-pin", action="store_true")
    args = parser.parse_args()
    if not args.document.is_file():
        parser.error("Use a regular UTF-8 text file")
    text = args.document.read_text(encoding="utf-8")
    model = bench.api(args.port, "metrics")["engine"]["model"]
    for question in args.questions:
        payload = {
            "model": model,
            **fields(text, question, not args.no_pin),
            "temperature": 0,
            "seed": 1234,
            "stream": False,
            "reasoning_effort": "low",
            "max_tokens": 512,
        }
        reply = bench.api(args.port, "v1/chat/completions", payload)
        choice = reply["choices"][0]
        print(choice["message"].get("content") or "")
        timing = reply["timings"]
        print(
            f"[{timing['cache_n']} cached tokens, {timing['prompt_n']} read, {choice['finish_reason']}]",
            flush=True,
        )


if __name__ == "__main__":
    main()

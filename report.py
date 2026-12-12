"""Rebuild the results without a GPU, or summarize fresh JSONL trials."""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parent / "results"
RAW = RESULTS / "raw"
RUNS = {
    "Original": ["stock", "control"],
    "Lookup 16": ["lookup16", "final"],
    "Lookup 12": ["lookup12"],
    "Extra sizes": ["adaptive"],
    "DFlash2": ["df6"],
    "Six token match": ["match6"],
}
CASES = {
    "edit": "Repetitive edits",
    "code": "New code",
    "prose": "Prose",
    "table": "JSON inventory",
    "short": "Short answers",
}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize(rows):
    # Strata's output count may include tokens outside the last timed decode.
    decoded = sum(round(r["tps"] * r["dms"] / 1000) for r in rows)
    ms = sum(r["dms"] for r in rows)
    offered = sum(r["draft"] or 0 for r in rows)
    accepted = sum(r["accepted"] or 0 for r in rows)
    return {
        "requests": len(rows),
        "decoded_tokens": decoded,
        "decode_s": round(ms / 1000, 4),
        "tok_s": round(1000 * decoded / ms, 2),
        "wall_s": round(sum(r["wall"] for r in rows), 3),
        "accept_pct": round(100 * accepted / offered, 2) if offered else None,
        "min_free_mib": min((r["free"] for r in rows if "free" in r), default=None),
    }


def breakdown(profile, rows):
    mixed = [r for r in rows if r["case"] in CASES]
    groups = {"mixed": mixed}
    for case in CASES:
        groups[case] = [r for r in mixed if r["case"] == case]
    groups["sampled"] = [r for r in rows if r["case"].startswith("sample-")]
    for name, subset in groups.items():
        if subset:
            yield {"profile": profile, "category": name, **summarize(subset)}


def published():
    expected = Counter((k, i) for k in CASES for i in range(3))
    for profile, names in RUNS.items():
        rows = []
        for name in names:
            data = read(RAW / f"{name}.jsonl")
            actual = Counter((r["case"], r["i"]) for r in data if r["case"] in CASES)
            if actual != expected:
                raise ValueError(f"Incomplete or duplicate workload in {name}")
            rows.extend(data)
        yield from breakdown(profile, rows)


def table(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def chart(rows):
    rates = {(r["profile"], r["category"]): r["tok_s"] for r in rows}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 426" role="img" aria-labelledby="title desc">',
        '<title id="title">Warm decode speed on an RTX 4060 Laptop</title>',
        '<desc id="desc">Original and tuned profiles, in tokens per second. Edits sped up the most. JSON and short answers slowed down.</desc>',
        '<rect width="880" height="426" rx="14" fill="#11171c"/>',
        '<g font-family="DejaVu Sans, sans-serif" font-size="17" fill="#f1f5f9" style="font-variant-numeric:tabular-nums">',
        '<text x="26" y="38" font-weight="bold">Decode speed</text>',
        '<text x="222" y="38" fill="#b6c4d1">tokens per second</text>',
        '<g text-anchor="end"><text x="648" y="38" fill="#a9bacb">Original</text>',
        '<text x="742" y="38" fill="#61dfbd">Tuned</text><text x="850" y="38">Change</text></g>',
        '<path d="M26 59H854 M26 351H854" stroke="#34434e"/>',
    ]
    for i, (case, label) in enumerate({**CASES, "mixed": "All five"}.items()):
        a, b = rates["Original", case], rates["Lookup 16", case]
        y = 91 + 57 * i + (10 if case == "mixed" else 0)
        svg.append(f'<text x="26" y="{y + 6}">{label}</text>')
        for val, dy, tx, color in [(a, -11, 648, "#a9bacb"), (b, 3, 742, "#61dfbd")]:
            svg.append(
                f'<rect x="222" y="{y + dy}" width="{val * 1.87:.2f}" height="9" rx="3" fill="{color}"/>'
            )
            svg.append(
                f'<text text-anchor="end" x="{tx}" y="{y + 6}" fill="{color}">{val:.1f}</text>'
            )
        svg.append(
            f'<text text-anchor="end" x="850" y="{y + 6}">{100 * (b / a - 1):+.1f}%</text>'
        )
    return "\n".join([*svg, "</g></svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="*", help="Fresh warm or sampled trials")
    p.add_argument(
        "--write", action="store_true", help="Regenerate the published CSV and SVG"
    )
    args = p.parse_args()
    if args.files:
        if args.write:
            p.error("Fresh trials cannot overwrite the reference results")
        for f in args.files:
            data = list(breakdown(f.stem, read(f)))
            if not data:
                p.error(f"No warm or sampled cases in {f}")
            print(table(data), end="")
        return
    rows = list(published())
    outputs = {"summary.csv": table(rows), "throughput.svg": chart(rows)}
    for name, text in outputs.items():
        path = RESULTS / name
        if args.write:
            path.write_text(text)
        elif path.read_text() != text:
            raise SystemExit(f"{name} differs from the raw results")
    print(outputs["summary.csv"], end="")
    cold = read(RAW / "cold.jsonl")
    for profile in ("original", "lookup16"):
        seconds = [r["cold_wall"] for r in cold if r["profile"] == profile and r["ok"]]
        print(f"{profile} cold mean {mean(seconds):.4f} s over {len(seconds)} requests")


if __name__ == "__main__":
    main()

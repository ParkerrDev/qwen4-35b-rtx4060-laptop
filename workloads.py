"""Synthetic inputs used for the published trials."""

import base64
import struct
import zlib


def source(k):
    return "\n".join(
        f'def get_{name}(row):\n    return row.get("{name}", "{k}")\n'
        for name in [
            "name",
            "email",
            "region",
            "status",
            "category",
            "address",
            "profile",
            "city",
            "district",
            "state",
            "country",
            "source",
            "label",
            "street",
            "team",
            "dept",
            "user",
            "url",
        ]
    )


def suite(i):
    k = ["unknown", "missing", "unavailable", "default", "unset", "empty"][i % 6]
    s = source(k)
    return [
        (
            "edit",
            f'Edit {i}. Rewrite all functions below. In get_name only, return the literal string "NONE" when the field is missing. Keep every other character unchanged. Return only the complete Python source.\n\n'
            + s,
            256,
        ),
        (
            "code",
            f"Task {i}. Implement a Python function group_intervals(rows) to merge overlapping half open intervals while preserving {k} labels. Sort by start, validate inputs, then provide five edge case tests. Give the complete code.",
            192,
        ),
        (
            "prose",
            f"Note {i}. Describe the physical origin of the colors in a rainbow to a new physics student. Include the differences between a primary and secondary rainbow, and discuss the {k} region between them. Write 400 words.",
            160,
        ),
        (
            "table",
            f'Batch {i}. Return a JSON array of 40 inventory records. Give each an incrementing positive id, a different plausible item name and a status of "{k}". Start your reply with the JSON array.',
            160,
        ),
        (
            "short",
            f"Item {i}. Answer in one short sentence. Describe how a compiler helps a programmer spot an {k} variable.",
            36,
        ),
    ]


def special(which):
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up local weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    if which == "tool":
        return (
            "tool",
            0,
            "Use the provided get_weather tool once with the city Paris. Do not provide the weather yourself.",
            128,
            {"tools": [tool], "reasoning_effort": "low"},
        )
    if which == "image":

        def chunk(k, b):
            return (
                struct.pack(">I", len(b)) + k + b + struct.pack(">I", zlib.crc32(k + b))
            )

        data = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 448, 448, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\0" + b"\0\0\xff" * 448) * 448))
            + chunk(b"IEND", b"")
        )
        q = [
            {
                "type": "text",
                "text": "What is the color of this solid image? Answer with the color name.",
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(data).decode()
                },
            },
        ]
        return ("image", 0, q, 100, {"reasoning_effort": "low"})
    if which.startswith("recall"):
        size = int(which[6:] or 500)
        q = (
            "An archive contains the following entries. Retrieval code at the beginning: TULIP-417.\n"
            + "\n".join(
                f"item {j}: completed, archived, validated by staff."
                for j in range(size)
            )
            + "\nReturn just the retrieval code at the beginning of the archive."
        )
        return (
            "recall",
            size,
            q,
            120 if size in (950, 2100) else 100,
            {"reasoning_effort": "low"},
        )
    raise ValueError(which)


def warm():
    yield (
        "warm",
        0,
        "List the first few primes in order. Continue up to one hundred.",
        56,
        {},
    )
    for i in range(3):
        if i == 2:
            yield special("tool")
            yield special("recall500")
        for name, prompt, limit in suite(i):
            yield name, i, prompt, limit, {}


def sampled():
    for i in (3, 4):
        for name, prompt, limit in suite(i)[:4]:
            yield (
                "sample-" + name,
                i,
                prompt,
                limit,
                {
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                    "reasoning_effort": "low",
                },
            )

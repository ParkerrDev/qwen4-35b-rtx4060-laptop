"""Twelve new open-ended tasks and twelve checkable replies, each tested twice."""

PAR = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "reasoning_effort": "low"}
PROMPTS = [
    (
        "edit",
        "Revise this ledger by changing the units field on row 27 to 45. Reproduce every line of the CSV without commentary.\nrow,units,section\n"
        + "\n".join(f"{i},{(i * 7) % 13},room{i % 7}" for i in range(1, 55)),
        256,
    ),
    (
        "code",
        "Write a Python function compress_runs(iterator) that yields consecutive value, count pairs. It must accept generators, handle None and work in constant space. Include four tests.",
        192,
    ),
    (
        "prose",
        "Explain how the human ear infers a sound's direction. Compare timing cues, loudness cues and the shape of the outer ear. Include one example.",
        160,
    ),
    (
        "table",
        "Give a JSON array of 40 towns in the Pacific Northwest with distinct names and a nested object for state and county. Omit the introduction.",
        160,
    ),
    (
        "edit",
        "Rewrite the following INI file, changing only the timeout for the service called stream_06 to 70. Preserve every other line.\n"
        + "\n".join(f"[stream_{i:02}]\nport={8000 + i}\ntimeout=20" for i in range(20)),
        256,
    ),
    (
        "code",
        "Implement an LRU cache with get, put, and delete using a doubly linked list and dictionary. Use Python type annotations. Handle a zero capacity.",
        192,
    ),
    (
        "prose",
        "For a first year geology student, describe how a river forms an oxbow lake. Explain the role of erosion, deposition and flooding.",
        160,
    ),
    (
        "table",
        "List 35 common kitchen items in CSV. Include the columns object, likely_material, and typical_quantity. Include the header.",
        160,
    ),
    (
        "edit",
        "Return this catalog as plain text replacing the author of A05 with Mae. Preserve spacing and other lines.\n"
        + "\n".join(f"A{i:02}  volume {i}  by Noah" for i in range(48)),
        256,
    ),
    (
        "code",
        "In Python, build a streaming CSV summarizer with a one-pass mean and sample variance for each group. Show an example with missing values.",
        192,
    ),
    (
        "prose",
        "Explain why the same side of the Moon faces Earth and what libration lets observers see. Avoid formulas and define each technical term.",
        160,
    ),
    (
        "table",
        "Return only a JSON array with 35 different flower entries using keys name, color and typical_height_cm. Use integers for height.",
        160,
    ),
]
CHECKS = [
    (
        "math",
        "A store had 326 labels and used 14 each for 12 boxes. Reply with the number of labels remaining.",
        "158",
    ),
    (
        "extract",
        "Read the second value only. First PX4, second M6F, third T29. Reply with its three characters.",
        "M6F",
    ),
    (
        "json",
        "Emit only a JSON array of the odd positive integers in [9,0,-3,8,7,3,2,3] in original order.",
        [9, 7, 3, 3],
    ),
    (
        "language",
        "Solo devuelve el código de la bolsa roja. Azul es M8, rojo es J2, gris es S6.",
        "J2",
    ),
    (
        "sort",
        "Sort [15,3,31,0,3,-1] ascending and output just a JSON array.",
        [-1, 0, 3, 3, 15, 31],
    ),
    (
        "elapsed",
        "A meeting began at 10:52 and ended at 12:08 the same day. Give its length in minutes as a single number.",
        "76",
    ),
    ("language", "只输出三角形的标签。正方形为 F1，三角形为 H8，圆形为 J9。", "H8"),
    (
        "object",
        "Output only a JSON object mapping the lowercase keys oak and fir to their respective counts. There are eight oaks and four firs. Use integers.",
        {"oak": 8, "fir": 4},
    ),
    (
        "math",
        "A 25 percent discount applies to an item priced at 124. Give its final price as one number with no currency symbol.",
        "93",
    ),
    (
        "extract",
        "Find the second record for site K. Return only its value. K=8 J=4 A=3 K=5 K=1.",
        "5",
    ),
    (
        "unique",
        "Deduplicate [3,5,3,7,5,6,7] preserving order of first occurrence. Reply as a JSON array only.",
        [3, 5, 7, 6],
    ),
    (
        "date",
        "Return the date ten days after 2024-02-24, using YYYY-MM-DD only.",
        "2024-03-05",
    ),
]


def pairs():
    rows = [
        ("fresh-" + case, i, text, n, None) for i, (case, text, n) in enumerate(PROMPTS)
    ]
    rows += [
        (
            case,
            i,
            text,
            360,
            {"test": "exact" if isinstance(v, str) else "json", "expected": v},
        )
        for i, (case, text, v) in enumerate(CHECKS)
    ]
    for start in (0, 12):
        for passno in (0, 1):
            for i in range(12):
                ix = (i + 6 * passno) % 12
                gate = (0.35, 0.85)[((ix // 4) + ix + passno) % 2]
                yield gate, rows[start + ix]

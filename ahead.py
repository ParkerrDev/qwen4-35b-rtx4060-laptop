"""Read the first part of the expert file concurrently with a request. Linux only."""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import bench

MIB = 1 << 20
EXPERT_BYTES = 18119557120


def read_range(reader, offset, stop):
    buf = bytearray(2 * MIB)
    while offset < stop:
        view = memoryview(buf)[: min(len(buf), stop - offset)]
        size = os.preadv(reader, [view], offset)
        if size != len(view):
            raise OSError("Short expert read")
        offset += size


def start(pack, size, port, route, payload):
    with (Path(pack) / "experts.bin").open("rb", buffering=0) as f:
        if os.fstat(f.fileno()).st_size != EXPERT_BYTES:
            raise ValueError("Unexpected expert pack")
        if size not in (4, 8, 12, 16, 17):
            raise ValueError("Unexpected read size")
        end = min(size << 30, EXPERT_BYTES)
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [
                pool.submit(read_range, f.fileno(), offset, min(offset + 64 * MIB, end))
                for offset in range(0, end, 64 * MIB)
            ]
            reply = bench.api(port, route, payload)
            for job in jobs:
                job.result()
            return reply


def sender(pack, size):
    return partial(start, pack, size)


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    p.add_argument("--size", type=int, choices=(8, 17), required=True)
    p.add_argument("--port", type=int, default=8082)
    args = p.parse_args()
    print(
        json.dumps(
            bench.trial(
                args.port, *next(bench.tasks("cold")), send=sender(args.pack, args.size)
            )
        )
    )

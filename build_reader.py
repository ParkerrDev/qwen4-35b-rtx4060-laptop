"""Build a second executable from a local, trusted Strata Linux CUDA build."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import build_lab

SOURCE = "4a4056c54725e623625f81d449b8856800404ab44c0a6e5d9341abe65f5d38f1"
SIZE = 18119557120
EXPECTED = "0232efaced28f8517c21e2bf9fa1a8609517ea5cf0d911499770c522d260a199"
MANIFEST_SHA256 = "79f0802749ba80b1b3ab4af8344a58646405bcb941fdcdcae13cc210b4ff1838"
BLOCK = 16 << 20


def manifest(source):
    if source.stat().st_size != SIZE:
        raise ValueError("Wrong expert pack size")
    full = hashlib.sha256()
    rows = []
    with ThreadPoolExecutor(2) as pool, source.open("rb") as f:
        while chunk := f.read(BLOCK):
            job = pool.submit(hashlib.sha256, chunk)
            full.update(chunk)
            rows.append(job.result().hexdigest())
    if full.hexdigest() != EXPECTED:
        raise ValueError("Unverified pack")
    return rows


def patch(source):
    if build_lab.digest(source) != SOURCE:
        raise ValueError("Wrong version of expert_source.cpp")
    text = source.read_text()
    marker = '#ifdef _WIN32\n    const char* defer_env = std::getenv("STRATA_DEFERRED_REGISTER");'
    if text.count(marker) != 1:
        raise ValueError("Unexpected code layout")
    text = text.replace(
        marker,
        marker.replace("#ifdef _WIN32", "#if defined(_WIN32) || defined(__linux__)"),
    )

    anchor = "ArenaExpertSource::~ArenaExpertSource()"
    previous = "    if (arena_skip) {"
    if text.count(anchor) != 1 or text.count(previous) != 1:
        raise ValueError("unexpected source")
    helper = Path(__file__).with_name("read_blocks.inc").read_text()
    text = "#include <openssl/evp.h>\n" + text.replace(anchor, helper + "\n" + anchor)
    return text.replace(
        previous,
        """    const char* variant = std::getenv("STRATA_LAB_BLOCKS");
    if (variant && !arena_skip && !deferred && !from_gguf && !padded_ && shared_arena_file.empty() &&
        !by_need && want == 18119557120ull && n_layers == 40 && n_expert == 256 && blob == 1769488) {
        const bool direct = std::strcmp(variant,"direct") == 0;
        st = read_blocks(path, a->data(), readers, direct);
        why = direct ? "O_DIRECT, checked blocks" : "buffered, checked blocks";
        unbuffered = direct;
    } else if (arena_skip) {""",
    ).replace(
        "const bool unbuffered = experts_unbuffered(files, want + (uint64_t) blob, why);",
        "bool unbuffered = experts_unbuffered(files, want + (uint64_t) blob, why);",
    )


def build(folder, output, source):
    folder = folder.resolve()
    output = output.resolve()
    output.mkdir(mode=0o700, exist_ok=False)
    src = folder.parent / "src/core/expert_source.cpp"
    if hashlib.sha256(src.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Unverified Strata revision")
    if not source.is_file() or source.name != "experts.bin":
        raise ValueError("Pass a local Geode experts.bin")
    listing = output / "blocks.sha256"
    listing.write_text("".join(s + "\n" for s in manifest(source)))
    if build_lab.digest(listing) != MANIFEST_SHA256:
        raise ValueError("Unexpected SHA-256 list")
    (output / "blocks.inc").write_text(
        "".join(
            "{" + ",".join(str(v) for v in bytes.fromhex(row)) + "},\n"
            for row in listing.read_text().splitlines()
        )
    )
    modified = output / "expert_source.cpp"
    modified.write_text(patch(src))
    build_lab.relink(folder, output, src, modified, ["-lcrypto"])
    (output / "binary.sha256").write_text(build_lab.digest(output / "strata") + "\n")
    print(f"Checked loader in {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("output", type=Path)

    p.add_argument("experts", type=Path)
    args = p.parse_args()
    build(args.build, args.output, args.experts)

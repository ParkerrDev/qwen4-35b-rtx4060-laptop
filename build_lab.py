"""Link a separate, single-projection experiment using the local Linux CUDA Ninja build."""

import argparse
import hashlib
import shlex
import subprocess
from pathlib import Path

SOURCE = "4de709da01dfbed8b941e0a5430908f2ff7443251ad0da27cc596a1682a9e658"
PATCH = r"""
    const char* reference = std::getenv("STRATA_LAB_FC_REFERENCE");
    const char* candidate = std::getenv("STRATA_LAB_FC_REPLACEMENT");
    if (reference || candidate) {
        bool replaced = false;
        constexpr size_t bytes = 2048 * 64 * 18;
        for (const auto& [tensor, offset] : plan) {
            if (tensor->name != "fc_embedding.weight") continue;
            if (replaced || !reference || !candidate || tensor->cols != 2048 || tensor->rows != 2048 ||
                offset > host.size() || host.size() - offset < bytes) {
                err = "lab: invalid draft embedding layout";
                return false;
            }
            const auto load = [](const char* path, std::vector<uint8_t>& dst) {
                std::ifstream stream(path, std::ios::binary);
                return stream.read(reinterpret_cast<char*>(dst.data()), dst.size()) &&
                       stream.peek() == std::char_traits<char>::eof() && !stream.bad();
            };
            std::vector<uint8_t> data(bytes);
            if (!load(reference, data) || !std::equal(data.begin(), data.end(), host.data()+offset)) {
                err = "lab: projection differs from recorded Q4 reference";
                return false;
            }
            if (!load(candidate, data)) {
                err = "lab: invalid draft projection length";
                return false;
            }
            for (size_t i=0; i<bytes; i+=18) {
                if ((data[i+1] & 0x7c) == 0x7c) {
                    err = "lab: non-finite Q4 scale";
                    return false;
                }
            }
            std::copy(data.begin(), data.end(), host.data()+offset);
            std::fprintf(stderr, "strata lab: verified baseline, installed %zu bytes of draft fc_embedding.weight\n",bytes);
            replaced=true;
        }
        if (!replaced) { err = "lab: missing embedding projection"; return false; }
    }
"""
REFERENCE = "d772d2a5277a6d43be6dc8f165ab8f0d883ae4252379d9c85fff02551322dbf4"
DENSE = "1fdca385619570e16ea37ec3d613166e5deeb10c0e09c030c4337dfa366f4d31"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def relink(folder, output, src, modified, libraries=()):
    """Rebuild and check one local object, then link its replacement outside the source tree."""
    lines = subprocess.check_output(
        ["ninja", "-t", "commands", "strata"], cwd=folder, text=True
    ).splitlines()
    (compile_line,) = [l for l in lines if l.endswith(" -c " + str(src))]
    cc = shlex.split(compile_line)
    old_obj = folder / cc[cc.index("-o") + 1]
    if cc[0] != "/usr/bin/c++":
        raise ValueError("Expected GNU C++")
    opts = cc[: cc.index("-MD")]
    if any(s.startswith(("-o", "-fplugin", "-specs", "@")) for s in opts):
        raise ValueError("Unexpected build options")

    def compile_cpp(source, name):
        obj = output / name
        subprocess.run(
            opts + ["-c", str(source), "-o", str(obj)], cwd=folder, check=True
        )
        return obj

    if compile_cpp(src, "unmodified.o").read_bytes() != old_obj.read_bytes():
        raise ValueError("Rebuilt object differs from original")
    obj = compile_cpp(modified, "replacement.o")
    link = shlex.split(lines[-1])
    if link[:3] != [":", "&&", "/usr/bin/c++"] or link[-2:] != ["&&", ":"]:
        raise ValueError("Unexpected link")
    link = [s for s in link[2:-2] if not s.startswith("-Wl,--dependency-file=")]
    if link[link.index("-o") + 1] != "strata":
        raise ValueError("Unexpected binary")
    link[link.index("-o") + 1] = str(output / "strata")
    link.insert(link.index("libstrata_engine.a"), str(obj))
    link.extend(libraries)
    subprocess.run(link, cwd=folder, check=True)
    return cc


def build(folder, output, models):
    dense = (models / "qwen4-chaintuned/strata-v5/dense.bin").resolve()
    if digest(dense) != DENSE:
        raise ValueError("Expected the measured ChainTuned v5 head")
    folder = folder.resolve()
    output = output.resolve()
    output.mkdir(mode=0o700, exist_ok=False)
    src = folder.parent / "src/core/mtp.cpp"
    if hashlib.sha256(src.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Unverified Strata revision")
    marker = "    if (cudaMalloc((void**) &dense4_,"
    text = src.read_text()
    if text.count(marker) != 1:
        raise ValueError("Insertion point not unique")
    modified = output / "mtp.cpp"
    modified.write_text(
        "#include <fstream>\n#include <algorithm>\n"
        + text.replace(marker, PATCH + marker)
    )
    cc = relink(folder, output, src, modified)
    tool = output / "reference"
    subprocess.run(
        [
            cc[0],
            "-std=c++20",
            "-O2",
            "-I" + str(folder.parent / "include"),
            str(Path(__file__).resolve().with_name("reference.cpp")),
            str(folder / "libstrata_quant.a"),
            "-o",
            str(tool),
        ],
        cwd=output,
        check=True,
    )
    subprocess.run([str(tool), str(dense)], cwd=output, check=True)
    if digest(output / "runtime.q4") != REFERENCE:
        raise ValueError("Local Q4 projection differs from the measured reference")
    (output / "binary.sha256").write_text(digest(output / "strata") + "\n")
    print(f"Checked draft experiment in {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    args = p.parse_args()
    build(args.build, args.output, args.models)

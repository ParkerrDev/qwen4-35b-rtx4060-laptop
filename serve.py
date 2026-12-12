"""Start a private Strata server with one of the measured profiles."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path
from string import Template

import build_lab
import build_reader

CONFIG = Path(__file__).resolve().parent / "config"
HEADS = {
    "chain2": ("strata-v5", 2),
    "chain3": ("strata-v5", 3),
    "chain4": ("strata-v5", 4),
    "chain3-v3": ("strata", 3),
    "chain3-short": ("strata-v5", 3),
    "chain3-lazy": ("strata-v5", 3),
    "chain3-observed": ("strata-v5", 3),
    "chain3-lookup4": ("strata-v5", 3),
}
PROFILES = (
    "lookup16",
    "original",
    "lookup12",
    "adaptive",
    "match6",
    "df6",
    "probeoff",
    *HEADS,
)
DRAFT = "qwen4-dflash2-selq4.pack"


def profile(name, strata, models, run, port):
    if name not in PROFILES:
        raise ValueError(f"Unknown profile {name}")
    if not 1 <= port <= 65535:
        raise ValueError("Port must be in 1..65535")
    paths = {"STRATA": str(strata), "MODELS": str(models), "RUN": str(run)}

    def expand(obj):
        if isinstance(obj, list):
            return [expand(v) for v in obj]
        if isinstance(obj, dict):
            return {key: expand(v) for key, v in obj.items()}
        if isinstance(obj, str):
            return Template(obj).substitute(paths)
        return obj

    config = expand(json.loads((CONFIG / "tuned.json").read_text()))
    config["port"] = port
    args = config["args"]
    idx = args.index("--lookup-max-t")
    if name in ("original", "df6"):
        del args[idx : idx + 2]
    if name == "original":
        config["vision"]["preload"] = True
    elif name == "lookup12":
        args[idx + 1] = "12"
    elif name == "adaptive":
        args.extend(["--lookup-sizes", "3,4,6,8,12,16"])
    elif name == "match6":
        args.extend(["--suffix-draft", "6"])
    elif name == "df6":
        args[args.index("--spec") + 1] = "6"
        args.extend(
            [
                "--draft",
                "dflash2",
                "--draft-model",
                str(models / DRAFT),
                "--draft-fallback",
                "none",
                "--draft-conf",
                "0.35",
                "--draft-cap",
                "6",
            ]
        )
        config["plan"].update(drafter="dflash2", spec=6)
    elif name in HEADS:
        directory, depth = HEADS[name]
        mtp = models / "qwen4-chaintuned" / directory
        if name == "chain3-short":
            mtp = run / "mtp-short"
        args[args.index("--mtp") + 1] = str(mtp)
        args[args.index("--spec") + 1] = str(depth)
        args.extend(["--spec-min-p", "0.35", "--mtp-q4", "all"])
        config["plan"]["spec"] = depth
        config["env"] = {"STRATA_PLE_PROBE": "0", "STRATA_ARENA_THREADS": "16"}
        if name == "chain3-lazy":
            config["env"]["STRATA_GEMM_WARM"] = "0"
        if name == "chain3-lookup4":
            args.extend(["--lookup-chain", "4"])
        if name in ("chain3-observed", "chain3-lookup4"):
            config["env"]["STRATA_GEMM_WARM_STEP"] = "0"
    elif name == "probeoff":
        config["env"] = {"STRATA_PLE_PROBE": "0"}
    return config


def link_short_head(models, run):
    """Use the original vocabulary with the v5 projections and experts."""
    dst = run / "mtp-short"
    dst.mkdir()
    for name in (
        "dense.bin",
        "dense.txt",
        "experts.bin",
        "experts.txt",
        "draft_vocab.bin",
    ):
        source = models / "qwen4-chaintuned/strata-v5"
        if name == "draft_vocab.bin":
            source = models / "qwen4-35b-a3b-geode-q4i/mtp"
        (dst / name).symlink_to((source / name).absolute())


def required(config, models):
    strata = Path(config["cwd"])
    yield strata / ".venv/bin/python"
    yield strata / "serve/server.py"
    yield Path(config["exe"])
    args = config["args"]
    mtp = Path(args[args.index("--mtp") + 1])
    if mtp.name == "mtp-short":
        for name in (
            "dense.bin",
            "dense.txt",
            "experts.bin",
            "experts.txt",
            "draft_vocab.bin",
        ):
            yield mtp / name
    for manifest in ("SHA256SUMS", "CHAIN-SHA256SUMS"):
        for line in (CONFIG / manifest).read_text().splitlines():
            file = models / line.split("  ", 1)[1]
            if file.parent == mtp or (
                manifest == "SHA256SUMS" and file.parent.name != "mtp"
            ):
                yield file
    if config["plan"]["drafter"] == "dflash2":
        yield models / DRAFT


GROUPED = {
    "STRATA_SIDE_MIXER": "2",
    "STRATA_Q4I_GROUP": "1",
    "STRATA_GDN_QZ_GROUP": "1",
}
POLICIES = {
    "on-demand": {"STRATA_WINDOW_WARM": "0"},
    "cost3": {"STRATA_SPEC_COST": "1"},
    "cost4": {"STRATA_SPEC_COST": "1"},
    "branch": GROUPED,
    "fused": {
        **GROUPED,
        "STRATA_HC_UPMIX": "1",
        "STRATA_QSA_ROWS": "1",
        "STRATA_GU_SWIGLU": "1",
        "STRATA_B6_MMVQ_ROWS": "1",
        "STRATA_ATTN_DAILY": "1",
        "STRATA_GR_UP75": "1",
    },
    "headpipe": {"STRATA_MTP_ATTN_PIPE": "1", "STRATA_MTP_HIGH_PRIO": "1"},
}


def apply_policy(config, name):
    config["env"].update(POLICIES[name])
    if name == "cost4":
        args = config["args"]
        args[args.index("--spec") + 1] = "4"
        config["plan"]["spec"] = 4


def projection(config, directory, replacement):
    """Only the separate test binary consumes an extra local projection."""
    root = directory.resolve()
    binary = root / "strata"
    reference = root / "runtime.q4"
    if build_lab.digest(reference) != build_lab.REFERENCE:
        raise ValueError("Wrong v5 reference")
    if build_lab.digest(binary) != (root / "binary.sha256").read_text().strip():
        raise ValueError("Experimental binary changed since build")
    candidate = replacement.resolve() if replacement else reference
    if not candidate.is_file() or candidate.stat().st_size != 2048 * 64 * 18:
        raise ValueError("Expected a 2048 by 2048 Q4_0 projection")
    config["exe"] = str(binary)
    config["env"].update(
        STRATA_LAB_FC_REFERENCE=str(reference), STRATA_LAB_FC_REPLACEMENT=str(candidate)
    )


def verified_reader(path):
    exe = path / "strata"
    checksum = path / "binary.sha256"
    manifest = path / "blocks.sha256"
    if (
        not all(f.is_file() for f in (exe, checksum, manifest))
        or build_lab.digest(manifest) != build_reader.MANIFEST_SHA256
        or build_lab.digest(exe) != checksum.read_text().strip()
    ):
        raise ValueError("Reader binary or manifest missing or changed")
    return exe


def retain_experts(config, stack, root=Path("/dev/shm")):
    """Keep one private, server-scoped arena across unloaded intervals."""
    capacity = 18_121_334_784
    if not root.is_dir() or shutil.disk_usage(root).free < capacity:
        raise ValueError(
            "Retaining the experts requires at least 16.88 GiB free in /dev/shm"
        )
    directory = stack.enter_context(
        tempfile.TemporaryDirectory(prefix="qwen4-arena-", dir=root)
    )
    config["args"].extend(["--shared-expert-arena", str(Path(directory) / "experts")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES, nargs="?", default="lookup16")
    parser.add_argument("--strata", type=Path, default=Path.cwd() / "strata-nvfp4")
    parser.add_argument("--models", type=Path, default=Path.cwd() / "models")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check paths and exit before loading anything",
    )
    parser.add_argument("--lab", type=Path, help="Directory created by build_lab.py")
    parser.add_argument(
        "--projection",
        type=Path,
        help="Optional local v5 Q4_0 draft embedding projection",
    )
    parser.add_argument(
        "--policy", choices=POLICIES, help="One experimental chain3-observed variation"
    )
    parser.add_argument("--reader", choices=["layers", "buffered", "direct"])
    parser.add_argument(
        "--reader-build", type=Path, help="Directory produced by build_reader.py"
    )
    parser.add_argument(
        "--coupled", action="store_true", help="Sample MTP drafts with the target draw"
    )
    parser.add_argument(
        "--retain-experts",
        action="store_true",
        help="Linux only. Keep 16.88 GiB in /dev/shm during idle unloads until this launcher exits.",
    )
    opts = parser.parse_args()
    if opts.retain_experts and (
        opts.profile != "chain3-observed"
        or opts.policy
        or opts.reader
        or opts.coupled
        or opts.lab
    ):
        parser.error("Use --retain-experts alone with chain3-observed")

    if bool(opts.reader) != bool(opts.reader_build):
        parser.error("Use --reader with --reader-build")
    if (opts.reader or opts.coupled) and (
        opts.profile != "chain3-observed"
        or opts.lab
        or opts.policy
        or (opts.coupled and opts.reader)
    ):
        parser.error("Choose one experiment on chain3-observed")

    if opts.policy and (opts.profile != "chain3-observed" or opts.lab):
        parser.error("Use --policy with unmodified chain3-observed weights")
    if opts.projection and not opts.lab:
        parser.error("--projection requires --lab")
    if opts.lab and opts.profile != "chain3-observed":
        parser.error("The projection experiment requires chain3-observed")
    strata, models = opts.strata.resolve(), opts.models.resolve()
    with ExitStack() as stack, tempfile.TemporaryDirectory(prefix="qwen4-") as tmp:
        run = Path(tmp)
        if opts.profile == "chain3-short":
            link_short_head(models, run)
        config = profile(opts.profile, strata, models, run, opts.port)
        if opts.retain_experts:
            try:
                retain_experts(config, stack)
            except ValueError as exc:
                parser.error(str(exc))
        if opts.coupled:
            config["args"].append("--coupled-draft")
        if opts.reader:
            try:
                config["exe"] = str(verified_reader(opts.reader_build.resolve()))
            except ValueError as exc:
                parser.error(str(exc))
            if opts.reader == "layers":
                config["env"]["STRATA_DEFERRED_REGISTER"] = "1"
            else:
                config["env"]["STRATA_LAB_BLOCKS"] = opts.reader
        if opts.policy:
            apply_policy(config, opts.policy)
        if opts.lab:
            projection(config, opts.lab, opts.projection)
        missing = [str(p) for p in required(config, models) if not p.is_file()]
        if missing:
            parser.error("Missing files\n" + "\n".join(missing))
        for path in (config["exe"], strata / ".venv/bin/python"):
            if not os.access(path, os.X_OK):
                parser.error(f"Missing execute permission for {path}")
        if opts.check:
            print(
                f"{opts.profile} files found. Verify the model bytes with the applicable manifests in config/."
            )
            return
        cfg = run / "profile.json"
        cfg.write_text(json.dumps(config))
        shared = CONFIG / "shared-settings.json"
        (run / "profile.shared-settings.json").write_bytes(shared.read_bytes())
        cmd = [
            str(strata / ".venv/bin/python"),
            "serve/server.py",
            "--engine",
            "strata",
            "--config",
            str(cfg),
            "--host",
            "127.0.0.1",
            "--port",
            str(opts.port),
            "--lazy",
            "--idle-unload",
            "600",
        ]
        try:
            return subprocess.call(cmd, cwd=strata)
        except KeyboardInterrupt:
            return 130


if __name__ == "__main__":
    raise SystemExit(main())

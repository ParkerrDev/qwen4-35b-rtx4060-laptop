"""Start a private Strata server with one of the measured profiles."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from string import Template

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
    opts = parser.parse_args()
    strata, models = opts.strata.resolve(), opts.models.resolve()
    with tempfile.TemporaryDirectory(prefix="qwen4-") as tmp:
        run = Path(tmp)
        if opts.profile == "chain3-short":
            link_short_head(models, run)
        config = profile(opts.profile, strata, models, run, opts.port)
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

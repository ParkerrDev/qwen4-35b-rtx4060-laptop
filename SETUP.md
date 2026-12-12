# Run the profiles

The measured system ran Linux with an NVIDIA GPU of compute capability 8.9. These steps use Bash, Git, curl, GNU coreutils, uv, a CUDA toolkit with nvcc, a compatible C++ compiler, CMake and Ninja. Start in the root of this repository. The instructions use a separate checkout of the engine and a private Python environment.

## 1. Build Strata

```sh
git clone https://github.com/sergqwer/strata-nvfp4.git strata-nvfp4
(
  set -e
  cd strata-nvfp4
  git checkout --detach 29156b37dd880b409fe84daee252cc15ce547ccb
  uv venv --python 3.12
  uv pip install -r requirements.txt
  cmake -S . -B build-q4lite-sm89 -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89-real \
    -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_SPLIT=OFF
  cmake --build build-q4lite-sm89 --target strata
)
```

The GPU target is specific to Ada. On other GPUs, select the right CUDA architecture for that card and review the memory settings before loading the model. The reported performance applies to the [measured laptop](FINDINGS.md).

## 2. Get the weights

```sh
./download.sh
python3 serve.py --check
```

The [download script](download.sh) fetches **51,807,803,098 bytes** across 21 files into `models/`. Leave additional space for the build. It checks [SHA-256 digests](config/SHA256SUMS) before moving completed files into place. Existing files must match. Interrupted downloads use `.part` files. Remove just the affected partial file to restart a failed transfer if the server refuses to resume.

The Geode pack supplies the dense weights, expert pack, vocabulary, embeddings, MTP, control vector and image projection. The second Q4_K_M shard supplies the PLE lookup table. The other two shards and the Geode FP8 table are unnecessary here. Running the upstream planner can choose a different table.

Already have both model directories? Use `./download.sh /path/to/models` to verify existing files and fetch missing ones. Supply `--models /path/to/models --strata /path/to/strata-nvfp4` to the launcher. Its `--check` option checks paths and executable permissions only.

## 3. Start one profile

```sh
python3 serve.py lookup16
```

The launcher starts a foreground server on loopback. The first request loads the model and 600 idle seconds unload it. The launcher uses a temporary directory for the expanded config, shared settings and log. Ctrl+C stops the foreground run. There are no desktop services, GPU exclusivity changes or power settings to install. Leave enough free VRAM before starting. Use `--port 8099` on both programs if 8082 is occupied.

The [template](config/tuned.json) and [shared setting](config/shared-settings.json) capture the measured model behavior, including Geode's optional control vector at scale 0.625 on layers 13 through 32. Both original and tuned runs had that option enabled. The image encoder runs in the engine. The unused external vision executable field is inherited from the upstream profile.

## 4. Measure it

In another terminal, starting with a freshly launched and still unloaded server, run the following. Each output path must be new.

```sh
mkdir -p runs
python3 bench.py cold --out runs/tuned-cold.jsonl
python3 bench.py warm --out runs/tuned-warm.jsonl
python3 bench.py checks --out runs/tuned-checks.jsonl
python3 bench.py sampled --out runs/tuned-sampled.jsonl
python3 report.py runs/tuned-warm.jsonl runs/tuned-sampled.jsonl
```

Repeat with `python3 serve.py original` and separate output names. Restart between cold runs. For a closer replication, repeat the warm suite twice per profile, alternating profiles. See the [trial order](FINDINGS.md) for the exact sequence and differences between passes. The warm suite excludes the cold request from its timings. The client refuses a cold run if the model is already loaded.

`python3 bench.py long` sends a sequence of retrieval, tool and image requests, ending with a prompt near 125K tokens and another tool check. Use it on an idle dedicated server with the full context limit. It can occupy the GPU for several minutes. `python3 bench.py image` and `python3 bench.py tool` run individual checks. The JSONL output uses `ok`, `tool_ok` or `passed` for checks. A completed run can contain failed checks.

## Alternative drafts

The launcher also accepts `lookup12`, `adaptive`, `match6` and `df6`. Of these four profiles, only `df6` requires another model. To repeat that experiment, get `config.json` and `model.safetensors` from [the tested RadixArk revision](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) in `models/dflash2/`. Run the pinned fork's packer from the project root.

```sh
strata-nvfp4/.venv/bin/python strata-nvfp4/tools/dflash2_pack.py \
  models/dflash2/model.safetensors models/dflash2/config.json \
  models/qwen4-dflash2-selq4.pack --q4_0 --q4_0-selector
sha256sum models/qwen4-dflash2-selq4.pack
```

The measured pack had SHA-256 `d6676db4a3979dc9ab930a7caec7c83928e9063f259180e05d90ca2d3b48e629`. The pack and the source weights are excluded from Git.

## Test a chain-tuned draft head

The [second round](RETUNE.md) keeps the Geode target, its sampling settings, vision support and the full 131,072-token context. After the base download, fetch the two draft heads from [the pinned ChainTuned snapshot](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned/tree/30ff672f8a998cc25b56a22bedf280125a090f41). The two directories together take about 1.04 GB with separate copies of the shared files.

```sh
./download.sh models chain
python3 serve.py chain3 --check
python3 serve.py chain3
```

Run the cold, warm, checks and sampled commands in section 4 in another terminal, with a fresh output path for each run. Run `python3 serve.py chain3-observed` to warm previously recorded shapes or `python3 serve.py chain3-lazy` to defer that work. Use `python3 bench.py holdout` for the additional twelve tests. To compare with the original draft layer, restart the server with `python3 serve.py lookup16`. The optional `probeoff` profile uses the base files alone and skips the startup diagnostic for direct reads. Keep the diagnostic on unfamiliar storage.

| Profile | Draft head | Max drafts | Distinguishing setting |
| :--- | :--- | ---: | :--- |
| `chain2` | v5 | 2 | Same depth as lookup16 |
| `chain3` | v5 | 3 | Published draft vocabulary |
| `chain4` | v5 | 4 | Longer speculation |
| `chain3-v3` | v3 | 3 | Earlier head |
| `chain3-short` | v5 | 3 | Original Geode draft vocabulary via temporary links |
| `chain3-lazy` | v5 | 3 | Skip prompt matrix kernel warmup |
| `chain3-observed` | v5 | 3 | Warm the recorded matrix shapes without expanding the set |

All seven set `--mtp-q4 all --spec-min-p 0.35`, use 16 expert readers and omit the direct-read speed diagnostic. The original auto-tuned PCIe policy remains on. Download verification uses [the additional SHA-256 manifest](config/CHAIN-SHA256SUMS). No model weights are in this repository.

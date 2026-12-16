# Qwen4 35B on an RTX 4060 Laptop

How I ran Qwen4-35B-A3B with a 131,072-token context on an 8 GB laptop GPU and 64 GB of RAM.

<details>
<summary><b>Test setup and results</b></summary>

[Eight individual runs](results/windows/runs.csv) · [Windows test method](WINDOWS.md)

**Two of four storage-cold tests finished below ten seconds** when I [deferred speculative verification setup](WINDOWS.md). The first replies took 9.742 to 12.634 seconds with the expert file fully evicted. The four matched controls took 10.408 to 13.490 seconds. Both versions passed the same 17 of 20 answer checks. The new option stays off because it missed the speed target twice and showed no consistent throughput gain.

Across [all 21 unmodified starts](results/windows/all-controls.csv) with varied cache conditions, `chain3-observed` met the target 11 times. The range was 6.825 to 13.490 seconds. A separate [optional launcher setting](LOADING.md) cut a repeat load from 12.573 to 6.209 seconds by keeping 16.88 GiB in host memory while the engine was unloaded.

**The fastest 15-request mixed run reached 132.86 tok/s.** All eleven control runs pooled to 116.10 tok/s over 165 mixed requests and 108.13 tok/s over 88 sampled requests. This includes a 64.25 tok/s run during heavy CPU activity. The [earlier seven runs](DRAFTS.md) reached 127.06 mixed and 108.14 sampled against the earlier baseline of 120.48 and 109.30. System load varied, so the difference between rounds cannot be attributed to a profile change.

**Does improving the draft model make the engine faster?** Two trained Q4 projections cut held-out projection error by about 22%. Both missed the startup target. I kept the original head. [The projection study](DRAFTS.md) includes response checks, GPU settings, memory readings and [all 12 runs](results/policy/runs.csv).

**Asking several questions about one document?** The [local client](ask_document.py) marks the end of the shared text for Strata. For 4,127-token prompts, the average follow-up fell from 2.69 to 0.29 seconds. [The retest](FOLLOWUP.md) includes the longer prompts, one cache miss, all the formatting checks and the slower configurations.

[Second-round results](RETUNE.md) · [Run the new profiles](SETUP.md#test-a-chain-tuned-draft-head) · [Per-run CSV](results/retune/runs.csv) · [Pooled CSV](results/retune/pooled.csv)

</details>

<details>
<summary><a name="first-round-with-the-original-draft-head"></a><b>First round with the original draft head</b></summary>

**Cold text requests finished about five seconds sooner.** Repetitive edits decoded 19.6% faster. The mixed workload barely moved, and short answers and JSON slowed down.

![Warm decode speed by workload. Repetitive edits went from 145.3 to 173.7 tokens per second, and all five workloads together went from 118.9 to 120.0.](results/throughput.svg)

[Full results](FINDINGS.md) · [Setup and reproduction](SETUP.md) · [Tuned profile](config/tuned.json) · [CSV](results/summary.csv) · [Raw trials](results/raw)

</details>

<details>
<summary><a name="choosing-between-the-two-original-profiles"></a><b>Choosing between the two original profiles</b></summary>

| Workload | Profile | Why |
|:--|:--|:--|
| Rewriting existing files | `lookup16` | Six bounded edits averaged 2.10 seconds each, down from 2.38. Three whole-function edits saved 0.45 seconds in total. |
| Short replies and inventory JSON | `original` | Short replies averaged 0.68 seconds instead of 0.72. JSON decoding was faster too. |
| Mostly text, occasional pictures | `lookup16` | Mean time to a complete answer after unloading fell from 17.86 to 12.92 seconds across two trials per profile. The first image now pays the initialization cost. |

The profiles differ in two places. The original preloads vision and uses the fork's default prompt lookup. The tuned profile sets `vision.preload` to `false` and adds `--lookup-max-t 16`. Native multi-token prediction (MTP) stays at depth two. Both use the same quantized model, control vector and Q4_K_M lookup table.

</details>

<details>
<summary><a name="read-the-numbers"></a><b>Read the numbers</b></summary>

Run this with Python 3.12 or newer. It checks the committed CSV and chart against the per-request measurements. No GPU, model download or Python packages are needed.

```sh
git clone https://github.com/ParkerrDev/qwen4-35b-rtx4060-laptop.git
cd qwen4-35b-rtx4060-laptop
python3 report.py
python3 retune.py
python3 followup.py
python3 prefix_bench.py
python3 format_bench.py
python3 policy.py
python3 policy.py --pooled
python3 policy.py --starts
python3 cold_bench.py
python3 loading.py
python3 loading.py --controls
python3 threshold.py
python3 threshold.py --paired
python3 window_bench.py
python3 window_bench.py --pooled
python3 window_bench.py --controls
python3 -m unittest discover -s tests
```

To run inference, [build the pinned engine and download the verified files](SETUP.md). The launcher binds to `127.0.0.1:8082` and leaves existing configuration files alone. The benchmark client sends synthetic requests and records timing counters and output hashes. It never runs generated code or calls the declared weather tool.

</details>

<details>
<summary><a name="test-machine"></a><b>Test machine</b></summary>

ASUS ROG Strix G16 G614JVR, Core i9-14900HX, 64 GB RAM, GeForce RTX 4060 Laptop GPU with 8,188 MiB of VRAM. The GPU power limit was **55 W**. Strata splits work between the CPU and GPU, so system RAM and the host processor matter. The longest successful retrieval covered 125,347 prompt tokens, including 16,384 cached tokens.

</details>

<details>
<summary><a name="sources-and-license"></a><b>Sources and license</b></summary>

This project uses [sergqwer's Strata fork](https://github.com/sergqwer/strata-nvfp4/tree/29156b37dd880b409fe84daee252cc15ce547ccb), [Geode q4i](https://huggingface.co/Maximilian228/Geode-Qwen4-35B-A3B-q4i-Strata/tree/08036c995e44bdced40757994cc8ddf634ad033b) and a [ggml-org GGUF shard](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf). The [4060 Strata experiment log](https://github.com/RibatTRW/qwen4-35b-rtx4060-strata/blob/HEAD/benchmarks/EXPERIMENT_LOG.md) was a useful reference for prompt lookup. All measurements reported here came from this laptop.

[MIT](LICENSE) covers the original code, configuration, documentation and measurements here. Download the engine and weights separately under their own terms.

</details>

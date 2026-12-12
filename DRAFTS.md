# Does a closer Q4 projection improve live decoding?

**I kept the existing draft head.** Both trained versions reduced projection error by about 22%. Neither passed the deployment checks. The unchanged server set a new single-run high of **132.86 tok/s**, up from 130.96 on the same 15 prompts. The other two unmodified runs this round reached 125.01 and 120.26. That spread matters when a change appears to save only a few percent.

[All runs](results/policy/runs.csv) · [Per-request data](results/policy/) · [Test code](policy.py) · [Build the experiment](build_lab.py)

## Which number should I expect?

I pooled the [three original runs](results/retune/requests.jsonl) labeled `seenA`, `seenB` and `seenC`, [one retest](results/lookup/chain3-observed.jsonl) and the three controls on the regular binary below. The two lab controls used a separately linked binary and stayed out of this pool. The baseline comes from [the earlier lookup16 trials](results/retune/pooled.csv). It ran at different times and under different system load.

| Workload | Current requests | Earlier lookup16, tok/s | Current, tok/s | Change | Mean current wall time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 105 | 120.48 | 127.06 | +5.46% | 1.725 s |
| Repetitive edits | 21 | 171.43 | 178.02 | +3.84% | 2.068 s |
| New code | 21 | 103.56 | 110.73 | +6.92% | 2.149 s |
| Prose | 21 | 103.24 | 108.70 | +5.29% | 1.926 s |
| JSON inventory | 21 | 117.74 | 123.10 | +4.55% | 1.777 s |
| Short answers | 21 | 84.90 | 92.38 | +8.81% | 0.706 s |
| Sampled separately | 56 | 109.30 | 108.14 | -1.06% | 2.246 s |

The seven completed starts took 6.825 to 9.528 seconds, with a median of 8.791 seconds. The first three start times are in [the earlier startup ledger](results/retune/starts.jsonl). The best individual edit run reached 185.74 tok/s. Sampled output was slower overall than the historical baseline. That comparison includes the unusually slow final control.

## What changed in the model

I kept the [Geode q4i target](https://huggingface.co/Maximilian228/Geode-Qwen4-35B-A3B-q4i-Strata) and [ChainTuned v5 head](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned) on the 8 GB RTX 4060 Laptop GPU. I changed one 2,048 by 2,048 projection, `fc_embedding.weight`, which maps the token embedding into the draft model. The hidden-state projection, target weights, expert files, tokenizer, vocabulary, draft depth, verifier and sampling settings all stayed fixed.

The training objective was to bring this Q4 projection closer to its Q8 counterpart on local token embeddings. The search started from activation fitting and coefficient deletion. One method searched randomly and another bred and mutated candidates. The comparison below uses the 30-minute checkpoint at seed 17 for both methods. The two learned projections and the reference each occupy 2,359,296 bytes. All three use the same dense Q4_0 kernel. Setting coefficients to zero in a dense matrix does not automatically save compute time.

## Results

Projection error is total squared residual divided by total squared Q8 output over the same 1,024 held-out token IDs. Lower is better. Draft acceptance is accepted proposals divided by proposals offered across the five deterministic workloads. The response checks use eight complete-answer cases and twelve additional ones. Results include failures.

| Projection in run order | Projection error | Draft acceptance | Mixed tok/s | Sampled tok/s | Cold reply | Checks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Standard Q4, first](results/policy/baseQ.jsonl) | 0.65460% | 77.99% | 127.10 | 110.73 | 8.486 s | 19/20 |
| [Random search](results/policy/randQ.jsonl) | 0.50997% | 78.28% | 125.65 | 110.74 | 12.964 s | 17/20 |
| [Genetic search](results/policy/genQ.jsonl) | 0.50993% | 75.21% | 118.10 | 104.81 | 10.902 s | 18/20 |
| [Standard Q4, last](results/policy/endQ.jsonl) | 0.65460% | 76.00% | 118.08 | 103.75 | 9.416 s | 19/20 |

The two standard runs pooled at 122.42 tok/s and 76.98% acceptance. Random search came out ahead of those pooled values but behind the first run on mixed speed. The genetic version was close to the closing control. There is one run per learned version. This order and sample size cannot separate changes in system load from the effect of the weights. The same seed can yield different outputs when the runtime moves experts between CPU and GPU.

All four runs missed arithmetic. Both trained versions also missed the Chinese extraction case. Random search missed a filtering task too. A separate [live check](results/policy/verifyLive.jsonl) on the unchanged production service also scored 17/20 with the same three misses as random search. The arithmetic and filtering answer hashes matched between those two runs. These results give no reliable evidence of a quality gain or of the trained weights causing those misses.

The 16.88 GiB of experts loaded at 4.26, 3.63, 2.94 and 3.44 GiB/s respectively. Device-wide memory monitoring every 250 ms saw just 287 MiB free briefly in the random-search run, compared with 759 MiB in both controls and the genetic run. The readings include other processes. I could not attribute the dip to the projection. No power, memory-lock or operating-system settings changed.

## Runtime tests

The production binary still uses the [observed-shape profile](RETUNE.md). I tested its optional cost-aware draft policy at depths three and four. The engine compares the expected value of another proposal with the measured cost of verifying it. It can stop a draft chain early. The control ran before and after this screen. The first attempt at the closing control was interrupted during startup before it produced a timed response. The table includes its complete rerun. A compiler was also active during part of that rerun.

| Profile | Cold reply | Mixed tok/s | Sampled tok/s | Mixed seconds |
| :--- | ---: | ---: | ---: | ---: |
| [Control, first](results/policy/refA.jsonl) | 8.661 s | 132.86 | 115.10 | 23.847 |
| [Cost-aware, depth 3](results/policy/costA.jsonl) | 8.725 s | 126.87 | 112.77 | 26.278 |
| [Cost-aware, depth 4](results/policy/cost4A.jsonl) | 9.430 s | 123.28 | 115.56 | 26.653 |
| [Control, last](results/policy/refB2.jsonl) | 8.791 s | 125.01 | 105.31 | 26.975 |

I also ran three CUDA variations with the unmodified binary. `branch` enables parallel work inside the verifier and grouped Q4I projections. `fused` adds the optional fused operations and alternative attention and matrix kernels in [the profile definitions](serve.py). `headpipe` requests pipelined draft attention and high-priority draft streams. These are requested settings. A kernel can fall back based on tensor shape and hardware. The data do not isolate individual kernel effects.

| Profile | Cold reply | Mixed tok/s | Sampled tok/s | Minimum free VRAM |
| :--- | ---: | ---: | ---: | ---: |
| [Parallel branches](results/policy/gpuA.jsonl) | 7.571 s | 126.19 | 107.23 | 761 MiB |
| [Fused kernels](results/policy/gpuB.jsonl) | 9.299 s | 119.46 | 96.82 | 763 MiB |
| [Draft pipeline](results/policy/gpuC.jsonl) | 9.927 s | 124.10 | 105.77 | 759 MiB |
| [Control, last](results/policy/gpuEnd.jsonl) | 9.051 s | 120.26 | 85.57 | 761 MiB |

A compiler was active during the closing control's sampled requests. The effect on the result is unknown. I retained all eight requests in the pooled comparison. The difference between any two runs on this shared machine may reflect system load. No tested variation beat the fastest control on mixed speed.

All cold timings start immediately before sending a short request to a running lazy server with unloaded weights. They end when the full reply arrives. I left filesystem caches intact. Mixed speed pools timed tokens over decode time. Mixed seconds sum elapsed times for the same 15 requests and include prefill. The sampled suite has eight other requests. Retrieval and a tool call run within the warm suite, outside the aggregate speed. Only runs labeled `full` in [the index](results/policy/index.jsonl) include all 20 correctness checks. A blank column means unmeasured.

## Standalone cold starts and live checks

**Eleven of 13 recorded control replies met the 10-second target.** This count combines the seven full throughput runs and six additional starts on the unchanged binary and settings in this study. It counts only completed, timed cold requests. It excludes assisted starts, lab binaries, and load-only calls. A slow restart is still possible.

- The [public lab launcher](results/policy/launch.jsonl) with the reference projection returned the expected number in 12.052 seconds. The [regular service](results/policy/restartLive.jsonl) took 10.941 seconds. Its 16.88 GiB of expert data loaded at 2.76 GiB/s.
- A separate [read-ahead trial](results/policy/coldpilot.jsonl) started with a 10.254-second unassisted pilot. The next test could not bind the same port, so I restarted the comparison with a fresh loopback port for each worker and kept the pilot separate.
- Four pairs used the same configuration and request. I reversed the order within pairs, starting with control, read-ahead, read-ahead and control respectively. The [test client](cold_bench.py) starts four buffered readers for the native dense file and two draft files when the request timer starts. It waits for both the readers and the model. The engine already [overlaps expert reads with other setup](https://github.com/sergqwer/strata-nvfp4/blob/29156b37dd880b409fe84daee252cc15ce547ccb/src/program/generate.cpp#L6416). I left its settings alone.
- The ordinary starts averaged 9.562 seconds, compared with 9.750 for read-ahead. Read-ahead was slower in three pairs. All eight answers had the same hash. Available memory and cached bytes varied. The ledger records both in bytes. Extra readers stay off.
- The two returns to the production service after the pilot and the pairs used explicit load calls that took 11.134 and 10.365 seconds. Neither call requested an answer.

The [live capability test](results/policy/contextLive.jsonl) passed all six cases. The model recalled the requested marker at 14,197, 32,547 and 125,347 input tokens, identified the image color and produced both tool calls. The longest input included 16,384 cached tokens and took 75.964 seconds to answer. These checks test specific capabilities. They do not measure general long-context reasoning.

## Reproduction

Summarize the stored measurements without a server.

```sh
python3 policy.py
python3 policy.py --pooled
python3 policy.py --starts
python3 cold_bench.py
python3 -m unittest discover -s tests
```

For a live screen, follow the [setup instructions](SETUP.md) including the v5 draft files. Start a fresh server for each configuration. Omit `--policy` for the control. The other choices are `cost3`, `cost4`, `branch`, `fused` and `headpipe`.

```sh
python3 serve.py chain3-observed --policy cost3
```

Run from a second shell against that unloaded server.

```sh
python3 policy.py --run speed --out cost3-local.jsonl
```

To compare ordinary and assisted cold replies instead, use a fresh unloaded control server before each of these two commands. Replace `models` with the local weights directory. The second command also reads the dense and draft files.

```sh
python3 cold_bench.py --run
python3 cold_bench.py --run --read-ahead models
```

### Test a local projection

The optional lab build is specific to the pinned Linux CUDA checkout, GNU C++, Ninja and the Qwen4 build directory from setup. Use your own trusted local build. It compares a fresh unmodified object with the original, compiles a separate copy of the draft loader and links the executable outside the checkout. The [reference exporter](reference.cpp) uses the engine's quantization library to reproduce the exact Q4_0 bytes for the measured v5 input file. Both the source file and the exported projection must match the stored SHA-256 digests.

```sh
python3 build_lab.py strata-nvfp4/build-q4lite-sm89 projection-lab
python3 serve.py chain3-observed --lab projection-lab
```

Without a candidate, the lab reloads the original reference as the control. To measure a trained matrix, append `--projection /path/to/v5.q4` to the server command. The loader compares its own freshly quantized projection byte for byte with the reference before copying the supplied projection into the same spot. It checks size and rejects nonfinite scales. Use runtime row order, 64 consecutive 18-byte blocks per row, each with an fp16 scale and 16 packed bytes. Supply a compatible matrix you trust. The trained weights are omitted. The [index](results/policy/index.jsonl) records the exact hashes used and the corresponding held-out scores. Published data allow recomputing the benchmark summaries. Repeating those particular learned runs requires the matching files.

```sh
python3 policy.py --run full --out projection-local.jsonl
```

Use a new server process for every arm. The regular engine and all downloaded weight files stay unchanged.

# A faster draft head for the 8 GB 4060

I kept the 35B Geode target and changed what proposes tokens. The highest eligible score came from `chain3-observed`, which reached **129.82 tok/s** pooled over 3 mixed workloads, against **120.48 tok/s** in 8 control workloads (+7.8%). Starting with an unloaded model, its complete first replies took **6.825, 8.272, 8.843 seconds**. These measurements apply to one laptop and a short fixed question.

[Setup](SETUP.md#test-a-chain-tuned-draft-head) · [Every run](results/retune/runs.csv) · [Pooled rates](results/retune/pooled.csv) · [Raw start times](results/retune/starts.jsonl) · [Raw requests](results/retune/requests.jsonl)

## What changed

The [v5 head](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned/tree/30ff672f8a998cc25b56a22bedf280125a090f41) was trained to improve predictions further into a speculative sequence. The target still verifies proposals. The draft window now reaches three tokens, with `--spec-min-p 0.35` and `--mtp-q4 all`. The supplied draft vocabulary contains 108,810 entries. The original uses 58,963. The 16-token prompt lookup limit stays in place.

I set `STRATA_ARENA_THREADS=16` to read expert weights, `STRATA_PLE_PROBE=0` to skip an optional storage diagnostic on this NVMe drive, and varied how many prompt matrix multiplication kernels I warmed at startup. On this build the presence of the probe variable suppresses the diagnostic. The direct-read mode and adaptive PCIe policy are unchanged. The `chain3-lazy` profile skips replay with `STRATA_GEMM_WARM=0`. The `chain3-observed` profile sets `STRATA_GEMM_WARM_STEP=0` to replay only recorded shapes. It warmed 357 shapes in about 0.15 s during the first two runs. The unmodified engine expanded that set to 691 and took about 0.58 s. The warmup thread runs alongside loading, so the difference in warmup time need not equal the change in start time. A new machine has its own shape history.

The GPU power limit stayed at 55 W. The target, control vector, 131,072-token context, int8 KV, 4,096-token prompt chunk, vision settings and 700 MiB reserve are unchanged. The minimum observed free memory during monitored warm work fell from 771 to 760 MiB. That is a real cost on a shared display GPU. Sampling at 250 ms can miss shorter dips.

## Decode and response time

Rates are timed tokens per second. Seconds are mean elapsed time for one request, including prompt processing and client overhead. The first row pools the five deterministic cases. Sampled requests use temperature 1 and are counted separately.

| Workload | Control tok/s | Candidate tok/s | Change | Control s | Candidate s |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **All five** | 120.48 | 129.82 | +7.8% | 1.817 | 1.672 |
| Repetitive edits | 171.43 | 180.43 | +5.2% | 2.119 | 2.040 |
| New code | 103.56 | 114.98 | +11.0% | 2.306 | 2.044 |
| Prose | 103.24 | 109.20 | +5.8% | 2.051 | 1.879 |
| JSON inventory | 117.74 | 126.20 | +7.2% | 1.863 | 1.725 |
| Short answers | 84.90 | 95.47 | +12.4% | 0.746 | 0.670 |
| Sampled (separate) | 109.30 | 115.65 | +5.8% | 2.235 | 2.121 |

The highest complete 15-request candidate run was **130.96 tok/s**. Its lowest was **127.77**. The control ranged from 114.77 to 125.38. The late control run `baseE` measured 123.32 tok/s and 7.645 s cold. System load varied. Another control, `baseF`, started during CPU contention. Excluding that single control for a sensitivity check gives 120.60 tok/s. It stays in the reported pool. The final candidate ran during a quieter period, so a comparison with that late control is especially useful. The study was exploratory, with no randomized trial order. It cannot assign the entire difference to a single flag.

The candidate accepted 77.83% of proposed tokens, against 84.20% for the control. Longer windows can propose more tokens per verification, so a lower fraction can still produce faster decoding. The median prompt time of the first 370-token edit was 618 ms for the candidate and 625 ms for the control. In the roughly 7K-token retrieval check it was 4604 and 4611 ms respectively.

## Correctness and capacity

The [five original checks](results/retune/quality.jsonl) cover two complete code edits, JSON sorting, arithmetic and reference extraction. The [12 additional cases](config/holdout.json) use strict answers, parsed JSON and syntax-tree comparison, with [per-case results](results/retune/holdout.jsonl). I wrote the latter after the initial screen. They ran once per profile. Different output hashes alone do not establish a quality change.

| Profile | Original checks | Cases with a miss | Additional checks | Cases with a miss |
| :--- | ---: | :--- | ---: | :--- |
| `lookup16` | 23/30 | arithmetic, extraction | 22/24 | chinese |
| `chain3-observed` | 12/15 | arithmetic | 11/12 | chinese |

The [context sequence](results/retune/context.jsonl) included retrieval at 14,197, 32,547 and 125,347 tokens, a solid-color image and two tool calls. The candidate passed 6 of 6 checks. The longest prompt reused 16,384 cached tokens and processed 108,963 new ones in a request lasting 75.301 s. The image request took 9.051 s. These are narrow smoke tests. A single color and a retrieved code cannot establish broad visual or reasoning quality.

## How to read this round

- The cold clock starts immediately before the HTTP request to a running lazy server with weights unloaded. It ends after the complete answer arrives. Filesystem caches were left alone. This does not time a machine boot, a disk-cache flush, the service restart itself or just the first token.
- There were 54 timed starts and 40 full warm suites. The control met 10 s on 10 of 16 starts, with a median of 9.505 s. A cold-only run has blank warm columns. Control restarts after sweeps are included. Successful cold checks mean the reply contained 63.
- The raw request file has 848 entries, including warmups, tools, retrieval and sampled work. Each mixed workload uses three repetitions of five cases. Reconstruct the timed tokens for each request by rounding the product of decode seconds and reported tok/s. Divide total timed tokens by total decode seconds. Do not average rates. Timed token counts can differ from response counts.
- The [first-round data](results/summary.csv) are a separate historical reference. The original profile reached 91.66 tok/s on short replies. The most successful deferred-warmup run reached 120.59 tok/s sampled. These bounded tasks measure speed and formatting separately. The exact checks are too small to rule out regressions on arbitrary prompts.
- The [run ledger](results/retune/runs.csv) preserves losing experiments and the outlier `narrowA`, which overlapped compilation. Its 16.732 s cold start and 93.84 tok/s mixed improved to 7.947 s and 124.03 tok/s on repeat. Do not discard that variation or attribute it all to vocabulary size.

## How I chose between the repeated profiles

[The scorecard](scorecard.py) treats each of the five deterministic tasks and the sampled suite equally. Within each task I divide candidate decode rate by control rate, and control average elapsed time by candidate elapsed time. The geometric mean of those twelve ratios, times 100, gives a balanced performance index. Higher is better. The weakest ratio shows the cost of optimizing one workload at the expense of another. The mixed total is left out of the formula to avoid counting the five cases twice.

The selection rule is retrospective. I required three suites including sampled generation, no lower rate or higher average response time in any category, every measured cold answer at or below 10 seconds, at least 700 MiB observed free, successful retrieval, image and tool checks, and no lower per-case pass rate on the two correctness sets. These checks only cover the listed workloads. They do not require identical memory use or individual prefill times.

| Profile | Balanced index | Weakest ratio | Cold median | Cold maximum | Meets rule |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `lookup16` | 100.00 | 100.00% | 9.505 s | 13.218 s | Control |
| `chain3` | 100.29 | 93.29% | 10.083 s | 10.140 s | No |
| `chain3-short` | 91.26 | 81.96% | 12.339 s | 16.732 s | No |
| `chain3-lazy` | 106.87 | 102.85% | 7.474 s | 8.234 s | Yes |
| `chain3-observed` | 108.13 | 103.87% | 8.272 s | 8.843 s | Yes |

Run `python3 scorecard.py` for [the machine-readable comparison](results/retune/scorecard.csv). The candidate with the highest index is a choice for this workload mix. The profile with the fastest sampled generation can differ.

## Which other experiments ran?

The [launcher](serve.py) covers the original profiles plus the new head, vocabulary and warmup comparisons. All the following exploratory runs started from `probeoff`. Their names appear in the run ledger. Each row below describes alternatives tried separately unless the row explicitly groups settings.

| Ledger name | Difference |
| :--- | :--- |
| `parallel`, `p16`, `less` | 18, 16 or 10 pool workers with automatic auxiliary CPU placement |
| `broad`, `tasks`, `sibling` | 22 workers, 60 pool tasks, or a sibling host core with automatic auxiliary placement |
| `modern` | PCIe start new, auto split on, share max 0.95, K rule on |
| `pcie0`, `pcie5`, `pcie15`, `cpu` | Fixed PCIe fractions 0, 0.05, 0.15 or 0.05 with 18 pool workers |
| `mtp3`, `cum`, `qhead`, `small` | Depth 3 with cumulative threshold 0.5, default depth with 0.35, 4-bit head only, or 96-token short reads |
| `read8`, `read16`, `read20`, `nohug`, `fast` | 8, 16 or 20 arena readers, transparent huge pages disabled for the arena, or 16 readers with GEMM warmup off |
| `map` | Read-only file-backed expert arena on an independent padded copy, with PCIe fraction 0 |

Run `python3 retune.py` to verify the CSV files. Run `python3 bench.py holdout` on an idle server to repeat the extra cases. The original results remain separate because the system state and test order were different.

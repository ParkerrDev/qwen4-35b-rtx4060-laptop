# What changed on an 8 GB RTX 4060 Laptop

Measured 12 December 2026 on a single ASUS ROG Strix G16 G614JVR. The two changes I kept helped most when starting from an unloaded server or copying existing code. The best evidence for a general speedup is weak. One of the two mixed passes was slightly slower with tuning.

## Hardware and software

| Component | Measured setup |
|:--|:--|
| CPU | Intel Core i9-14900HX, 30 logical processors online. Two threads on one core were already offline. |
| RAM | 64 GB installed, 62.4 GiB usable |
| GPU | GeForce RTX 4060 Laptop, 8,188 MiB, PCIe 4.0 x8, driver 620.85.02 |
| Power | AC, performance profile, 55 W enforced GPU limit |
| Platform | Omarchy Linux, kernel 7.3.6-17-omarchy, Python 3.12.16 |
| Build | [Strata 29156b3](https://github.com/sergqwer/strata-nvfp4/tree/29156b37dd880b409fe84daee252cc15ce547ccb), Release, CUDA 13.5, SM 89, q4_lite, native CPU backend |
| Model | Qwen4-35B-A3B Geode q4i with BF16 token embeddings, Q4_K_M PLE table, vision and control vector enabled |
| Serving | One local client at a time, MTP depth 2, streamed INT8 KV, 4,096-token prefill, 131,072-token context, 700 MiB VRAM reserve |

The expert cache adapts to available GPU memory. One startup placed 2,229 of 10,240 experts on the card, about 3.67 GiB. Host RAM held the rest. The 700 MiB reserve guides allocation. I saw 770 MiB free at the lowest sampled point in the tuned mixed tests and [692 MiB during one image](results/raw/lookup16.jsonl).

## Is it faster?

The original profile preloads vision. The tuned profile loads it on demand and allows a lookup window of 16 tokens when output repeats an earlier passage. The two settings changed together. These comparisons measure the pair.

| Test | Original | Tuned | Interpretation |
|:--|--:|--:|:--|
| First complete text reply, mean | 17.86 s | 12.92 s | 27.7% less time across two starts each |
| 30 warm requests, summed wall time | 54.40 s | 53.97 s | 0.43 s saved across all 30 |
| Same 30 requests, pooled decode | 118.9 tok/s | 120.0 tok/s | +0.9% |
| 8 sampled requests, summed wall time | 18.07 s | 18.17 s | About a tenth of a second slower in total |
| 8 sampled requests, pooled decode | 108.9 tok/s | 105.8 tok/s | -2.8% |
| 3 complete function edits, summed wall time | 10.27 s | 9.82 s | Two faster and one slower. All six syntax trees matched. |

[Cold trials](results/raw/cold.jsonl) began with the HTTP service up and weights unloaded. The timer included loading, prefill, generation and delivery of the answer to a multiplication question. The original times were 16.584 and 19.145 seconds, the tuned times 12.300 and 13.530. Output lengths differed (32 vs 23 tokens). OS file caches were left intact. The tuned first image took 9.06 and 8.71 seconds in two separate runs. Image loading moved to first use.

[Repetitive edits](results/summary.csv) gained 19.6% in decode speed and took 12.59 seconds combined instead of 14.30. These prompts mostly repeat input. The [whole-function edits](results/raw/edits.jsonl) changed a category, a city and an output limit in the benchmark's own source. Their smaller 4.4% time saving is a better guide for those three tasks. The new-code tasks lost 4.4% in throughput and JSON lost 8.0%. There is no universal winner here.

## Alternative settings

| Profile | Warm requests | Mixed tok/s | Edit tok/s | Draft tokens accepted | Lowest sampled free VRAM in mixed run |
|:--|--:|--:|--:|--:|--:|
| Original | 30 | 118.9 | 145.3 | 83.0% | 780 MiB |
| Lookup 12 | 15 | 119.4 | 159.4 | 83.0% | 786 MiB |
| Lookup 16 | 30 | 120.0 | 173.7 | 84.8% | 770 MiB |
| Extra window sizes | 15 | 118.5 | 173.5 | 79.4% | 718 MiB |
| Six-token minimum match | 15 | 115.2 | 154.4 | 84.5% | 772 MiB |
| DFlash2 Q4 | 15 | 101.0 | 158.4 | 43.9% | 896 MiB |

The extra sizes were 3, 4, 6, 8, 12 and 16. The six-token minimum kept the 16-token maximum. [DFlash2](results/raw/df6.jsonl) used a 222.7 MB draft pack with Q4 selector, confidence 0.35, cap six and no fallback. It fit in VRAM. Fewer than half its proposals were accepted. An unrelated request ran between trials in this pass and may have influenced cache state. The alternatives each had only one warm pass. All alternatives deferred vision.

## Context and correctness

| Prompt tokens | Read fresh | Reused | Prefill | Full response | Retrieval |
|--:|--:|--:|--:|--:|:--|
| 14,197 | 14,197 | 0 | 8.70 s | 8.97 s | Pass |
| 32,547 | 32,547 | 0 | 20.01 s | 20.27 s | Pass |
| 125,347 | 108,963 | 16,384 | 75.12 s | 75.46 s | Pass |

The [retrieval test](results/raw/long.jsonl) put one code near the start of a repetitive archive. The largest prompt used 95.6% of the configured window. This tests one type of recall. It leaves long-document reasoning and accuracy at the full limit open. A [tool call after the long request](results/raw/afterlong.jsonl) still returned the expected arguments.

- [Tool and image tests](results/raw/finalcheck.jsonl) checked the first function name and city argument, and looked for the word blue in the answer to a solid-color image.
- Both profiles passed the [two complete getter edits, JSON sorting and extraction](results/raw/quality.jsonl). Both failed the bare-number test. A manual tuned repeat included 104 with extra formatting and explanation. The automated check requires exactly `104` after optional code-fence removal.
- Bounded edit output hashes matched across all six paired cases. Other outputs varied even on repeated runs of the same profile. Short hashes are for comparing synthetic responses, not a measure of quality.

## Power and workload context

In a separate [28-sample trace](results/power.csv) over two requests, the GPU software power limit was active at every sample. Median instantaneous power was 55.1 W. The hardware brake stayed inactive. I stopped a temporary Dynamic Boost test after the driver reported malformed CPU data. There is no higher-power result. The existing CPU and power settings stayed in place.

A separate review of 27,395 earlier completed requests on this setup found a median of **96.3 tok/s** on 1,667 replies of at least 256 tokens. The 1,120 prompts above 32,768 tokens accounted for 48.5% of decode time. These counters motivated keeping the long context. They mix ordinary use and possible tests, use a different statistic, and are excluded from the head-to-head results. Only aggregate figures are shared for this earlier traffic.

## How to audit the numbers

[Reproduction steps](SETUP.md) · [Inputs](workloads.py) · [Correctness cases](config/checks.json) · [Calculator](report.py) · [Raw measurements](results/raw)

The main pass used three variations of each of five prompts, temperature zero, seed 1234 and thinking off. Output caps were 256, 192, 160, 160 and 36 tokens. Of the 30 timed requests for each primary profile, 27 hit a cap. Use these for speed. Separate correctness tasks let the answers finish. The sampled pass used two variations in each of the first four categories, temperature 1, top-p 0.95, top-k 20 and low reasoning effort.

The pass order was `stock`, `lookup12`, `lookup16`, `df6`, `adaptive`, `control`, `final` and `match6`. Original pools `stock` and `control`. Tuned pools `lookup16` and `final`. Both original passes took 27.198 seconds each. Tuned passes took 26.745 and 27.222 seconds. The first original pass included an image before the third group and the first tuned pass included one afterward. Warm-up, tool, recall, vision, cold and correctness requests are excluded from mixed throughput. Thermal state, caches and background activity can affect results. There are too few repeats to treat small differences as reliable.

The calculator weights each request by decode time. It recovers the timed token count by rounding `tps × dms / 1000` for each row, then divides the sum by total decode seconds. The server's `out` can include tokens outside the final timed decode. `wall` includes prompt processing and HTTP time in seconds. `prompt` counts fresh tokens, `cached` reused tokens, `pms` prefill milliseconds, `dms` decode milliseconds. Acceptance is total accepted divided by total offered draft tokens.

The original trials sampled NVIDIA telemetry every 250 ms during the main pass, keeping samples above 40% GPU utilization. Per request, `watts` and `clock` are medians, `temp` a maximum, `free` a minimum in MiB and `cap` the fraction of samples with software limiting active. Missing fields indicate no usable sample. The portable client records timing counters without requiring NVIDIA monitoring tools.

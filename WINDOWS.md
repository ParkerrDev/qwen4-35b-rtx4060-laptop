# Building speculative verification graphs on demand

**Two of four starts finished in ten seconds with on-demand preparation. The default missed all four.** The 9.742 and 9.969 second runs used no retained arena and started with zero bytes of the expert file in the Linux page cache. The other two runs took 12.634 and 11.421 seconds. This option stays experimental.

[Eight runs](results/windows/runs.csv) · [Throughput by category](results/windows/pooled.csv) · [Cumulative unmodified controls](results/windows/all-controls.csv) · [Run conditions](results/windows/index.jsonl)

## One setting changed

The [pinned engine](https://github.com/sergqwer/strata-nvfp4/blob/29156b37dd880b409fe84daee252cc15ce547ccb/src/program/generate.cpp#L17158) normally prepares verification windows before reading the first request. On this laptop that meant six widths, from one through five tokens and a 16-token lookup window. The four controls spent 447, 471, 609 and 478 ms on preparation. Setting `STRATA_WINDOW_WARM=0` leaves the work until the corresponding graph is needed. It does not disable speculative decoding.

I used the same 8 GB 4060 Laptop, model, 131,072-token context, vision setting, standard v5 head and verification depth three as in the [storage study](LOADING.md). A private lazy server was listening before each trial. I evicted only the disposable expert-file clone and required `fincore` to report zero resident bytes immediately before the request. The operating system and other model files could remain cached. The clock starts at the local HTTP request and stops when the full answer arrives. All eight cold replies matched the content hash of `63`.

## Four adjacent comparisons

| Order | Default | On demand | Time saved |
|:--|--:|--:|--:|
| A on demand, B default | 10.408 s | 9.742 s | 0.666 s |
| C default, D on demand | 11.055 s | 9.969 s | 1.086 s |
| E default, F on demand | 13.490 s | 12.634 s | 0.856 s |
| G on demand, H default | 10.956 s | 11.421 s | -0.465 s |

On demand won three pairs. The mean saving was 0.536 seconds. Median reply time went from 11.0055 to 10.695 seconds. Four pairs are too few to promise a reliable gain. The two fastest on-demand trials read experts at 3.08 and 3.02 GiB/s. The other two reached 2.36 and 2.49 GiB/s. Read speed and CPU load varied even when trials began with an idle server. Only A and B had the same reported expert read rate, 3.08 GiB/s.

## Did the next request pay for it?

Each throughput trial began with the multiplication request, a short list of primes and a bounded edit. These sums use complete request times. The prime list is excluded from mixed throughput, which covers 15 requests across five categories.

| Run | Preparation | First reply | Prime list | First edit | First three |
|:--|:--|--:|--:|--:|--:|
| B | Default | 10.408 | 0.619 | 2.019 | 13.046 s |
| D | On demand | 9.969 | 0.659 | 2.142 | 12.770 s |
| F | On demand | 12.634 | 0.685 | 2.015 | 15.334 s |
| H | Default | 10.956 | 0.648 | 2.195 | 13.799 s |

D saved 0.439 seconds on the first answer against B. The next two requests gave back 0.163 seconds, leaving a 0.276-second gain. F took 1.535 seconds longer than H across the first three. Neither series establishes a consistent end-to-end advantage.

## Generation and checked answers

| Run | Preparation | Mixed tok/s | Sampled tok/s | Checked replies |
|:--|:--|--:|--:|--:|
| B | Default | 129.99 | 113.23 | Untested |
| D | On demand | 125.81 | 52.56 | Untested |
| F | On demand | 126.01 | 105.56 | 17/20 |
| H | Default | 122.89 | 110.62 | 17/20 |

The pooled mixed rate was 125.91 tok/s on demand versus 126.34 by default. Pooled sampled rates were 70.18 and 111.90 respectively. F and H both missed the arithmetic, filtering and Chinese-language checks. No run beat the prior 132.86 tok/s mixed record. In the quieter sampled comparison alone, F still fell short of H. This evidence is insufficient to enable the change by default.

A compilation overlapped D's sampled work. Linux CPU pressure was 16.917% during that section and 0.346% during its mixed work. E had 9.129% pressure during startup. I retained both runs. The second series waited for a quiet period before launching each process. That cannot prevent later contention. The minimum free VRAM for a monitored run includes setup and subsequent requests. The longer checks ran on F and H only. After the two series, restoring the regular service took 15.759 and 22.936 seconds respectively. These were explicit engine loads without a timed answer and are excluded from the reply statistics.

## Reproduction

Follow the [setup instructions](SETUP.md#test-a-chain-tuned-draft-head). The optional setting needs no additional build and reserves no extra expert arena. Start a dedicated instance with the following command.

```sh
python3 serve.py chain3-observed --policy on-demand --port 8099
```

For a control, omit `--policy on-demand`. For a storage-cold run, use a disposable local model tree with a separate copy or reflink of the verified expert file. Use the [cache protocol](LOADING.md#loading-from-storage) on that file alone. Otherwise label cache state as uncontrolled. Run one of these commands per fresh unloaded instance using new output paths.

```sh
python3 bench.py cold --port 8099 --out first.jsonl
python3 policy.py --run speed --port 8099 --out speed.jsonl
python3 policy.py --run full --port 8099 --out full.jsonl
```

The offline audit checks the order, prompt IDs, zero cached expert bytes, reply hashes, preparation logs recorded in the index, answer checks and workload sizes. It covers 152 new requests. The [loader study](LOADING.md) covers the preceding 294 separately.

```sh
python3 window_bench.py
python3 window_bench.py --pooled
python3 window_bench.py --controls
python3 -m unittest discover -s tests
```

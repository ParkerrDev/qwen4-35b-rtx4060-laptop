# Can the 4060 Laptop answer within ten seconds?

**Yes after unloading if 16.88 GiB of host memory stays occupied.** On a dedicated server the complete reply took 12.573 seconds on first use and 6.209 seconds after an unload. On a separate test with the unmodified server and zero bytes of the expert file in the page cache, the two replies took 10.328 and 10.326 seconds. The cold target remains open.

The [launcher](serve.py) leaves retention off by default. The memory tradeoff is substantial and the last retained run reached only 118.29 mixed and 102.98 sampled tok/s. The highest mixed run on this machine remains 132.86 tok/s with the standard ChainTuned v5 head.

[All loader runs](results/loader/runs.csv) · [Launcher pair](results/loader/retention.jsonl) · [All unmodified controls](results/loader/all-controls.csv) · [Draft settings](results/loader/thresholds.csv) · [Paired results](results/loader/paired.csv)

## The clock and the cache

I timed a request to an already listening, unloaded server through the entire short reply. Process startup, model download and the time spent waiting for the previous unload are outside this clock. Every one of the 16 startup requests in this study returned the same content hash as `63`. The [test](tests/test_loading.py) verifies that hash. A short multiplication question checks basic function. Evaluating general model quality needs a wider set of questions.

The laptop used an 8 GB RTX 4060 Laptop GPU, a Core i9-14900HX and 64 GB of RAM. The context limit was 131,072 tokens and image support stayed enabled. The [setup](SETUP.md) pins the model and runtime. No run here changed the desktop service configuration.

| Starting state | Seconds to full reply | What stayed in memory |
|:--|--:|:--|
| Ordinary controls, 17 starts across studies | 6.825 to 13.372 | Filesystem cache varied |
| Two controls with the expert file evicted | 10.328, 10.326 | Other files could be cached |
| First use of the optional launcher | 12.573 | Empty private arena |
| Same launcher after an explicit unload | 6.209 | Filled private arena |
| Separate process experiment, initial fill | 14.573 | Empty shared arena |
| Three subsequent processes | 6.315, 5.568, 5.784 | Same filled arena |

The first two rows overlap. The second is a subset of the first. The last two rows use a separate test harness. Its engine logs confirmed that all three new processes skipped reading the expert weights. Their median was 5.784 seconds. Each public launcher creates its own directory, so quitting it and launching another one incurs a new fill.

### Try it on a dedicated instance

Complete the [ChainTuned setup](SETUP.md#test-a-chain-tuned-draft-head) first. The 18,121,330,704-byte arena takes 18,121,334,784 bytes with 4 KiB pages. Check available RAM **and** free space in `/dev/shm`. The launcher checks free filesystem space, which can change before allocation. The server retains the arena through a 600-second idle unload even after it releases GPU memory. Normal exit removes the directory. A forced kill can leave the file behind until cleanup or reboot.

```sh
python3 serve.py chain3-observed --retain-experts --port 8099
```

In a second terminal, measure first use, request an unload on that private port, then wait for the unloaded state before repeating. This is the sequence used for the public launcher pair.

```sh
python3 bench.py cold --port 8099 --out first.jsonl
python3 - <<'PY'
import time
import bench

bench.api(8099, "unload?wait=0", {})
for _ in range(150):
    if bench.api(8099, "metrics")["live"]["state"] == "unloaded":
        break
    time.sleep(0.2)
else:
    raise TimeoutError("Engine did not unload")
PY
python3 bench.py cold --port 8099 --out retained.jsonl
```

## Loading from storage

I used a disposable Btrfs reflink of the expert file. Before the controlled storage tests I requested `POSIX_FADV_DONTNEED` on the clone alone and verified zero resident bytes with `fincore`. No global cache flush was used. I left the OS, drive caches and other model files alone. The laptop remained on throughout.

| Reader with zero resident expert bytes | Seconds | Observations |
|:--|--:|:--|
| Original, two controls | 10.328, 10.326 | 3.14 and 3.16 GiB/s during expert reads |
| Buffered blocks | 10.492 | 1,081 SHA-256 checks |
| Direct I/O | 11.603 | Same 1,081 checks |
| Concurrent first 8 GiB read | 12.720 | Includes waiting for readers |
| Concurrent full file read | 15.521 | Expert read rate rose to 5.07 GiB/s but the answer arrived last |

The block readers add integrity checks, so comparisons to the original include that cost. Per-layer registration pinned 40 slices and took 11.570 seconds. Its control took 13.372 seconds under heavy CPU activity. Both had only pre-unload cache readings. The [index](results/loader/index.jsonl) separates these from readings taken just before the timed request. CUDA reported no support for read-only host registration here and the registration probe failed. There is no timing for that path.

For the experimental readers, use a separate output folder, the trusted Linux Ninja build from the setup guide and OpenSSL development headers and libcrypto. The [builder](build_reader.py) checks the source revision, full model digest, manifest digest and byte-identical recompilation of the original object before linking a separate executable. The [reader](read_blocks.inc) checks each block as it is read. Select one of `buffered`, `direct` or `layers` per server.

```sh
python3 build_reader.py strata-nvfp4/build-q4lite-sm89 reader-lab models/qwen4-35b-a3b-geode-q4i/pack/experts.bin
python3 serve.py chain3-observed --reader buffered --reader-build reader-lab --port 8099
```

Use [bench.py](bench.py) for the first request. For the concurrent read test, start an ordinary unloaded server and use `python3 ahead.py models/qwen4-35b-a3b-geode-q4i/pack --size 8 --port 8099` instead of the cold client. Size 17 caps the read at the end of the file. These commands leave filesystem caches alone. A repeat with a warm file cache belongs in a separate group.

## What changed during generation?

Pooling all nine unmodified control suites yields **114.05 mixed tok/s over 135 requests** and **107.33 sampled tok/s over 72**. This includes the 64.25 mixed run during heavy CPU activity. The [previous seven-run result](DRAFTS.md) was 127.06 mixed and 108.14 sampled. Four additional control starts missed ten seconds, bringing the count to 11 successes in 17. These heterogeneous trials describe the observed range on one laptop. They cannot establish a production regression or a new speed record.

I divided timed decoded tokens by summed decode seconds. Answer latency includes prefill and other overhead. Linux CPU pressure measures the fraction of wall time with at least one task waiting for CPU. It does not identify the task or measure CPU utilization. Blank cells indicate missing measurements.

- **Shared random draw.** With `--coupled`, the mixed run reached 127.36 versus 121.25 tok/s, but sampled speed fell from 107.43 to 106.09 and sampled draft acceptance fell from 72.04% to 70.87%. The two starts had different file residency. The coupled run took 10.217 seconds with zero expert bytes cached.
- **PCIe split.** Fractions 0, 0.16, 0.35 and 0.55 gave 99.94, 106.49, 93.94 and 76.40 sampled tok/s respectively. I kept the existing automatic selection.
- **Draft confidence.** I rotated four settings across the same eight sampled prompts. The first sweep overlapped compilation. In a quieter repeat, moving from 0.35 to 0.85 raised decode from 106.57 to 111.89 tok/s but total request time increased from 17.808 to 17.857 seconds. Four single-prompt extreme checks are reported separately.

### Fresh prompts reversed the apparent speed advantage

Each setting saw the same 12 new generation prompts and the same 12 checkable questions in a counterbalanced order. Both used temperature 1, top-p 0.95, top-k 20, low reasoning effort and seed 1234. Fixed seeds do not guarantee deterministic GPU execution.

| Minimum draft probability | Open-ended tok/s | Open-ended wall time | Answers passed | Check wall time |
|:--|--:|--:|--:|--:|
| 0.35 | 106.29 | 27.484 s | 7/12 | 13.025 s |
| 0.85 | 100.44 | 28.291 s | 10/12 | 10.557 s |

Each setting won six open-ended latency pairs. The higher threshold fixed one arithmetic and two extraction checks and still missed one arithmetic and one elapsed-time check. Only three correctness pairs differed. Under equal odds of winning each discordant pair, the chance of all three going in either one direction is 2/8. The [two-sided exact sign test](results/loader/paired.csv) gives p = 0.25. This small exploratory screen cannot establish an accuracy improvement. I kept the existing settings.

The repeat, PCIe, extreme and validation panels waited for an idle server and a Linux CPU pressure ten-second average of at most 1.5% before each request. Load sometimes rose during generation. The initial sweep required an idle server only.

## Rebuild the tables

The [294 request records](results/loader) comprise 144 in the 14 engine runs, 148 threshold and PCIe trials and two public launcher requests. The additional 14 index rows describe run conditions. All inputs are synthetic. The offline reports and tests need only Python.

```sh
python3 loading.py
python3 loading.py --controls
python3 threshold.py
python3 threshold.py --paired
python3 -m unittest discover -s tests
```

For a fresh threshold panel, use a loaded private instance with the unchanged profile. Run `python3 threshold.py --run validation --port 8099 --out local.jsonl`. Other panels are `gates`, `repeat`, `pcie` and `extreme`. Use a new output path each time. See the [validation prompts and expected answers](threshold_cases.py), [measurement code](threshold.py) and [pinned engine](https://github.com/sergqwer/strata-nvfp4/tree/29156b37dd880b409fe84daee252cc15ce547ccb).

# One document, four questions

The most useful change on this laptop was telling Strata where the document ends. When I asked three more questions about a 4,127-token prompt, Strata could reuse 4,103 tokens and read just 24 each time. Average follow-up time fell from **2.69 to 0.29 seconds**. The first question took 0.05 seconds longer on average. I left the server defaults alone.

[Question client](ask_document.py) · [Cache experiment](prefix_bench.py) · [Output checks](format_bench.py) · [Decode comparison](followup.py)

## Use it locally

With [the server running](SETUP.md#test-a-chain-tuned-draft-head), pass one UTF-8 text file and independent questions. This example runs against this repository.

```sh
python3 ask_document.py RETUNE.md \
  'Which profile won the comparison?' \
  'What was the configured context length?' \
  'Which GPU was tested?'
```

Each request sends the original document and one question to the same local server. No answers are carried forward. The client reports how many tokens the engine actually reused and the stop reason. Use `--no-pin` to turn off the hint. The document, question and answer must fit the configured context. Use trusted documents. Text in them can influence the answer.

The [pinned version of Strata](https://github.com/sergqwer/strata-nvfp4/blob/29156b37dd880b409fe84daee252cc15ce547ccb/serve/server.py) accepts an extra field on a chat completion. Set `strata_prefix` to `{"message": 0, "chars": len(document)}` in Python. The first user message contains the document, two newlines and the question. Keep the prefix identical across requests. A new document, competing requests or an engine unload can erase the benefit. This spends a conversation checkpoint, so the client only sets the field for this workflow.

## Follow-up latency

Each condition covered four independent documents per size and four questions per document. Each query asked for one six-digit tracking code. The table below includes all twelve follow-ups per condition, including a miss. Every first question started with zero cached tokens. All 64 responses in the matched comparisons passed the answer check.

| Prompt size | Condition | Mean first reply | Mean follow-up | Total, 16 replies | Follow-ups reusing tokens |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 4,127 | Ordinary | 2.675 s | 2.687 s | 42.940 s | 0/12 |
| 4,127 | Explicit prefix | 2.724 s | **0.291 s** | **14.383 s** | 12/12 |
| 19,783 or 19,784 | Ordinary | 12.198 s | 2.585 s | 79.805 s | 12/12 |
| 19,783 or 19,784 | Explicit prefix | 12.306 s | **1.343 s** | **65.339 s** | 11/12 |

The shorter follow-ups were 9.25 times faster. The full four-question sessions were 2.99 times faster. Decode stayed close to 136 tok/s in both conditions. The gain came from skipping prompt processing. These are warm requests and say nothing about loading model weights.

At the longer length, the engine ordinarily reused 16,384 tokens. The explicit boundary saved 19,759 on a hit. After a server-busy interruption, one follow-up reused zero and took 12.360 seconds. I resumed that run, kept the miss and repeated on fresh data. The uninterrupted repeat averaged 0.326 seconds for pinned follow-ups. Counting both runs, the full sessions took 18.1% less time. Whether other requests arrive between your questions matters.

### What the controls caught

- [Changing the order](results/prefix/order.jsonl) alone saved zero tokens here. Question first took 43.994 seconds, document first 43.756.
- [Reusing the same prompts](results/prefix/carryover.jsonl) let previous checkpoints help two of the control documents. The first question for each of those documents showed 4,099 cached tokens. I kept that pilot separate.
- For the [short](results/prefix/short.jsonl), [long](results/prefix/long.jsonl) and [repeat](results/prefix/long-repeat.jsonl) runs, each pair used the same records and questions. A one-digit change at the start isolated the cache for each arm. I alternated which arm went first, reversed it on the second pass, checked the first reads and counted lookup accuracy. The stop check uses the existing validator, which tolerates a fenced answer.

## Short, structured answers

A separate comparison used 456 requests with greedy decoding and a fixed seed. It tested formatting and end-to-end time, independent of the caching experiment. The [pilot](results/format/pilot.jsonl) has 14 cases and four combinations of reasoning and instructions. The [first screen](results/format/fresh.jsonl) and [shorter instruction](results/format/quick.jsonl) use the same [30 prompts](config/fresh.json) twice each.

A longer format instruction with low reasoning passed 60/60 on the first screen, but Python responses were slower. I then fixed a simple rule before testing [40 new prompts](config/validation.json). For known, small Python tasks only, use the shorter instruction and reasoning off. Else use the longer instruction and low reasoning. The tests supply the category. There is no classifier. See [the exact strings and modes](format_bench.py).

| Category | Default passes | Rule passes | Default, seconds | Rule, seconds |
| :--- | ---: | ---: | ---: | ---: |
| Arithmetic | 12/16 | 16/16 | 7.088 | 7.655 |
| Language | 16/16 | 16/16 | 9.425 | 9.754 |
| Literal extraction | 16/16 | 16/16 | 8.802 | 10.481 |
| JSON | 4/16 | 16/16 | 9.768 | 10.963 |
| Small Python edits | 2/16 | 12/16 | 13.683 | 5.906 |
| **Total** | **50/80** | **76/80** | **48.766** | **44.760** |

The table counts a pass if the existing checker accepts the completed answer and it does not start with a Markdown fence after trimming. The checker compares exact strings, parsed JSON values or Python syntax trees. It can extract a fenced block, so even the extra fence check is not a proof that every raw response can be consumed by a strict parser. With the checker alone the total went from 73 to 78. One dictionary lookup missed twice under both settings. See [all validation rows](results/format/validation.jsonl).

The two passes reversed request order within each pair. All validation requests read from zero cached tokens. Busy checks interrupted testing and the missing rows were resumed in order. No response bodies were retained. Four categories took longer. Only the small Python requests made the rule faster in aggregate, so it remains an experiment.

## Decode and startup retest

I tried adding `--lookup-chain 4` to the selected profile after reading the [draft head training notes](https://github.com/zengjiajun0623/qwen4-mtp-chaintune). The new proposal tries to extend a draft with a matching span from the prompt. I ran it first and then restored the selected profile. These are two sequential runs under variable system load.

| Metric | [Selected](results/lookup/chain3-observed.jsonl) | [Extra lookup](results/lookup/chain3-lookup4.jsonl) |
| :--- | ---: | ---: |
| Cold reply, seconds | **9.528** | 10.051 |
| Mixed tok/s | 122.83 | **129.42** |
| Edits | 172.85 | 176.30 |
| Code | 103.47 | 115.53 |
| Prose | 108.97 | 109.96 |
| JSON | 117.76 | 129.91 |
| Short | **92.23** | 85.86 |
| Sampled | 112.10 | 116.21 |
| Completed checks | **19/20** | 17/20 |

The new option missed the cold target, slowed short answers and lost two checks. I kept `chain3-observed`. Both runs missed arithmetic. Extra lookup also missed extraction and filtering. This retest ran the eight checks in the current file and all twelve additional cases. The second round scored five of those original checks separately.

Combining this selected-profile run with [the previous three](RETUNE.md) gives **128.00 tok/s** over 60 mixed requests, 6.2% above the earlier 120.48 control. The single best full suite remains 130.96. Cold replies took 6.825, 8.272, 8.843 and 9.528 seconds. The timer runs from an HTTP request to a complete short reply on a running lazy server with weights unloaded and ordinary filesystem caches. The difference from a cold machine boot or a long first prompt can be substantial.

## Reproduce

Offline summaries use the committed data. Each of the first three commands prints JSON lines.

```sh
python3 followup.py
python3 format_bench.py
python3 prefix_bench.py
python3 -m unittest discover -s tests
```

For live trials use an idle server, loaded for the warm stages. The profile names for the engine comparison are `chain3-observed` and `chain3-lookup4`. Use a fresh lazy server per profile. Run the existing client in order for `cold`, `warm`, `sampled`, `checks` and `holdout`. The stored comparison rows add a `suite` field. On a loaded server, the following commands create new files.

```sh
python3 prefix_bench.py --run short --out short-run.jsonl
python3 prefix_bench.py --run long --out long-run.jsonl
python3 format_bench.py --run validation --out output-run.jsonl
```

The workload is synthetic. These small samples cannot establish general reasoning quality, worst-case latency or identical performance on other hardware.

# private-llm-benchmark

Built and measured by [Coreferent](https://www.coreferent.com): speed, memory, answer quality and cost of serving open models privately on one laptop. Write-up: [coreferent.com/work/private-llm-benchmark](https://www.coreferent.com/work/private-llm-benchmark). Every result we have measured: [coreferent.com/results](https://www.coreferent.com/results).

This repository measures what it takes to run open-weight language models privately on one
machine. It starts an OpenAI-compatible server in front of a local model, sends it a fixed, seeded
set of streaming chat requests at 1, 4 and 8 users at once, and records time to first token,
tokens per second, total latency and the memory the server process holds. It does this for three
sizes of the Qwen3 family (1.7, 8 and 14 billion parameters) on Apple's MLX LM server, and for the
1.7B model also on llama.cpp's server, so two serving programs are compared on the same weights.
It then compares 4-bit against 8-bit weights of the same model on a 200-item arithmetic task with
an exact check, and turns the measured speed into a cost per million output tokens from assumptions
that are printed beside every figure.

<!-- headline:start -->
Headline, measured on this laptop:

- Qwen3-1.7B Q4_K_M on llama-server: first token in 0.03 s and 148.8 tokens/s for one user, 632.0 tokens/s in total for 8 users, 11.2 GiB peak memory (most of it the server's default in-memory prompt cache, see below).
- Qwen3-1.7B Q8_0 on llama-server: first token in 0.03 s and 117.0 tokens/s for one user, 615.9 tokens/s in total for 8 users, 12.1 GiB peak memory (most of it the server's default in-memory prompt cache, see below).
- Qwen3-1.7B 4-bit on mlx_lm.server: first token in 0.05 s and 204.6 tokens/s for one user, 829.7 tokens/s in total for 8 users, 5.3 GiB peak memory.
- Qwen3-1.7B 8-bit on mlx_lm.server: first token in 0.05 s and 138.5 tokens/s for one user, 694.0 tokens/s in total for 8 users, 5.5 GiB peak memory.
- Qwen3-14B 4-bit on mlx_lm.server: first token in 0.32 s and 37.6 tokens/s for one user, 177.7 tokens/s in total for 8 users, 11.4 GiB peak memory.
- Qwen3-8B 4-bit on mlx_lm.server: first token in 0.21 s and 57.4 tokens/s for one user, 265.6 tokens/s in total for 8 users, 7.9 GiB peak memory.
- Qwen3-1.7B on mlx_lm.server, 4-bit against 8-bit: 81.5% against 91.0% exact answers on 200 items, 204.6 against 138.5 tokens/s for one user, 5.27 against 5.54 GiB peak memory.
- Qwen3-1.7B on llama-server, Q4_K_M against Q8_0: 90.5% against 89.5% exact answers on 200 items, 148.8 against 117.0 tokens/s for one user, 11.20 against 12.06 GiB peak memory.
- Cheapest measured output: Qwen3-1.7B 4-bit on mlx_lm.server with 8 users costs 0.77, 0.20 and 0.07 USD per million output tokens at 2, 8 and 24 busy hours a day, under the assumptions below the cost table; check its row in the quality table before choosing it.
<!-- headline:end -->

## Results

All numbers below come from `results/*.json` and are written into this file by
`scripts/make_tables.py`. Machine: Apple M3 Max laptop with 128 GB of unified memory, macOS.

<!-- run-conditions:start -->
Machine state at the timed runs: quiet. Check made 3 time(s); before timing the GPU was 0% busy, 0 other model or training process(es) were above 30% CPU, and two calibration runs measured 207.6 and 205.6 tokens/s (1.0% apart). GPU utilisation read just before each configuration's server started (this can include the tail of the previous configuration): qwen3-1.7b-llamacpp-q4km 86%, qwen3-1.7b-llamacpp-q8 80%, qwen3-1.7b-mlx-4bit 8%, qwen3-1.7b-mlx-8bit 0%, qwen3-14b-mlx-4bit 10%, qwen3-8b-mlx-4bit 58%.
<!-- run-conditions:end -->

### Speed and memory

Each configuration was timed in four rounds. "1 user" sends 8 requests one after another; "4
users" and "8 users" send 16 requests with at most 4 or 8 in flight. Each request asks for up to
256 new tokens at temperature 0. "Tokens/s, 1 user" is the decode speed one user sees after the
first token; "Total tokens/s" is all output tokens divided by the wall-clock time of the level,
which is what the machine delivers to everyone together. The long prompt is about 1,800 input
tokens with up to 32 new tokens, sent one at a time. Memory is the physical footprint of the server
process (the figure Activity Monitor shows as "Memory"), once after loading and at its peak during
the run; the peak includes memory the server's allocator keeps for reuse after a burst of
requests. Figures are the median of the four rounds; the last column shows the largest relative
difference between the fastest and slowest round in total tokens per second at any of the three
loads.

A first run with two rounds per configuration showed differences of up to 38% between rounds, for
example 168 against 99 tokens/s for one llama-server user, so we replaced it with this four-round
run rather than choose between rounds. Its files are kept in `results/archive-two-rounds/`.

<!-- speed-table:start -->
| Model | Server | Weights | Size on disk (GB) | Memory loaded (GiB) | Memory peak (GiB) | Time to first token, 1 user (s) | Tokens/s, 1 user | Total tokens/s, 4 users | Total tokens/s, 8 users | Time to first token, 8 users (s) | Time to first token, long prompt (s) | Largest spread between rounds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | llama-server | Q4_K_M | 1.28 | 3.20 | 11.20 | 0.032 | 148.8 | 379.9 | 632.0 | 0.163 | 0.75 | 8% |
| Qwen3-1.7B | llama-server | Q8_0 | 2.17 | 4.02 | 12.06 | 0.034 | 117.0 | 364.3 | 615.9 | 0.156 | 0.71 | 11% |
| Qwen3-1.7B | mlx_lm.server | 4-bit | 0.97 | 1.58 | 5.27 | 0.048 | 204.6 | 504.6 | 829.7 | 0.154 | 0.58 | 13% |
| Qwen3-1.7B | mlx_lm.server | 8-bit | 1.83 | 2.38 | 5.54 | 0.054 | 138.5 | 400.0 | 694.0 | 0.198 | 0.62 | 16% |
| Qwen3-14B | mlx_lm.server | 4-bit | 8.31 | 8.43 | 11.43 | 0.319 | 37.6 | 98.5 | 177.7 | 1.048 | 5.09 | 8% |
| Qwen3-8B | mlx_lm.server | 4-bit | 4.61 | 4.97 | 7.91 | 0.210 | 57.4 | 151.8 | 265.6 | 0.666 | 2.99 | 27% |
<!-- speed-table:end -->

Why llama-server's peak memory is so much higher than its loaded memory: by default it keeps
finished prompts' key-value state in ordinary memory, up to 8 GiB, so that a later request with the
same opening can skip work. Our requests never repeat (each starts with a random id), so in this
benchmark that cache only fills up. We ran the Q4_K_M build once more, all four rounds, with that
cache switched off (`LLAMA_ARG_CACHE_RAM=0`):

<!-- variations-table:start -->
| Configuration | Run | Memory loaded (GiB) | Memory peak (GiB) | Tokens/s, 1 user | Total tokens/s, 8 users | Time to first token, 8 users (s) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B Q4_K_M on llama-server | main run, default settings | 3.20 | 11.20 | 148.8 | 632.0 | 0.163 |
| Qwen3-1.7B Q4_K_M on llama-server | llama-server with LLAMA_ARG_CACHE_RAM=0 (host-memory prompt cache disabled) | 3.19 | 3.25 | 166.9 | 737.2 | 0.108 |
<!-- variations-table:end -->

With the cache off, peak memory stays close to the loaded figure. This variation is a single run,
so we do not read its speed figures as proof that the cache slows the server down. MLX LM also
keeps up to 10 recent prompt caches by default, so its peak includes them too; we did not run MLX
with its cache switched off.

### 4-bit against 8-bit

The same 200 arithmetic items, generated from a fixed seed, were sent to each build of Qwen3-1.7B
with thinking switched off and up to 384 new tokens per answer. An answer counts only if the
integer after "Final answer", or failing that the last integer in the reply, equals the value
Python computes. The 8B and 14B models at 4-bit are listed as a reference for what model size buys
on the same task. The 95% interval is the Wilson score interval for 200 items.

<!-- quality-table:start -->
| Model | Server | Weights | Correct | Accuracy | 95% interval | Add and subtract | Multiply | Mixed | Brackets |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | llama-server | Q4_K_M | 181 of 200 | 90.5% | 85.6% to 93.8% | 36/50 | 47/50 | 48/50 | 50/50 |
| Qwen3-1.7B | llama-server | Q8_0 | 179 of 200 | 89.5% | 84.5% to 93.0% | 32/50 | 47/50 | 50/50 | 50/50 |
| Qwen3-1.7B | mlx_lm.server | 4-bit | 163 of 200 | 81.5% | 75.5% to 86.3% | 20/50 | 43/50 | 50/50 | 50/50 |
| Qwen3-1.7B | mlx_lm.server | 8-bit | 182 of 200 | 91.0% | 86.2% to 94.2% | 33/50 | 49/50 | 50/50 | 50/50 |
| Qwen3-14B | mlx_lm.server | 4-bit | 184 of 200 | 92.0% | 87.4% to 95.0% | 41/50 | 48/50 | 50/50 | 45/50 |
| Qwen3-8B | mlx_lm.server | 4-bit | 182 of 200 | 91.0% | 86.2% to 94.2% | 50/50 | 32/50 | 50/50 | 50/50 |

- mlx_lm.server: 8-bit got 23 items right that 4-bit got wrong, and 4 the other way round (exact McNemar test p < 0.001).
- llama-server: Q8_0 got 11 items right that Q4_K_M got wrong, and 13 the other way round (exact McNemar test p = 0.839).
<!-- quality-table:end -->

The two 4-bit formats are not the same thing. MLX's 4-bit here stores every weight matrix at 4 bits
with a scale and an offset for each group of 64 weights. llama.cpp's Q4_K_M is a mixed format: in the file built
here, the attention value and feed-forward output matrices of 14 of the 28 layers, and the output
layer, are stored at 6 bits (Q6_K), and the rest at 4 bits. On this task the uniform 4-bit build lost exact answers
against its 8-bit build, while Q4_K_M did not differ measurably from Q8_0, which suggests the
format matters as much as the bit count. Most of the 1.7B model's misses are in plain three-number
addition and subtraction; the 8B model's misses are in two-digit multiplication, which it answers
with a bare number instead of working it out.

### Cost per million output tokens

<!-- cost-table:start -->
| Configuration | Load | Total tokens/s | Power, W | USD per million tokens at 2 busy hours/day | USD per million tokens at 8 busy hours/day | USD per million tokens at 24 busy hours/day |
|---|---|---|---|---|---|---|
| qwen3-1.7b-llamacpp-q4km | 1 user | 145.7 | 90 (measured) | 4.40 | 1.14 | 0.41 |
| qwen3-1.7b-llamacpp-q4km | 8 users | 632.0 | 90 (measured) | 1.02 | 0.26 | 0.10 |
| qwen3-1.7b-llamacpp-q8 | 1 user | 115.2 | 79 (measured) | 5.56 | 1.43 | 0.52 |
| qwen3-1.7b-llamacpp-q8 | 8 users | 615.9 | 79 (measured) | 1.04 | 0.27 | 0.10 |
| qwen3-1.7b-mlx-4bit | 1 user | 197.6 | 69 (measured) | 3.24 | 0.83 | 0.30 |
| qwen3-1.7b-mlx-4bit | 8 users | 829.7 | 69 (measured) | 0.77 | 0.20 | 0.07 |
| qwen3-1.7b-mlx-8bit | 1 user | 135.1 | 82 (measured) | 4.74 | 1.22 | 0.44 |
| qwen3-1.7b-mlx-8bit | 8 users | 694.0 | 82 (measured) | 0.92 | 0.24 | 0.09 |
| qwen3-14b-mlx-4bit | 1 user | 35.5 | 82 (measured) | 18.04 | 4.65 | 1.68 |
| qwen3-14b-mlx-4bit | 8 users | 177.7 | 82 (measured) | 3.61 | 0.93 | 0.34 |
| qwen3-8b-mlx-4bit | 1 user | 54.6 | 84 (measured) | 11.74 | 3.03 | 1.10 |
| qwen3-8b-mlx-4bit | 8 users | 265.6 | 84 (measured) | 2.41 | 0.62 | 0.23 |

Assumptions: machine price 5,000 USD written off over 3 years, electricity 0.30 USD per kWh, power is the measured mean draw of the whole machine during that configuration's timed runs (or 90 W when not measured), and every busy hour is spent generating.
<!-- cost-table:end -->

To compare with a hosted model, take its list price per million output tokens `P` in USD. The local
machine costs the same at `h` busy hours a day when

`h = machine_price / (years * 365 * tokens_per_hour) * 1,000,000 / (P - power_cost_per_million)`

where `tokens_per_hour = tokens_per_second * 3600` and
`power_cost_per_million = watts / 1000 * price_per_kWh / tokens_per_hour * 1,000,000`. Above that
many busy hours the local machine is cheaper; if `h` comes out above 24, it never is.
`plbench.cost.break_even_busy_hours` computes it. We did not fetch hosted prices for this run, so
no hosted figure is quoted here.

## Run it yourself

You need an Apple-silicon Mac, [uv](https://docs.astral.sh/uv/) and llama.cpp
(`brew install llama.cpp`; the results here used release 1.1.1). About 15 GB of free disk is
enough for all weights.

```bash
uv sync
uv run python scripts/make_data.py                          # prompts and 200 items, under 1 s
uv run --group convert python scripts/convert_models.py    # builds the four Qwen3-1.7B quantisations, about 1 min after download
uv run python scripts/check_idle.py                         # waits until the GPU is quiet, up to 60 min
uv run python scripts/bench.py                              # speed and memory, 4 rounds, about 26 min
uv run python scripts/quality.py                            # 200 items x 6 builds, about 4 min
uv run python scripts/cost.py                               # cost table, under 1 s
uv run python scripts/make_tables.py                        # writes the tables into this README
uv run pytest && uv run ruff check                          # tests and lint, a few seconds
```

`scripts/run_all.sh` runs the same steps in order. The first run downloads about 4.1 GB for
Qwen3-1.7B, 4.6 GB for the 8B build and 8.3 GB for the 14B build from Hugging Face. Every script
takes `--smoke` for a run of a few seconds per model that proves the pipeline end to end, and
`bench.py` and `quality.py` take `--only <name>` to run one configuration (names are in
`src/plbench/config.py`).

To benchmark another OpenAI-compatible endpoint, call `plbench.bench.run_level(base_url, model,
prompts, concurrency, max_tokens)` with the prompts in `data/prompts.json`.

## How it works

The benchmark client is about 150 lines of our own code on top of HTTPX. It sends each request with
`stream: true`, starts a clock when the request leaves, stops the first-token clock when the first
piece of text arrives and the total clock when the stream ends. Output tokens are taken from the
`usage` block the server returns at the end of the stream, so we count the server's tokens rather
than text chunks. Decode speed for one request is the tokens after the first divided by the time
after the first, so the prompt's processing time does not dilute it. Several users are simulated
with a thread pool that keeps a fixed number of requests in flight.

Four choices shape the numbers, and each was made on purpose.

First, every request starts with a random request id. Both servers keep a cache of recently
processed prompts, and without the id the second round would reuse the first round's work and
report a time to first token that no real new request would see.

Second, memory is the kernel's physical footprint of the server process, not its resident set
size. On Apple silicon the model weights live in GPU buffers that resident set size does not count;
the footprint does, and it is the same figure Activity Monitor shows. llama.cpp normally maps the
weight file from disk, and mapped file pages are not in the footprint either, so we start
llama-server with `--load-mode none`, which reads the weights into memory like MLX does. With the
default mapping, the footprint of the Q4_K_M and Q8_0 builds read the same 2.01 GiB in our smoke
run, which hid the weights entirely. llama-server also reserves its whole key-value cache at start
(16,384 tokens shared by 8 slots here), while MLX grows its cache as requests arrive, so
llama-server's "loaded" memory already includes room that MLX only takes under load.

Third, the quantised builds of Qwen3-1.7B are made locally from the original Hugging Face weights
by `scripts/convert_models.py`: MLX 4-bit and 8-bit with group size 64, and GGUF F16 converted with
llama.cpp's own converter at the same commit as the installed server, then quantised to Q4_K_M and
Q8_0. That way both serving programs start from the same original weights, and anyone can rebuild
them. The 8B and 14B models are the community MLX 4-bit builds. Thinking mode is switched off
through the chat template on both servers, so every reply is an answer and not a hidden reasoning
trace.

Fourth, timing only means something on a quiet machine. Before timing, `scripts/check_idle.py`
reads the GPU's utilisation from the driver, looks for other model or training processes, and runs
two short calibration runs that must agree within 5%. It waits and retries for up to 60 minutes and
records the outcome, which appears above the speed table. Each configuration's result file also
records how busy the GPU was just before its server started.

Power comes from the laptop's battery controller, which publishes the whole machine's draw once a
minute as a running total; the mean over a configuration's timed runs is the change in that total
divided by the number of one-second samples. It includes the display and every other process, so
it is an upper bound on what serving alone costs.

mlx_lm.server is built on Python's `ThreadingHTTPServer`, whose listen queue holds 5 connections, so
8 requests opened at the same instant can be refused. The client retries a refused connection after
a short pause, keeps the clock running from the first attempt so the wait shows up in time to first
token, and records how many retries happened.

## What this does not show

- One laptop, one run of each configuration in four rounds, on a machine that other jobs were
  sharing on the same day (see the run conditions above). Speeds on another machine, or on this
  one at another moment, will differ.
- A small, synthetic workload: 8 to 16 short chat requests per level, about 45 input tokens each,
  and one long-prompt case. Long documents, long outputs, many more users and real traffic patterns
  are not tested.
- Concurrency stops at 8 users. Throughput at 32 or 64 users, and the point where latency becomes
  unacceptable, are not measured.
- One model family. Newer open-weight families exist; Qwen3 was chosen because every size here is
  Apache-2.0, both serving programs support it, and the weights were already available offline.
- Quality is one 200-item arithmetic task with an exact check. It shows whether quantisation
  changes exact answers on this task; it says nothing about writing quality, knowledge, tool use or
  long-context behaviour, and 200 items cannot detect small differences.
- The arithmetic items have no separate development set. The answer budget (384 tokens) and the
  parsing rule ("Final answer" first, then the last integer) were set after reading the replies to
  the first 16 items in the smoke run, because the model writes out its working and a 32-token
  budget cut it off. Nothing was chosen by comparing accuracy, and the same rule applies to every
  build.
- llama.cpp is compared on the 1.7B model only, and with one set of server flags. Other flags,
  such as flash attention or a different slot count, change its numbers.
- The cost model uses assumed machine price, life and electricity price, and whole-machine power.
  It leaves out staff time, cooling, networking and the cost of idle hours beyond write-off.
- No hosted service was measured or priced.

## Built on

- [MLX](https://github.com/ml-explore/mlx), MIT
- [MLX LM](https://github.com/ml-explore/mlx-lm) (mlx_lm.server, mlx_lm.convert), MIT
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (llama-server, llama-quantize, the GGUF converter), MIT
- [HTTPX](https://github.com/encode/httpx), BSD-3-Clause
- [psutil](https://github.com/giampaolo/psutil), BSD-3-Clause
- [Hugging Face Hub client](https://github.com/huggingface/huggingface_hub), Apache-2.0
- [Transformers](https://github.com/huggingface/transformers), Apache-2.0
- [PyTorch](https://github.com/pytorch/pytorch), BSD-3-Clause, used only by the GGUF converter
- [pytest](https://github.com/pytest-dev/pytest), MIT, and [Ruff](https://github.com/astral-sh/ruff), MIT
- [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), Apache-2.0
- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), Apache-2.0, served as [mlx-community/Qwen3-8B-4bit](https://huggingface.co/mlx-community/Qwen3-8B-4bit), Apache-2.0
- [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B), Apache-2.0, served as [mlx-community/Qwen3-14B-4bit](https://huggingface.co/mlx-community/Qwen3-14B-4bit), Apache-2.0
- No third-party dataset: prompts and arithmetic items are generated by this repository from fixed seeds.

Full notices are in `NOTICE.md`.

## Licence

MIT, see `LICENSE`. The model weights keep their own Apache-2.0 licence.

Built by Coreferent, https://www.coreferent.com. Questions: hello@coreferent.com

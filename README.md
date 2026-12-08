# private-llm-benchmark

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
<!-- headline:end -->

## Results

All numbers below come from `results/*.json` and are written into this file by
`scripts/make_tables.py`. Machine: Apple M3 Max laptop with 128 GB of unified memory, macOS.

<!-- run-conditions:start -->
<!-- run-conditions:end -->

### Speed and memory

Each configuration was timed in two rounds. "1 user" sends 8 requests one after another; "4 users"
and "8 users" send 16 requests with at most 4 or 8 in flight. Each request asks for up to 256 new
tokens at temperature 0. "Tokens/s, 1 user" is the decode speed one user sees after the first
token; "Total tokens/s" is all output tokens divided by the wall-clock time of the level, which is
what the machine delivers to everyone together. The long prompt is about 1,800 input tokens with
up to 32 new tokens, sent one at a time. Memory is the physical footprint of the server process
(the figure Activity Monitor shows as "Memory"), once after loading and at its peak during the run.
Figures are the median of the two rounds; the last column shows the largest difference between
the two rounds in total tokens per second.

<!-- speed-table:start -->
<!-- speed-table:end -->

### 4-bit against 8-bit

The same 200 arithmetic items, generated from a fixed seed, were sent to each build of Qwen3-1.7B
with thinking switched off and up to 384 new tokens per answer. An answer counts only if the
integer after "Final answer", or failing that the last integer in the reply, equals the value
Python computes. The 8B and 14B models at 4-bit are listed as a reference for what model size buys
on the same task. The 95% interval is the Wilson score interval for 200 items.

<!-- quality-table:start -->
<!-- quality-table:end -->

### Cost per million output tokens

<!-- cost-table:start -->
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
uv run python scripts/bench.py                              # speed and memory, about 25 min
uv run python scripts/quality.py                            # 200 items x 6 builds, about 10 min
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

- One laptop, one run of each configuration in two rounds, on a machine that other jobs were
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

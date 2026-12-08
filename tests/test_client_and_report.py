from plbench.bench import summarize_level
from plbench.client import RequestResult, chunk_text, decode_rate, parse_sse_line
from plbench.prompts import build_prompts, with_nonce
from plbench.report import replace_between


def test_sse_parsing():
    assert parse_sse_line(": keep-alive") is None
    assert parse_sse_line("data: [DONE]") is None
    ev = parse_sse_line('data: {"choices":[{"delta":{"content":"Hi"}}]}')
    assert chunk_text(ev) == "Hi"
    assert chunk_text({"choices": [{"delta": {"reasoning_content": "x"}}]}) == "x"
    assert chunk_text({"choices": [], "usage": {"completion_tokens": 3}}) == ""


def test_decode_rate_excludes_first_token():
    assert decode_rate(11, 1.0, 2.0) == 10.0
    assert decode_rate(1, 1.0, 2.0) is None
    assert decode_rate(5, None, 2.0) is None


def test_summarize_level_counts_failures_and_throughput():
    ok = RequestResult(True, 0.1, 1.1, 101, 100.0, "usage", "text")
    bad = RequestResult(False, None, 0.5, 0, None, "none", "", "boom")
    s = summarize_level([ok, ok, bad], wall_s=2.0, concurrency=2)
    assert s["failed"] == 1 and s["output_tokens"] == 202
    assert s["aggregate_output_tps"] == 101.0
    assert s["ttft_s"]["median"] == 0.1


def test_prompts_are_deterministic_and_nonced():
    assert build_prompts(8, 1) == build_prompts(8, 1)
    assert len(build_prompts(4, 1, long_context_sentences=10)[0]) > len(build_prompts(4, 1)[0])
    p = build_prompts(1, 1)[0]
    assert with_nonce(p) != with_nonce(p) and with_nonce(p).endswith(p)


def test_replace_between():
    text = "a\n<!-- t:start -->\nold\n<!-- t:end -->\nb"
    assert replace_between(text, "t", "new") == "a\n<!-- t:start -->\nnew\n<!-- t:end -->\nb"

"""Streaming client for any OpenAI-compatible chat completions endpoint."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

import httpx


@dataclass
class RequestResult:
    ok: bool
    ttft_s: float | None  # request sent -> first content token received
    total_s: float  # request sent -> stream finished
    output_tokens: int
    decode_tps: float | None  # tokens after the first, divided by the time after the first
    token_source: str  # "usage" when the server reported it, else "chunks"
    text: str
    error: str | None = None
    connect_retries: int = 0
    prompt_tokens: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def parse_sse_line(line: str) -> dict | None:
    """Return the JSON payload of one server-sent-events line, or None for keep-alives and [DONE]."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return None
    return json.loads(data)


def chunk_text(event: dict) -> str:
    """Visible text in one streamed chunk; reasoning fields are counted as output too."""
    out = ""
    for choice in event.get("choices") or []:
        delta = choice.get("delta") or {}
        out += delta.get("content") or ""
        out += delta.get("reasoning_content") or delta.get("reasoning") or ""
    return out


# A connection refused or reset before the request was accepted is safe to retry; the clock keeps
# running from the first attempt, so the wait shows up in time to first token.
CONNECT_RETRIES = 20


def decode_rate(tokens: int, ttft_s: float | None, total_s: float) -> float | None:
    if ttft_s is None or tokens < 2 or total_s <= ttft_s:
        return None
    return (tokens - 1) / (total_s - ttft_s)


def stream_chat(
    client: httpx.Client,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    extra_body: dict | None = None,
    timeout: float = 600.0,
) -> RequestResult:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        body.update(extra_body)
    t0 = time.perf_counter()
    ttft = None
    text = ""
    chunks = 0
    usage_tokens = None
    prompt_tokens = None
    retries = 0
    while True:
        try:
            with client.stream(
                "POST", f"{base_url}/v1/chat/completions", json=body, timeout=timeout
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    event = parse_sse_line(line)
                    if event is None:
                        continue
                    piece = chunk_text(event)
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        text += piece
                        chunks += 1
                    usage = event.get("usage")
                    if usage and usage.get("completion_tokens") is not None:
                        usage_tokens = int(usage["completion_tokens"])
                        prompt_tokens = usage.get("prompt_tokens")
            break
        except httpx.ConnectError as exc:
            if retries >= CONNECT_RETRIES or ttft is not None:
                return RequestResult(False, ttft, time.perf_counter() - t0, 0, None, "none", text,
                                     repr(exc), retries)
            retries += 1
            time.sleep(0.05 * retries)
        except Exception as exc:  # noqa: BLE001
            return RequestResult(False, ttft, time.perf_counter() - t0, 0, None, "none", text,
                                 repr(exc), retries)
    total = time.perf_counter() - t0
    tokens = usage_tokens if usage_tokens is not None else chunks
    source = "usage" if usage_tokens is not None else "chunks"
    return RequestResult(True, ttft, total, tokens, decode_rate(tokens, ttft, total), source, text,
                         None, retries, prompt_tokens)


def chat_once(
    client: httpx.Client,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    extra_body: dict | None = None,
) -> str:
    """Non-streaming call for the quality task; returns the message text."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if extra_body:
        body.update(extra_body)
    for attempt in range(CONNECT_RETRIES + 1):
        try:
            resp = client.post(f"{base_url}/v1/chat/completions", json=body, timeout=600.0)
            break
        except httpx.ConnectError:
            if attempt == CONNECT_RETRIES:
                raise
            time.sleep(0.05 * (attempt + 1))
    resp.raise_for_status()
    msg = resp.json()["choices"][0]["message"]
    return msg.get("content") or ""

"""A fixed, seeded set of chat prompts for the speed benchmark."""

from __future__ import annotations

import random
import uuid

TOPICS = [
    "how a city water network keeps pressure steady",
    "why bread goes stale",
    "how a bicycle gear system works",
    "the history of the printing press",
    "how vaccines train the immune system",
    "why the sky looks blue",
    "how a refrigerator moves heat",
    "the main causes of inflation",
    "how a search engine ranks pages",
    "how tides are formed",
    "why some metals rust and others do not",
    "how noise-cancelling headphones work",
    "how a bill becomes law in a parliament",
    "the life cycle of a star",
    "how credit card payments are authorised",
    "why leaves change colour in autumn",
]

TASKS = [
    "Explain {topic} to a curious teenager in about 300 words.",
    "Write a detailed step-by-step explanation of {topic}, with at least six steps.",
    "Write a short essay on {topic}. Use three paragraphs.",
    "Describe {topic} for a new employee who needs to brief a customer about it.",
]

# Filler context used by the long-prompt workload, so prefill cost is visible in time to first token.
CONTEXT_SENTENCES = [
    "The quarterly report notes that shipments rose in the northern region.",
    "Maintenance logs show the pump on line three was serviced twice in March.",
    "The customer survey received responses from four separate offices.",
    "Staff in the finance team moved to the new building in the spring.",
    "The warehouse added two loading bays and a second forklift.",
    "Energy use fell after the lighting upgrade in the main hall.",
    "The audit found that invoices were usually approved within five days.",
    "A new supplier for packaging material was selected after a trial.",
]


def build_prompts(n: int, seed: int, long_context_sentences: int = 0) -> list[str]:
    """Return n prompts chosen deterministically from the topic and task templates."""
    rng = random.Random(seed)
    combos = [(t, k) for t in TOPICS for k in TASKS]
    rng.shuffle(combos)
    prompts = []
    for i in range(n):
        topic, task = combos[i % len(combos)]
        text = task.format(topic=topic)
        if long_context_sentences:
            ctx = " ".join(rng.choice(CONTEXT_SENTENCES) for _ in range(long_context_sentences))
            text = f"Background notes:\n{ctx}\n\nIgnore the background notes. {text}"
        prompts.append(text)
    return prompts


def with_nonce(prompt: str) -> str:
    """Prefix a unique id so a server's prompt cache cannot reuse an earlier request's prefill."""
    return f"[request {uuid.uuid4().hex[:12]}]\n{prompt}"

"""A fixed arithmetic task with an exact check, used to compare quantisation levels."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

INSTRUCTION = "Compute the value of this expression. Reply with only the final integer, nothing else.\n"


@dataclass(frozen=True)
class Item:
    id: str
    band: str
    expression: str
    answer: int

    @property
    def prompt(self) -> str:
        return INSTRUCTION + self.expression


def _band_expression(rng: random.Random, band: str) -> str:
    r = rng.randint
    if band == "add-sub":
        return f"{r(100, 999)} + {r(100, 999)} - {r(100, 999)}"
    if band == "multiply":
        return f"{r(12, 99)} * {r(12, 99)}"
    if band == "mixed":
        return f"{r(11, 99)} * {r(3, 9)} + {r(100, 999)} - {r(10, 99)}"
    if band == "nested":
        return f"({r(10, 99)} + {r(10, 99)}) * {r(3, 12)} - {r(10, 99)} * {r(2, 9)}"
    raise ValueError(band)


BANDS = ["add-sub", "multiply", "mixed", "nested"]


def build_items(n: int, seed: int) -> list[Item]:
    """n items spread evenly over the four bands; answers computed by Python, not by a model."""
    rng = random.Random(seed)
    items = []
    for i in range(n):
        band = BANDS[i % len(BANDS)]
        expr = _band_expression(rng, band)
        # Expressions use only integers, + - * and parentheses, so eval is exact here.
        items.append(Item(f"q{i:03d}", band, expr, int(eval(expr, {"__builtins__": {}}))))
    return items


_INT = re.compile(r"-?\d[\d,]*")
_BOXED = re.compile(r"\\boxed\{([^}]*)\}")
_FINAL = re.compile(r"final answer", re.IGNORECASE)


def _to_int(token: str) -> int | None:
    try:
        return int(token.replace(",", ""))
    except ValueError:
        return None


def parse_answer(text: str) -> int | None:
    """Integer after the last "final answer", else in the last \boxed{}, else the last integer."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).replace("\u2212", "-")
    finals = list(_FINAL.finditer(text))
    if finals:
        m = _INT.search(text, finals[-1].end())
        if m:
            return _to_int(m.group(0))
    boxed = _BOXED.findall(text)
    if boxed:
        m = _INT.search(boxed[-1])
        if m:
            return _to_int(m.group(0))
    matches = _INT.findall(text)
    return _to_int(matches[-1]) if matches else None


def is_correct(item: Item, reply: str) -> bool:
    return parse_answer(reply) == item.answer

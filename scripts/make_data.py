"""Write the fixed benchmark prompts and the arithmetic quality items to data/."""

from __future__ import annotations

import argparse

from plbench.io import DATA, write_json
from plbench.prompts import build_prompts
from plbench.quality import build_items

PROMPT_SEED = 20261209
ITEM_SEED = 7


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--long-prompts", type=int, default=4)
    ap.add_argument("--items", type=int, default=200)
    args = ap.parse_args()
    write_json(DATA / "prompts.json", {
        "seed": PROMPT_SEED,
        "chat": build_prompts(args.prompts, PROMPT_SEED),
        "long": build_prompts(args.long_prompts, PROMPT_SEED + 1, long_context_sentences=140),
    })
    items = build_items(args.items, ITEM_SEED)
    write_json(DATA / "arith_items.json", {
        "seed": ITEM_SEED,
        "items": [{"id": i.id, "band": i.band, "expression": i.expression, "answer": i.answer}
                  for i in items],
    })
    print(f"wrote {args.prompts} chat prompts, {args.long_prompts} long prompts, {args.items} items")


if __name__ == "__main__":
    main()

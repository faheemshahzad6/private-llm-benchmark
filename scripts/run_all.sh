#!/usr/bin/env bash
# Full run: data, local quantisation, idle check, speed benchmark, quality task, cost, tables.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/make_data.py
uv run --group convert python scripts/convert_models.py
uv run python scripts/check_idle.py
uv run python scripts/bench.py
uv run python scripts/quality.py
uv run python scripts/cost.py
uv run python scripts/make_tables.py

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
uv run python -m src.part2.run --config config/part2/gnn.yaml "$@"

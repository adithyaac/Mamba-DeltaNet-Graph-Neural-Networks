#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
uv run python -m src.part1.train --config config/part1/cipher.yaml "$@"

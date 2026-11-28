# ANLP Assignment 3

## Setup

```bash
uv sync
cp .env.example .env
```

## Part 1

```bash
uv run python -m src.part1.check_kernel
uv run python -m src.part1.bench
bash scripts/part1/test_training.sh
bash scripts/part1/test_training.sh --wandb
bash scripts/part1/test_training.sh --models hybrid
uv run python -m src.part1.upload
bash scripts/part1/test_assn.sh
bash scripts/part1/test_assn.sh --local
bash scripts/part1/test_assn.sh --heldout
uv run python -m src.part1.analysis
```

## Part 2

```bash
uv run python -m src.part2.tune
bash ./scripts/part2/test_gnn.sh
bash ./scripts/part2/test_gnn.sh --wandb
bash ./scripts/part2/test_gnn.sh --ta
```

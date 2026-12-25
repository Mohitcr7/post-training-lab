#!/usr/bin/env bash
# Full study. Finished steps are skipped, so it is safe to stop and start again.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-uv run python}
TEST_LIMIT=${TEST_LIMIT:-1319}  # the whole test set; every arm must use the same value

train() { [ -f "$2/train.json" ] || $PY train.py "$1" --out "$2" "${@:3}"; }
test_() { [ -f "$1/test.json" ] || $PY evaluate.py --split test --limit "$TEST_LIMIT" --out "$1" "${@:2}"; }

[ -f data/overlap.json ] || $PY data.py
test_ runs/base
for s in 0 1 2; do
  train sft  "runs/sft-s$s" --seed "$s"
  test_ "runs/sft-s$s" --adapters "runs/sft-s$s/adapter"
  train grpo "runs/grpo-s$s" --seed "$s"
  test_ "runs/grpo-s$s" --adapters "runs/grpo-s$s/adapter"
  train grpo "runs/sft_grpo-s$s" --seed "$s" --start "runs/sft-s$s/adapter"
  test_ "runs/sft_grpo-s$s" --adapters "runs/sft-s$s/adapter" "runs/sft_grpo-s$s/adapter"
done
$PY report.py

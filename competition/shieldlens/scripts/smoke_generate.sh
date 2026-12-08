#!/usr/bin/env bash
# Local smoke: build a tiny dataset and oracle-score the gold assistants.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
OUT="${1:-data/shieldlens-smoke}"
python3 competition/shieldlens/data/generate.py --out-dir "$OUT" --train-n 44 --eval-n 24 --grpo-groups 16 --seed 7
python3 competition/shieldlens/eval/evaluate.py --gold "$OUT/eval.jsonl" --seed 7
echo "smoke ok → $OUT"

#!/usr/bin/env bash
# CPU check: build a tiny set and score the gold replies. Exits non-zero if the metric breaks.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
OUT="${1:-data/speakllm-smoke}"
python3 competition/speakllm/data/spokenwoz.py --fixture
python3 competition/speakllm/data/generate.py --out-dir "$OUT" --train-n 40 --eval-n 24 --grpo-groups 16 --seed 7
python3 competition/speakllm/eval/evaluate.py --gold "$OUT/eval.jsonl" --seed 7
python3 competition/speakllm/messages.py
python3 competition/speakllm/data/scrape_incar.py --fixture
python3 competition/speakllm/data/incar.py --fixture
python3 competition/speakllm/data/dupcheck.py --fixture
echo "smoke ok → $OUT"

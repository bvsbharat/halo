#!/usr/bin/env bash
# Score the held-out file at seeds 7, 17, and 27. Run inside the Halo image.
#   bash competition/speakllm/scripts/eval_seeds.sh baseline
#   ADAPTER=/tmp/speakllm-sft-ministral3-8b bash competition/speakllm/scripts/eval_seeds.sh adapter
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
MODE="${1:?baseline or adapter}"
GOLD="${GOLD:-data/speakllm/eval.jsonl}"
MODEL="${MODEL:-mistralai/Ministral-3-8B-Instruct-2512-BF16}"
ADAPTER="${ADAPTER:-/tmp/speakllm-sft-ministral3-8b}"
OUTDIR="${OUTDIR:-/tmp/speakllm-preds}"
mkdir -p "$OUTDIR"
if [[ ! -f "$GOLD" ]]; then
  python3 competition/speakllm/data/generate.py --out-dir data/speakllm --train-n 400 --eval-n 120 --grpo-groups 200 --seed 7
fi
for seed in 7 17 27; do
  out="$OUTDIR/${MODE}-seed${seed}.jsonl"
  args=(--gold "$GOLD" --out "$out" --model "$MODEL" --seed "$seed")
  if [[ "$MODE" == baseline ]]; then
    args+=(--system-prompt competition/speakllm/prompts/baseline_system.txt)
  elif [[ "$MODE" == adapter ]]; then
    args+=(--adapter "$ADAPTER")
  else
    echo "mode must be baseline or adapter" >&2
    exit 1
  fi
  python competition/speakllm/scripts/predict.py "${args[@]}"
  python3 competition/speakllm/eval/evaluate.py --gold "$GOLD" --pred "$out" --seed "$seed"
done

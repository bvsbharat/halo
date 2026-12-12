#!/usr/bin/env bash
# Download the public held-out file, generate replies, and score them at seeds 7, 17, and 27.
# Run inside the Halo image, on one GPU.
#   bash competition/speakllm/scripts/eval_seeds.sh baseline
#   bash competition/speakllm/scripts/eval_seeds.sh adapter
# ADAPTER is a Hub repo ID or a local LoRA directory. MODEL is the base checkpoint.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
MODE="${1:?baseline or adapter}"
MODEL="${MODEL:-mistralai/Ministral-3-8B-Instruct-2512-BF16}"
ADAPTER="${ADAPTER:-BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA}"
OUTDIR="${OUTDIR:-/tmp/speakllm-preds}"
# BharatBvs/SpeakLLM-data, pinned to the revision that holds the 860-row eval.jsonl.
EVAL_REVISION="ef7eb312a8ac5ab0014faa567aed6ef25f6f47d7"
EVAL_SHA256="d797db1764ad1585e234a13ce9103966d065d360cf9a0ade8f85c8935795e404"
EVAL_URL="https://huggingface.co/datasets/BharatBvs/SpeakLLM-data/resolve/${EVAL_REVISION}/eval.jsonl"
mkdir -p "$OUTDIR"
GOLD="${GOLD:-$OUTDIR/eval.jsonl}"
if [[ ! -f "$GOLD" ]]; then
  curl -fsSL -o "$GOLD" "$EVAL_URL"
  echo "$EVAL_SHA256  $GOLD" | sha256sum -c -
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

#!/usr/bin/env bash
# One GPU, inside the Halo image: data, prompt-only baseline, LoRA SFT, then the adapter.
# Predictions land in /tmp/speakllm-preds. The manifest stays empty until you copy the means in.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
python3 competition/speakllm/data/generate.py --out-dir data/speakllm --train-n 400 --eval-n 120 --grpo-groups 200 --seed 7
bash competition/speakllm/scripts/eval_seeds.sh baseline
bash competition/speakllm/scripts/train_sft.sh
ADAPTER=/tmp/speakllm-sft-ministral3-8b bash competition/speakllm/scripts/eval_seeds.sh adapter

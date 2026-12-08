#!/usr/bin/env bash
# Build the training set, then LoRA-SFT Ministral 3 8B. Run inside the Halo image.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
python3 competition/speakllm/data/generate.py --out-dir data/speakllm --train-n 400 --eval-n 120 --grpo-groups 200 --seed 7
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py competition/speakllm/recipes/sft-ministral3-8b-lora.yaml --report_to=none

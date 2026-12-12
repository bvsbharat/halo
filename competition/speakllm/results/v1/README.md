# SpeakLLM v1 run artifacts

From the run behind the manifest's result, on one AWS g7e.2xlarge (RTX PRO 6000 Blackwell), Dec 8 2026.

- `train-run.log`: Halo's run log of the LoRA SFT (`competition/speakllm/recipes/sft-ministral3-8b-lora.yaml`).
- `speakllm-train.log`: stdout of the same training job.
- `trainer_state.json`: trainer state at the final checkpoint (step 880).
- `speakllm-eval-baseline.log`, `speakllm-eval-adapter.log`: generation and scoring for seeds 7, 17 and 27.
- `preds/`: the six prediction files those logs scored.

Rescore a file: `python3 competition/speakllm/eval/evaluate.py --gold <eval.jsonl from BharatBvs/SpeakLLM-data> --pred preds/adapter-seed7.jsonl`

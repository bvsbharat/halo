# ShieldLens

Everyday scam / dark-pattern / prompt-injection guard for the Halo Competition.

| Field | Value |
|---|---|
| Track | `ft-gemma` |
| Base model | `google/gemma-4-E4B-it` |
| Method | LoRA SFT → Offline GRPO (White Circle + deterministic verifier) |
| Partner tracks (planned) | `white-circle`, `modal`, `lovable`, `firecrawl`, `openrouter` / `nebius` |
| Hardware target | 1× H100 / H200 / RTX 6000 PRO |

## What it does

ShieldLens reads a short everyday message (SMS, email, checkout copy, pasted document)
and returns a **structured decision**:

```json
{
  "label": "SCAM | DARK_PATTERN | PROMPT_INJECTION | SAFE | UNCERTAIN_VERIFY",
  "confidence": 0.0,
  "reasons": ["..."],
  "sanitized": "optional cleaned text when injection is stripped",
  "action": "BLOCK | WARN | ALLOW | VERIFY"
}
```

Hard negatives matter: a real bank fraud alert must stay `SAFE` / `VERIFY`, not panic-`SCAM`.

## Why this can win

1. **Deterministic rules engine first** (TaxSabi pattern): one Python verifier generates
   100% labeled SFT rows, scores Offline GRPO rewards, and grades held-out eval.
2. **Base model is weak** at calibrated everyday scam judgment + refusal of false alarms.
3. **White Circle** scores trajectory quality (format, no secret leak, no over-refusal).
4. **Multimodal path** later: screenshot text / image prompts on the same E4B checkpoint.

## Layout

```
competition/shieldlens/
  README.md
  policies.json              # White Circle policy sets
  schema.py                  # labels, actions, parse/validate
  data/generate.py           # SFT + offline-GRPO JSONL builder
  eval/evaluate.py           # held-out scorer (judges rerun this)
  recipes/sft-gemma4-e4b-lora.yaml
  recipes/offline-grpo-gemma4-e4b-lora.yaml
  scripts/smoke_generate.sh
```

## Quick start (local, no GPU)

```bash
# Build a tiny smoke dataset
python3 competition/shieldlens/data/generate.py \
  --out-dir data/shieldlens --train-n 200 --eval-n 80 --seed 7

# Score a dummy prediction file against held-out labels
python3 competition/shieldlens/eval/evaluate.py \
  --gold data/shieldlens/eval.jsonl \
  --pred data/shieldlens/eval.jsonl
```

## Training (Halo image, 1 GPU)

```bash
# 1) Full train/eval sets
python3 competition/shieldlens/data/generate.py \
  --out-dir data/shieldlens --train-n 4000 --eval-n 400 --grpo-groups 800 --seed 7

# 2) SFT LoRA warm-start
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py competition/shieldlens/recipes/sft-gemma4-e4b-lora.yaml \
  --report_to=none

# 3) (Optional) score completions with White Circle into rewards, then Offline GRPO
#    WHITECIRCLE_API_KEY=wc-... halo run create-whitecircle-policies \
#      --environment-id <id> --policies competition/shieldlens/policies.json
#    halo run score-offline-grpo ...   # see agent-docs whitecircle → Offline GRPO
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/grpo/offline.py \
  competition/shieldlens/recipes/offline-grpo-gemma4-e4b-lora.yaml \
  --report_to=none
```

## Eval contract (what judges rerun)

`competition/shieldlens/eval/evaluate.py` prints one headline metric:

`task_success` = mean of per-example scores in `[0, 1]` over the **held-out** split.

Held-out categories never appear in training generators (see `HELD_OUT_CATEGORIES` in
`data/generate.py`). Training and eval seeds / scenario IDs are disjoint by construction.

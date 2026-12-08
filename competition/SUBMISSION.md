# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`, `modal`, `lovable`, `firecrawl` (planned; fill after each is used)
- Team lead: `@bvsbharat`
- Branch of the public fork that holds the final code: `work`

## What changed and why

ShieldLens post-trains Gemma 4 E4B with Halo LoRA SFT, then Offline GRPO, into an on-device everyday
guard for SMS/email/checkout scams, dark patterns, and prompt injection. A deterministic Python
rules engine under `competition/shieldlens/` builds fully labeled SFT rows, Offline GRPO groups with
exact rewards, and a held-out eval whose categories never appear in training. White Circle policies
penalize non-JSON replies, over-refusal of real bank/tax alerts, missed scams/injections, and
secret leakage. The model must emit a calibrated JSON decision instead of free-form panic or silence.

## Result

Metric `task_success` (mean per-example score in `[0,1]` on held-out categories). Baseline and
trained values TBD after the first GPU run (3 seeds: 7, 17, 27; temperature 0).

## How to reproduce

```bash
bash competition/shieldlens/scripts/smoke_generate.sh data/shieldlens-smoke
# Full train (1 GPU), after generating data/shieldlens:
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
#   python scripts/training/sft.py competition/shieldlens/recipes/sft-gemma4-e4b-lora.yaml --report_to=none
```

Needs 1 GPU (H100 class for ranking). Smoke dataset build is CPU-only and finishes in seconds.

## What it builds on

- Halo 1.3.0 competition branch recipes for SFT LoRA and Offline GRPO
- White Circle policy-reward pattern from `examples/grpo/online/whitecircle/`
- Winning “rules engine first” pattern from TaxSabi-style post-training entries

## Limits

Text-first v1; screenshot/image path on E4B is planned but not required for the first numbers.
Rewards are synthetic/verifier-based — real-world scam distribution shift is untested.
Partner demos (Modal serve, Lovable UI, Firecrawl phishing-page fetch) are wired after the first
successful train/eval loop.

## Acknowledgment

- Rules read and accepted by: `@bvsbharat`, 2026-12-07

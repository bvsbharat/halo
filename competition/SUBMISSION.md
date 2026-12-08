# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none yet
- Team lead: `@bvsbharat`
- Branch of the public fork that holds the final code: `work`

## What changed and why

SpeakLLM post-trains Ministral 3 8B with Halo LoRA SFT, then Offline GRPO, so a chat model
hears a speech-to-text transcript and answers in one spoken turn. A deterministic grammar
under `competition/speakllm/` builds the SFT rows, the Offline GRPO rewards, and a held-out
eval whose tasks and STT noise never appear in training. A turn scores 1 only when the reply
is spoken and the required fact is still in it. A bare um, a second um, a dropped fact, a
guessed repair, a tool claim without a successful tool result, and a spoken code score 0.
The build plan is `competition/speakllm/SPEC.md`.

## Result

Metric `task_success` (fraction of held-out turns that score 1). Baseline and trained values
are empty until the GPU runs (3 seeds: 7, 17, 27; temperature 0). The CPU smoke scores the
gold replies only. That check is not the result.

## How to reproduce

```bash
bash competition/speakllm/scripts/smoke_generate.sh data/speakllm-smoke
# Full train, inside the Halo image:
# bash competition/speakllm/scripts/train_sft.sh
```

The smoke is CPU-only. Training is the LoRA recipe, aimed at 1 GPU. The measured GPU name
is not set.

## What it builds on

- Bharat Bhavnasi, How to Make Voice Agents Sound Human (2026)
- Ready to Speak, EMNLP 2026
- Unlocking the Spoken Style, EMNLP 2026
- Speech-Worthy Alignment, arXiv 2603.12565
- PhoneLLM's say/do rule only. Their weights and PhoneBench are not used.

## Limits

No audio training and no TTS-to-STT round trip yet. One-GPU LoRA memory is unmeasured.
Halo's published full fine-tune of this checkpoint used 8× H200. Partner platforms are
unused. Stage 2 starts from the base checkpoint until the SFT adapter load is confirmed
on the first GPU launch.

## Acknowledgment

- Rules read and accepted by: `@bvsbharat`, 2026-12-07

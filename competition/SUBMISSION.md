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

Chat models are trained as chat agents. SpeakLLM post-trains Ministral 3 8B with Halo
LoRA SFT, then Offline GRPO, into a voice agent. SpokenWOZ word times supply the human
turns. The reply is a short clause the speaker already said, with the true fact still
in it and a pause only after a measured silence. It does not guess a garbled turn, claim a tool action that failed, or read
a code aloud. A turn scores 1 only when the reply is spoken and the fact is present.
The statement is `competition/speakllm/README.md`. The build contract is
`competition/speakllm/SPEC.md`.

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
- SpokenWOZ, Si et al., NeurIPS 2023. Spoken turns and word times. CC BY-NC 4.0. Audio is not used.
- PhoneLLM's say/do rule only. Their weights and PhoneBench are not used.

## Limits

No audio training and no TTS-to-STT round trip yet. SpokenWOZ rows are CC BY-NC 4.0. One-GPU LoRA memory is unmeasured.
Halo's published full fine-tune of this checkpoint used 8× H200. Partner platforms are
unused. Stage 2 starts from the base checkpoint until the SFT adapter load is confirmed
on the first GPU launch.

## Acknowledgment

- Rules read and accepted by: `@bvsbharat`, 2026-12-07

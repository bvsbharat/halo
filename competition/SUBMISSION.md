# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`
- Team lead: `@bvsbharat`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Chat models are trained as chat agents. SpeakLLM post-trains Ministral 3 8B with Halo
LoRA SFT into a voice agent. SpokenWOZ word times supply the human turns. The reply is a
short clause the speaker already said, with the true fact still in it and a pause only after
a measured silence. It does not guess a garbled turn, claim a tool action that failed, or
read a code aloud. A turn scores 1 only when the reply is spoken and the fact is present.
The measured score is SFT-only. The statement is `competition/speakllm/README.md`. The
build contract is `competition/speakllm/SPEC.md`. The root `README.md` is SpeakLLM-first.

## Result

Metric `task_success` on 860 held-out turns (seeds 7, 17, 27; temperature 0): baseline
`0.331395`, SpeakLLM adapter `0.993023`, on `RTX 6000 PRO`. All three seeds matched under
greedy decode. Speak rows alone moved from 0.331 to 0.998; the single held-out `tool_ok`
case still fails on the adapter. The CPU smoke scores gold replies only and is not this
result. Training log, eval logs and the six prediction files are in
`competition/speakllm/results/v1/`; `evaluate.py` rescores each file to the same value.
Writeup Space: https://huggingface.co/spaces/BharatBvs/SpeakLLM · adapter:
https://huggingface.co/BharatBvs/SpeakLLM-3-8B-Instruct · data (train and
held-out eval, CC BY-NC 4.0): https://huggingface.co/datasets/BharatBvs/SpeakLLM-data · X post: https://x.com/bvsbharat/status/2131891052025966702

## How to reproduce

```bash
bash competition/speakllm/scripts/smoke_generate.sh data/speakllm-smoke
# Inside the Halo image, one GPU. Train:
bash competition/speakllm/scripts/train_sft.sh
# Score: download eval.jsonl from the dataset, generate, and score seeds 7/17/27
ADAPTER=BharatBvs/SpeakLLM-3-8B-Instruct bash competition/speakllm/scripts/eval_seeds.sh adapter
bash competition/speakllm/scripts/eval_seeds.sh baseline
```

The smoke is CPU-only and scores the gold replies. Training is the LoRA recipe on 1× `RTX 6000 PRO`.

## What it builds on

- Bharat Bhavnasi, How to Make Voice Agents Sound Human (2026)
- Ready to Speak, EMNLP 2026
- Unlocking the Spoken Style, EMNLP 2026
- Speech-Worthy Alignment, arXiv 2603.12565
- SpokenWOZ, Si et al., NeurIPS 2023. Spoken turns and word times. CC BY-NC 4.0. Audio is not used.
- PhoneLLM's say/do rule only. Their weights and PhoneBench are not used.

## Platforms used

- **Modal** (workspace `bbvsbharat`): deployed app `speakllm-ministral-demo` for a public
  Gradio inference demo on an L4 GPU (base `mistralai/Ministral-3-8B-Instruct-2512-BF16`
  plus adapter `BharatBvs/SpeakLLM-3-8B-Instruct`). Halo SFT training is
  not on Modal. Live UI:
  https://bbvsbharat--speakllm-ministral-demo-gradio-ui.us-east.modal.run · deploy dashboard:
  https://modal.com/apps/bbvsbharat/main/deployed/speakllm-ministral-demo

## Limits

No audio training and no TTS-to-STT round trip yet. SpokenWOZ rows are CC BY-NC 4.0. One-GPU LoRA memory is unmeasured.
Halo's published full fine-tune of this checkpoint used 8× H200. Stage 2 starts from the base checkpoint until the SFT adapter load is confirmed
on the first GPU launch.

## Acknowledgment

- Rules read and accepted by: `@bvsbharat`, 2026-12-07

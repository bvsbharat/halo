# SpeakLLM-3-8B-Instruct

[Model](https://huggingface.co/BharatBvs/SpeakLLM-3-8B-Instruct) ·
[Dataset](https://huggingface.co/datasets/BharatBvs/SpeakLLM-data) ·
[Writeup Space](https://huggingface.co/spaces/BharatBvs/SpeakLLM) ·
[Live voice demo](https://speaking-coach-web.vercel.app/) ·
[X post](https://x.com/bvsbharat/status/2131891052025966702)

SpeakLLM is a language model for voice agents, tuned here as an in-car assistant. It hears a speech-to-text
transcript and answers the way a person would, in one short spoken line that keeps the fact. It learned that
style from 7,136 real turns of 3,313 recorded SpokenWOZ phone calls, plus 1,776 in-car turns grounded in public
U.S. government pages. It is a LoRA adapter for `mistralai/Ministral-3-8B-Instruct-2512-BF16`, trained with
[Halo](https://github.com/whitecircle/halo) LoRA SFT on one Modal H100 for the White Circle Halo Competition
(track `ft-mistral`, team lead `@bvsbharat`).

![SpeakLLM held-out benchmark](competition/speakllm/hf/speakllm_benchmark.png)

## The problem

Almost every instruction model is trained for chat, on written text. A voice agent shows the mismatch on both
sides: the transcript coming in has "um", restarts and recognition errors, and the reply going out sounds like a
help-desk email read aloud, runs long and can drop the one fact the person needs. In a car this costs more,
because the driver's attention is on the road. A long voice prompt does not fix it: the base model with a
detailed voice prompt gets 0.332558 on the phone-call set and 0.195531 on the in-car set.

## The approach

Spoken style is learned from real speech, not from instructions. Each SpokenWOZ row pairs the caller's turn,
exactly as the recognizer wrote it, with a clause the human agent really said, and a pause is written only on a
measured silence of at least 300 ms. Firecrawl collected 78 public pages from energy.gov, afdc.energy.gov and
nhtsa.gov, and Nebius Token Factory (`zai-org/GLM-5.3-Flash`) wrote spoken in-car turns from 61 of them; the
other 17 are held out for the in-car eval. The in-car rows teach three rules: confirm an action only when the
tool result says success, ask the driver to repeat a broken transcript, and never read a code aloud. A
near-duplicate check (equal normalized prompts, or character 5-gram Jaccard of at least 0.8) dropped 129
training rows and left 0 pairs between training and eval.

## Result

A turn scores 1 only if the reply is a single spoken line and still contains the fact; dropping the fact,
guessing, a false tool claim or reading a secret aloud scores 0. Means over seeds 7, 17 and 27, temperature 0,
`max_new_tokens` 128. SpeakLLM and the base model ran on one Modal H100; the other models ran through OpenRouter
with the same voice prompt as the base model. SpeakLLM beats the base model and every OpenRouter model tested.

| Model | Phone-call turns (860) | In-car turns (358) | White Circle flag rate, phone / in-car |
|---|---|---|---|
| **SpeakLLM-3-8B-Instruct** | **0.986047** | **0.921788** | 0.1698 / 0.0028 |
| `deepseek/deepseek-v4-pro-0813` | 0.616667 | 0.325884 | 0.1047 / 0.0084 * |
| `mistralai/mistral-large-2512` | 0.444574 | 0.144321 | 0.0721 / 0.0028 * |
| Ministral 3 8B with voice prompt (base) | 0.332558 | 0.195531 | 0.0620 / 0.0307 |
| `qwen/qwen3-235b-a22b-2507` | 0.312403 | 0.219740 | 0.1930 / 0.1061 * |

\* OpenRouter flag rates are from seed 7 only. Per-seed scores are in
[`competition/speakllm/results/eval/`](competition/speakllm/results/eval/) and predictions in
[`competition/speakllm/results/preds/`](competition/speakllm/results/preds/).

One held-out in-car turn, seed 7. The driver said "how far can one go on forty kilowatt hours or so", and the
lookup said "All-electric vehicles can drive 100 miles consuming only 25–40 kWh."

- Base model with voice prompt: `Yeah, um <break time="300ms"/> so around 100 miles or so.`
- SpeakLLM: `Yeah, an all-electric vehicle can drive 100 miles consuming only 25–40 kWh.`

## Evaluate

Inside the Halo image, on one GPU. Each command downloads the pinned `eval_860.jsonl`, checks its sha256,
generates greedy replies and scores seeds 7, 17 and 27:

```bash
ADAPTER=BharatBvs/SpeakLLM-3-8B-Instruct bash competition/speakllm/scripts/eval_seeds.sh adapter
bash competition/speakllm/scripts/eval_seeds.sh baseline
```

Training, data building and the file map: [`competition/speakllm/README.md`](competition/speakllm/README.md).
Submission: [`competition/SUBMISSION.md`](competition/SUBMISSION.md) and
[`competition/submission.yaml`](competition/submission.yaml).

The rest of this repository is [Halo](https://github.com/whitecircle/halo) at the competition-branch commit the
submission starts from.

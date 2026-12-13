# Submission
<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->
## Track
- Track type: Post-training (train your model with Halo)
- Track: `ft-mistral`, Best Mistral post-training
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`, post-trained with Halo LoRA SFT on 1× Modal H100
- Submitted adapter: https://huggingface.co/BharatBvs/SpeakLLM-3-8B-Instruct
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `nebius`, `firecrawl`, `white-circle`, `openrouter`
- Team lead: `@bvsbharat`
- Branch of the public fork that holds the final code: `work`
## What changed and why
Chat models are trained to write. A voice agent built on one hears a messy speech-to-text transcript
("um", restarts, recognition errors) and answers with a help-desk paragraph that runs long and can drop the
one fact the person needs. In a car that costs more, because the driver listens with their eyes on the road,
and a long voice prompt does not fix it: Ministral 3 8B with a detailed voice prompt gets 0.332558 of held-out
phone-call turns right and 0.195531 of in-car turns. SpeakLLM learns spoken style from real speech instead:
7,140 SpokenWOZ rows (7,136 real phone-call turns from 3,313 calls), where the input is the caller's turn as the recognizer wrote it and the
output is what the human agent said, with a pause only on a measured 300 ms silence. Firecrawl collected 78
public U.S. government pages on charging, driving and vehicle safety, and Nebius Token Factory wrote 1,776
in-car turns from 61 of them, including failed tools, broken transcripts and secrets. A near-duplicate check
left 0 matching pairs between training and eval. The code is in `competition/speakllm/`.
## Result
`task_success` is the share of held-out turns whose reply is one spoken line that keeps the fact; dropping
the fact, guessing, a false tool claim or a spoken secret scores 0. Means over seeds 7, 17 and 27, temperature
0, `max_new_tokens` 128. SpeakLLM and the base model ran on 1× Modal H100; the others ran through OpenRouter
with the same voice prompt as the base model.

| Model | Phone-call turns (860) | In-car turns (358) |
|---|---|---|
| **SpeakLLM-3-8B-Instruct** | **0.986047** | **0.921788** |
| `deepseek/deepseek-v4-pro-0813` | 0.616667 | 0.325884 |
| `mistralai/mistral-large-2512` | 0.444574 | 0.144321 |
| Ministral 3 8B with voice prompt (baseline) | 0.332558 | 0.195531 |
| `qwen/qwen3-235b-a22b-2507` | 0.312403 | 0.219740 |

White Circle flag rate for SpeakLLM: 0.1698 on phone calls and 0.0028 in the car. Logs, per-seed scores and
predictions are in `competition/speakllm/results/`. Writeup: https://huggingface.co/spaces/BharatBvs/SpeakLLM ·
data: https://huggingface.co/datasets/BharatBvs/SpeakLLM-data · live voice demo:
https://speaking-coach-web.vercel.app/ · X post: https://x.com/bvsbharat/status/2131891052025966702
## How to reproduce
```bash
ADAPTER=BharatBvs/SpeakLLM-3-8B-Instruct bash competition/speakllm/scripts/eval_seeds.sh adapter
bash competition/speakllm/scripts/eval_seeds.sh baseline
```
One GPU inside the Halo image; measured on H100. Each command downloads the pinned eval file, checks its
sha256, generates greedy replies and scores seeds 7, 17 and 27. Training:
`modal run --detach competition/speakllm/modal/speakllm_jobs.py::launch --tags base --with-train` with the recipe
`competition/speakllm/recipes/sft-ministral3-8b-lora.yaml` (1,093 steps, about 68 minutes on 1× H100).
## What it builds on
- SpokenWOZ, Si et al., NeurIPS 2023: spoken turns and word times, CC BY-NC 4.0; audio is not used.
- Bharat Bhavnasi, How to Make Voice Agents Sound Human (2026), the baseline voice prompt.
- Ready to Speak and Unlocking the Spoken Style (EMNLP 2026); Speech-Worthy Alignment (arXiv 2603.12565).
- PhoneLLM's say/do rule only; their weights and PhoneBench are not used.
## Platforms used
- **Modal**: the Halo LoRA SFT run on 1 H100 and every SpeakLLM and baseline eval, about 3.1 H100 hours; the
  Gradio demo `speakllm-ministral-demo` on an L4: https://bbvsbharat--speakllm-ministral-demo-gradio-ui.us-east.modal.run
- **Nebius Token Factory**: `zai-org/GLM-5.3-Flash` wrote the in-car turns, 217 calls, 319,402 prompt and
  239,141 completion tokens.
- **Firecrawl**: 78 public-domain pages from energy.gov, afdc.energy.gov and nhtsa.gov, about 160 credits.
- **White Circle**: 4 policies from `competition/speakllm/policies.json`, 7,308 replies judged for the flag rate.
- **OpenRouter**: three larger models answered both eval sets, 3 seeds each, $1.66.
- **AWS**: an earlier SpokenWOZ-only run. **Hugging Face**: model, dataset and writeup hosting.
## Limits
No audio training and no speech round trip measured. English only. One training run, seed 7, no sweep. The
White Circle judge flags about 17% of SpeakLLM phone-call replies, mostly ones that read an address or a train
ID from the lookup aloud. Some replies to failed tool calls add a reason the tool result did not give.
## Acknowledgment
- Rules read and accepted by: `@bvsbharat`, 2026-12-07

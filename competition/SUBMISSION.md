# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`, `nebius`, `firecrawl`, `white-circle`, `openrouter`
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
held-out eval, CC BY-NC 4.0): https://huggingface.co/datasets/BharatBvs/SpeakLLM-data · X post: https://x.com/bvsbharat/status/2131891052025966702 ·
live voice demo: https://speaking-coach-web.vercel.app/

## v2, measured but not judged

v2 adds in-car assistant dialogues (EV charging, navigation, climate, owner-manual questions):
Firecrawl scraped public-domain U.S. government pages, and `nebius: zai-org/GLM-5.3-Flash` wrote
1,776 training rows from them, mixed with 7,140 SpokenWOZ rows. A fresh in-car eval set of 358
rows comes from 17 held-out pages. The near-duplicate check compares prompts (equal after
normalizing, or character 5-gram Jaccard >= 0.8); it dropped 129 train rows and leaves 0 pairs
against either eval set. Halo LoRA SFT ran on one Modal H100. All rows below ran on Modal H100,
greedy, seeds 7/17/27; flag rate = replies flagged by a White Circle policy.

| Set | v1 (judged) | base | v2 |
|---|---|---|---|
| eval_860 task_success | 0.993023 | 0.332558 | 0.986047 |
| eval_860 flag rate | 0.1814 | 0.0620 | 0.1698 |
| eval_incar task_success | 0.642458 | 0.195531 | 0.921788 |
| eval_incar flag rate | 0.1899 | 0.0307 | 0.0028 |

OpenRouter rows with the base voice prompt, task_success on eval_860 / eval_incar:
deepseek/deepseek-v4-pro-0813 0.6167 / 0.3259, mistralai/mistral-large-2512 0.4446 / 0.1443,
qwen/qwen3-235b-a22b-2507 0.3124 / 0.2197. v1 stays the judged result because v2 scores below
0.993023 on eval_860. Logs and predictions: `competition/speakllm/results/v2/`. Adapter:
https://huggingface.co/BharatBvs/SpeakLLM-3-8B-Instruct-v2 · data:
https://huggingface.co/datasets/BharatBvs/SpeakLLM-v2-data

## How to reproduce

```bash
bash competition/speakllm/scripts/smoke_generate.sh data/speakllm-smoke
# Inside the Halo image, one GPU. Train:
bash competition/speakllm/scripts/train_sft.sh
# Score: download eval.jsonl from the dataset, generate, and score seeds 7/17/27
ADAPTER=BharatBvs/SpeakLLM-3-8B-Instruct bash competition/speakllm/scripts/eval_seeds.sh adapter
bash competition/speakllm/scripts/eval_seeds.sh baseline
# v2 on the in-car set
curl -fsSL -o /tmp/eval_incar.jsonl https://huggingface.co/datasets/BharatBvs/SpeakLLM-v2-data/resolve/main/eval_incar.jsonl
GOLD=/tmp/eval_incar.jsonl ADAPTER=BharatBvs/SpeakLLM-3-8B-Instruct-v2 OUTDIR=/tmp/speakllm-v2-preds bash competition/speakllm/scripts/eval_seeds.sh adapter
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
  plus adapter `BharatBvs/SpeakLLM-3-8B-Instruct`), and the v2 Halo LoRA SFT run and the
  3-seed evals of base, v1 and v2, about 3.08 H100 hours (roughly $12-15). The judged v1
  adapter was trained on AWS. Live UI:
  https://bbvsbharat--speakllm-ministral-demo-gradio-ui.us-east.modal.run · deploy dashboard:
  https://modal.com/apps/bbvsbharat/main/deployed/speakllm-ministral-demo
- **Nebius Token Factory**: `zai-org/GLM-5.3-Flash` wrote the v2 in-car dialogues, 217 calls,
  319,402 prompt and 239,141 completion tokens.
- **Firecrawl**: scraped 78 public-domain pages from energy.gov, afdc.energy.gov and nhtsa.gov
  plus their policy pages, about 160 credits.
- **White Circle**: 4 policies from `competition/speakllm/policies.json`, then 7,308 scoring
  rows judged for the flag rate of base, v1, v2 and three OpenRouter models.
- **OpenRouter**: three larger prompted models answered both eval sets, 3 seeds each, $1.66.

## Limits

No audio training and no TTS-to-STT round trip yet. v2 regresses on eval_860 (0.986047 against 0.993023), and the White Circle judge flags about 17-18% of v1 and v2 SpokenWOZ replies, mostly ones that read an address or train ID aloud. SpokenWOZ rows are CC BY-NC 4.0. One-GPU LoRA memory is unmeasured.
Halo's published full fine-tune of this checkpoint used 8× H200. Stage 2 starts from the base checkpoint until the SFT adapter load is confirmed
on the first GPU launch.

## Acknowledgment

- Rules read and accepted by: `@bvsbharat`, 2026-12-07

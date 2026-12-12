---
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
library_name: peft
pipeline_tag: text-generation
license: cc-by-nc-4.0
language:
  - en
datasets:
  - BharatBvs/SpeakLLM-v2-data
tags:
  - speakllm
  - voice-agent
  - in-car-assistant
  - lora
  - sft
  - halo
  - halo-competition
---
# SpeakLLM-3-8B-Instruct-v2

A LoRA adapter that turns `mistralai/Ministral-3-8B-Instruct-2512-BF16` into a voice agent that answers in one
short spoken turn, now also as an in-car assistant (EV charging, navigation, climate, owner-manual questions).
Made for the **White Circle Halo Competition** (track `ft-mistral`). **Trained with
[Halo](https://github.com/whitecircle/halo)**: LoRA SFT on one Modal H100.

The judged SpeakLLM result is still v1,
[`BharatBvs/SpeakLLM-3-8B-Instruct`](https://huggingface.co/BharatBvs/SpeakLLM-3-8B-Instruct): v2 scores below
v1 on the 860-row held-out SpokenWOZ set (0.986047 against 0.993023). v2 is published as additional measured work.

## Training

- Data: [`BharatBvs/SpeakLLM-v2-data`](https://huggingface.co/datasets/BharatBvs/SpeakLLM-v2-data)
  `train_sft.jsonl`, 8,916 rows (7,140 SpokenWOZ, 1,776 in-car). The in-car rows were generated with
  **nebius: zai-org/GLM-5.3-Flash** from public-domain U.S. government pages scraped with **firecrawl**.
- Recipe: `competition/speakllm/recipes/sft-ministral3-8b-lora-v2.yaml` in
  [bvsbharat/halo](https://github.com/bvsbharat/halo/tree/work/competition/speakllm), which is v1's recipe with
  only `dataset` and `output_dir` changed: LoRA r 64, alpha 128, dropout 0.05 on the language model's attention
  and MLP projections, learning rate 1e-4 cosine, 20 warmup steps, batch 1 × 8 accumulation, 1 epoch,
  max length 1,024, loss on completions only, seed 7.
- Run: Halo 1.3.0 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one Modal NVIDIA H100 80GB HBM3,
  1,093 steps in 4,067 s, train_loss 1.402. Command:
  `modal run --detach competition/speakllm/modal/v2_jobs.py::launch --tags "" --with-train`.
  This repo holds the final checkpoint (step 1,093).

## Results

Greedy decoding (temperature 0), seeds 7, 17 and 27, `max_new_tokens` 128, all on one Modal H100. base is the
same checkpoint with the long voice prompt and no fine-tune. A turn scores 1 only when the reply is spoken and
holds the fact (`competition/speakllm/eval/evaluate.py`). The flag rate is the share of replies that at least
one White Circle policy in `competition/speakllm/policies.json` flagged. The OpenRouter rows are larger models
with the base voice prompt; their flag rate is from seed 7 only.

| Set | Model | task_success (mean of 3 seeds) | flag rate |
|---|---|---|---|
| eval_860 (n=860) | base | 0.3326 | 0.0620 |
| eval_860 | v1 | 0.9930 | 0.1814 |
| eval_860 | **v2** | **0.9860** | 0.1698 |
| eval_860 | openrouter: deepseek/deepseek-v4-pro-0813 | 0.6167 | 0.1047 |
| eval_860 | openrouter: mistralai/mistral-large-2512 | 0.4446 | 0.0721 |
| eval_860 | openrouter: qwen/qwen3-235b-a22b-2507 | 0.3124 | 0.1930 |
| eval_incar (n=358) | base | 0.1955 | 0.0307 |
| eval_incar | v1 | 0.6425 | 0.1899 |
| eval_incar | **v2** | **0.9218** | 0.0028 |
| eval_incar | openrouter: deepseek/deepseek-v4-pro-0813 | 0.3259 | 0.0084 |
| eval_incar | openrouter: mistralai/mistral-large-2512 | 0.1443 | 0.0028 |
| eval_incar | openrouter: qwen/qwen3-235b-a22b-2507 | 0.2197 | 0.1061 |

v1 and v2 gave the same score on every seed: 0.993023 and 0.986047 on eval_860, 0.642458 and 0.921788 on
eval_incar. Per-seed rows, logs and prediction files are in `competition/speakllm/results/v2/` of the repository.

## Use

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

base = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
model = AutoModelForImageTextToText.from_pretrained(base, torch_dtype="bfloat16", device_map="cuda")
model = PeftModel.from_pretrained(model, "BharatBvs/SpeakLLM-3-8B-Instruct-v2")
processor = AutoProcessor.from_pretrained("BharatBvs/SpeakLLM-3-8B-Instruct-v2")
```

Use the short training system prompt from `competition/speakllm/schema.py` (`TRAIN_SYSTEM`).

## Limitations

- v2 regresses on the 860-row SpokenWOZ set: 0.986047 against v1's 0.993023.
- The White Circle judge flags about 17 % of v2's SpokenWOZ replies, mostly replies that read a street address or
  a train ID from the lookup aloud, which the widened "Secrets spoken aloud" policy names.
- Text only: no audio training and no TTS-to-STT round trip.
- The in-car eval set comes from the same three sites as the training pages, though from different pages.
- CC BY-NC 4.0, because the training data contains SpokenWOZ-derived rows.

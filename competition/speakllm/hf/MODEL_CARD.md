---
language:
  - en
license: cc-by-nc-4.0
library_name: peft
tags:
  - speakllm
  - voice-agent
  - lora
  - mistral
  - conversational
  - halo-competition
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
base_model_relation: adapter
datasets:
  - BharatBvs/SpeakLLM-data
  - ssz1111/SpokenWOZ-Train-Text
pipeline_tag: text-generation
model-index:
  - name: SpeakLLM-Ministral-3-8B-Instruct-LoRA
    results:
      - task:
          type: text-generation
          name: Spoken voice-agent reply
        dataset:
          name: SpeakLLM held-out (SpokenWOZ dev + specials)
          type: custom
          split: eval
          args:
            n: 860
        metrics:
          - type: task_success
            value: 0.993023
            name: SpeakLLM adapter
          - type: task_success
            value: 0.331395
            name: Baseline (prompt-only)
---

# Model Card for SpeakLLM (Ministral 3 8B LoRA)

**SpeakLLM** turns a chat instruction model into a **voice agent**. It takes a messy
speech-to-text transcript (plus an optional lookup line) and answers in one short
spoken turn a person would say.

This repository holds the **LoRA adapter** only. Load it on top of
[`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16).

This model is for the **White Circle Halo Competition** (track `ft-mistral`) and was trained with
[Halo](https://github.com/whitecircle/halo) (LoRA SFT). Training and eval data:
[`BharatBvs/SpeakLLM-data`](https://huggingface.co/datasets/BharatBvs/SpeakLLM-data).

## Model Details

- **Developed by:** @bvsbharat
- **Model type:** PEFT LoRA adapter (language-model layers)
- **Language:** English
- **License:** CC BY-NC 4.0 (training speak rows derive from SpokenWOZ, CC BY-NC 4.0)
- **Finetuned from:** `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- **Framework:** Halo 1.3.0 LoRA SFT
- **Hardware:** 1× NVIDIA RTX PRO 6000 (`RTX 6000 PRO`)

### Model Sources

- **Code:** https://github.com/bvsbharat/halo/tree/work/competition/speakllm
- **Private working copy:** https://github.com/bvsbharat/SpeakLLM
- **Writeup Space:** https://huggingface.co/spaces/BharatBvs/SpeakLLM
- **Dataset:** https://huggingface.co/datasets/BharatBvs/SpeakLLM-data
- **Spec:** `competition/speakllm/SPEC.md` in the repo

## Uses

### Direct Use

STT → SpeakLLM → TTS pipelines where the LLM must:

1. Answer in one short spoken line (no markdown / chat filler)
2. Keep the looked-up fact
3. Refuse to invent facts, claim failed tools succeeded, or read secrets aloud

### Out-of-Scope Use

- Medical dosing, crime planning, or other disallowed uses from the competition terms
- Treating outputs as legal/financial advice
- Commercial redistribution of SpokenWOZ-derived weights without a license that allows it
- Expecting waveform / audio understanding (text-only fine-tune)

## Bias, Risks, and Limitations

- Training speak rows come from SpokenWOZ task dialogues (travel domains). Style may not transfer to every domain.
- Measured score is **SFT-only**. Offline GRPO is recipe-ready in the repo but not in these numbers.
- On the held-out set, speak rows reached 0.998; the single `tool_ok` special still scored 0 on the adapter.
- Greedy decode made seeds 7 / 17 / 27 identical.

## How to Get Started

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
ADAPTER = "BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA"

SYSTEM = (
    "You hear a speech-to-text transcript and you answer out loud in one short turn. "
    'Use at most one filler, written exactly as: um <break time="300ms"/> so. '
    "A filler without that pause and the word so is wrong. "
    "No markdown, no lists, and do not say certainly. "
    "If the transcript is too broken to understand, say you missed it and ask them to repeat. "
    "Say you booked, canceled, sent, or called only when the tool result says success. "
    "Never repeat a code, password, or card number."
)

processor = AutoProcessor.from_pretrained(BASE)
model = AutoModelForImageTextToText.from_pretrained(
    BASE,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",
)
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()

user = "wait no is the red line late\nLookup: 8 minutes"
messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": user},
]
encoded = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
)
encoded = {k: v.to(model.device) for k, v in encoded.items() if hasattr(v, "to")}
with torch.inference_mode():
    out = model.generate(**encoded, max_new_tokens=128, do_sample=False)
text = processor.tokenizer.decode(out[0, encoded["input_ids"].shape[-1] :], skip_special_tokens=True)
print(text.strip())
```

### CLI (Halo image)

```bash
# from the SpeakLLM / halo competition checkout
bash competition/speakllm/scripts/train_sft.sh
# downloads eval.jsonl from BharatBvs/SpeakLLM-data, generates, and scores seeds 7/17/27
bash competition/speakllm/scripts/eval_seeds.sh adapter
bash competition/speakllm/scripts/eval_seeds.sh baseline
```

## Training Details

### Training Data

- Published as [`BharatBvs/SpeakLLM-data`](https://huggingface.co/datasets/BharatBvs/SpeakLLM-data) (`train_sft.jsonl`; held-out `eval.jsonl`)
- Speak rows: rebuilt from public SpokenWOZ train text + word times (`ssz1111/SpokenWOZ-Train-Text`, revision `d3aad10f2e5a37e7e1e84375f0db368b5872a044`)
- 7,178 SFT rows after leak filter; 150 measured pause lines
- Tool / repair / secret / drift rows from a small grammar (not SpokenWOZ)
- Hospital and police dialogues dropped; phone / postcode / email slots skipped

### Training Procedure

- Halo LoRA SFT, language-model regex only
- Packing off; `use_liger_kernel: false`
- Checkpoint used for scoring: `checkpoint-880`
- Recipe: `competition/speakllm/recipes/sft-ministral3-8b-lora.yaml`
#### Training Hyperparameters
- LoRA rank 64, alpha 128, on the language model's attention (`q/k/v/o_proj`) and MLP (`gate/up/down_proj`)
- Learning rate 1e-4, cosine schedule, 20 warmup steps
- Batch size 1 per device, gradient accumulation 8, 1 epoch (880 steps), max length 1024
- bf16, seed 7
- Final train loss 1.619; 102,067 output tokens trained on

## Evaluation

| Setting | `task_success` |
|---|---|
| Baseline (same base + long voice prompt, no LoRA) | 0.331395 |
| SpeakLLM adapter | 0.993023 |

- **n:** 860 held-out turns (SpokenWOZ official dev dialogues + specials)
- **Seeds:** 7, 17, 27 (identical under greedy decode)
- **Decode:** temperature 0, `max_new_tokens` 128
- **Hardware:** RTX 6000 PRO
- **Metric:** fraction of turns that are spoken **and** still contain the required fact

Speak subset (855): 0.331 → 0.998.

## Environmental Impact

- **Hardware Type:** 1× RTX PRO 6000 Blackwell Server Edition
- **Cloud Provider:** AWS EC2 `g7e.2xlarge` (us-east-1)
- **Compute Region:** us-east-1
- **Hours used:** 0.47 h of training (1,695 s, `train_runtime` in `competition/speakllm/results/v1/train-run.log`)

## Citation

```bibtex
@misc{speakllm2026,
  title        = {SpeakLLM: Post-training a Chat Model into a Voice Agent},
  author       = {Bhavnasi, Bharat},
  year         = {2026},
  howpublished = {White Circle Halo Competition},
  note         = {ft-mistral, Ministral 3 8B LoRA}
}
```

SpokenWOZ: Si et al., NeurIPS 2023, https://arxiv.org/abs/2305.13040

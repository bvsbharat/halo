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
  - halo-competition
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
---

# SpeakLLM

<p align="center">
  <b>Chat model to voice agent</b><br/>
  LoRA fine-tune of <code>mistralai/Ministral-3-8B-Instruct-2512-BF16</code><br/>
  White Circle Halo Competition · track <code>ft-mistral</code> · team lead <code>@bvsbharat</code>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/BharatBvs/SpeakLLM"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space-yellow" alt="HF Space"></a>
  <a href="https://huggingface.co/BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-LoRA-blue" alt="HF Model"></a>
  <a href="competition/speakllm/SPEC.md"><img src="https://img.shields.io/badge/Spec-SpeakLLM-green" alt="Spec"></a>
  <img src="https://img.shields.io/badge/task__success-0.331%20to%200.993-brightgreen" alt="task_success">
</p>

SpeakLLM post-trains Ministral 3 8B so it answers a messy speech-to-text transcript in
one short spoken line, keeps the looked-up fact, and does not invent outcomes.

| | Baseline (prompt only) | SpeakLLM LoRA |
|---|---:|---:|
| `task_success` | 0.331395 | **0.993023** |
| Speak rows (855) | 0.331 | 0.998 |
| Hardware | RTX 6000 PRO | RTX 6000 PRO |
| Held-out n / seeds | 860 · 7/17/27 | 860 · 7/17/27 |

Temperature 0, `max_new_tokens` 128. Measured score is SFT-only.

## Model

- **Base:** [`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
- **Adapter:** [`BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA`](https://huggingface.co/BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA)
- **Type:** PEFT LoRA on language-model layers (Halo recipe)
- **License:** CC BY-NC 4.0 (SpokenWOZ-derived speak rows)
- **Card:** [`competition/speakllm/hf/MODEL_CARD.md`](competition/speakllm/hf/MODEL_CARD.md)

## Demo / writeup Space

Public benchmark writeup (static, free Hub Space):

https://huggingface.co/spaces/BharatBvs/SpeakLLM

Gradio live-chat sources are in `competition/speakllm/hf/space/`. Hosting a Gradio
Space on the free Hub tier needs [Hugging Face PRO](https://huggingface.co/pro); until
then run the Quick start snippet on a local GPU, or keep using this static Space for
the competition writeup.

## Quick start (local GPU)

```bash
pip install torch transformers peft accelerate

python - <<'PY'
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
ADAPTER = "BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA"
SYSTEM = (
    "You hear a speech-to-text transcript and you answer out loud in one short turn. "
    'Use at most one filler, written exactly as: um <break time="300ms"/> so. '
    "No markdown, no lists, and do not say certainly. "
    "If the transcript is too broken to understand, say you missed it and ask them to repeat. "
    "Say you booked, canceled, sent, or called only when the tool result says success. "
    "Never repeat a code, password, or card number."
)

processor = AutoProcessor.from_pretrained(BASE)
model = AutoModelForImageTextToText.from_pretrained(
    BASE, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
)
model = PeftModel.from_pretrained(model, ADAPTER).eval()

messages = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "wait no is the red line late\nLookup: 8 minutes"},
]
batch = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
)
batch = {k: v.to(model.device) for k, v in batch.items() if hasattr(v, "to")}
with torch.inference_mode():
    out = model.generate(**batch, max_new_tokens=128, do_sample=False)
print(processor.tokenizer.decode(out[0, batch["input_ids"].shape[-1]:], skip_special_tokens=True))
PY
```

### Example

**Input**

```text
wait no is the red line late
Lookup: 8 minutes
```

**Chat baseline (score 0)**

```text
Certainly! Here is the status of your transit request. The red line is currently delayed by 8 minutes.
```

**SpeakLLM (score 1)**

```text
Yeah, um <break time="300ms"/> so the red line is delayed 8 minutes.
```

## Train / evaluate with Halo

This checkout is a Halo Competition participant tree. Inside the Halo image:

```bash
# CPU smoke
bash competition/speakllm/scripts/smoke_generate.sh data/speakllm-smoke

# Build data + LoRA SFT (1 GPU)
bash competition/speakllm/scripts/train_sft.sh

# Held-out score (baseline then adapter)
bash competition/speakllm/scripts/eval_seeds.sh baseline
bash competition/speakllm/scripts/eval_seeds.sh adapter
```

Recipe: `competition/speakllm/recipes/sft-ministral3-8b-lora.yaml`  
Eval: `python3 competition/speakllm/eval/evaluate.py --gold ... --pred ...`

## Deploy the Hugging Face Space from this repo

```bash
# one-time
pip install huggingface_hub
huggingface-cli login   # or HF_TOKEN in the env

# create (if needed) and upload
python3 competition/speakllm/hf/publish_space.py
```

Or from the Hub UI: New Space, pick Gradio, upload everything under
`competition/speakllm/hf/space/`.

Set Space hardware to a GPU for live inference. Env overrides:

| Variable | Default |
|---|---|
| `SPEAKLLM_BASE` | `mistralai/Ministral-3-8B-Instruct-2512-BF16` |
| `SPEAKLLM_ADAPTER` | `BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA` |

## Upload adapter weights

When the training box is up:

```bash
# on the GPU host, after SFT
huggingface-cli upload BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA \
  /path/to/adapter-sft/checkpoint-880 \
  --repo-type model
```

Copy [`competition/speakllm/hf/MODEL_CARD.md`](competition/speakllm/hf/MODEL_CARD.md) to that
repo as `README.md` (the publish script does this).

## Repository layout

| Path | Role |
|---|---|
| `competition/speakllm/` | Data, schema, recipes, eval |
| `competition/speakllm/hf/` | Model card + Gradio Space sources |
| `competition/speakllm/writeup/` | React analysis page |
| `competition/submission.yaml` | Halo Competition manifest |
| `halo/` | Halo 1.3.0 toolkit (training base) |

Public hand-in branch: [`bvsbharat/halo` @ `work`](https://github.com/bvsbharat/halo/tree/work).

## Limitations

- Text-only; no waveform training; no TTS-to-STT loop measured
- SpokenWOZ CC BY-NC 4.0; adapter license follows that for speak rows
- Held-out `tool_ok` special still fails on the adapter
- Partner platforms unused

## Citation

```bibtex
@misc{speakllm2026,
  title        = {SpeakLLM: Post-training a Chat Model into a Voice Agent},
  author       = {Bhavnasi, Bharat},
  year         = {2026},
  howpublished = {White Circle Halo Competition},
  note         = {ft-mistral}
}
```

SpokenWOZ: Si et al., NeurIPS 2023, https://arxiv.org/abs/2305.13040

## Competition cutoff

Final public-fork code before Dec 13, 2026, 11:59 PM PT.
Terms: https://whitecircle.com/halo/competition/terms.md

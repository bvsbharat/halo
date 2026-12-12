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
  - name: SpeakLLM-3-8B-Instruct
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

# SpeakLLM-3-8B-Instruct

SpeakLLM is a language model for voice agents. It hears a speech-to-text transcript of a person talking
and answers the way a person on a phone call would: one short spoken line that keeps the fact the caller
asked for. It was trained on 7,174 real turns from 3,321 recorded human-to-human phone calls, so the way
it talks comes from people talking, not from people writing.

This repository holds the LoRA adapter for
[`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16),
trained with [Halo](https://github.com/whitecircle/halo) for the **White Circle Halo Competition**
(track `ft-mistral`).

Thanks to the teams whose work and platforms made this model:

- [Mistral AI](https://mistral.ai) for the base model, Ministral 3 8B Instruct.
- [White Circle](https://whitecircle.com) for [Halo](https://github.com/whitecircle/halo), which ran the LoRA SFT, and for running the competition.
- [Modal](https://modal.com) for the GPUs behind the live demo, and for the H100 that will train SpeakLLM v2.
- [AWS](https://aws.amazon.com) for the GPU that trained and scored this adapter (v1), one EC2 `g7e.2xlarge` with an RTX PRO 6000.
- [Hugging Face](https://huggingface.co) for hosting the model, the dataset and the writeup.
- [OpenAI](https://openai.com) for the credits behind the coding work.
- The [SpokenWOZ](https://arxiv.org/abs/2305.13040) authors (Si et al., NeurIPS 2023) for the recorded phone calls the model learned to speak from.

SpeakLLM v2 is in progress and adds these platforms. Each line becomes a result on this card once its run is done:

- [Firecrawl](https://firecrawl.dev) collects public in-car pages (charging, navigation, climate) as source facts.
- [Nebius Token Factory](https://nebius.com/token-factory) writes in-car spoken dialogues from those facts.
- [White Circle](https://whitecircle.com) checks every reply against driver-safety and honesty policies.
- [OpenRouter](https://openrouter.ai) runs larger prompted models on the same eval for comparison.
- [Lovable](https://lovable.dev) hosts the landing page and the voice demo app.

### Competition tracks

- Entered: Best Mistral post-training (`ft-mistral`) and Best use of Modal.
- Entered once the v2 run that uses each platform is done: Best use of Token Factory, Best use of Firecrawl,
  Best use of White Circle, Best use of OpenRouter and Best use of Lovable.

## The problem

Almost every instruction model is trained for chat. Its training data is written text: answers that are
complete, polite and formatted for a screen. A voice agent puts that model between a speech recognizer
and a speech synthesizer, and the mismatch shows on both sides.

- On the way in, people do not talk in clean sentences. The transcript has "um", restarts, half-finished
  words and recognition errors, and a chat model often answers the noise or says it missed the question.
- On the way out, the reply is read aloud. A chat reply sounds like a help-desk email read out loud:
  "Certainly! Here is the status of your request...". It runs long, it can drop the one fact the caller
  needs, and it does not pause where a person would.

A long system prompt asking the model to sound human helps only part of the way. On our held-out calls,
the same base model with a detailed voice prompt gets 0.331 of turns right. The style it needs is not in
its weights.

## The approach

SpeakLLM learns spoken style from real speech instead of from instructions. The data comes from
[SpokenWOZ](https://arxiv.org/abs/2305.13040) (Si et al., NeurIPS 2023), a corpus of phone calls between
two people: a caller with a task (book a hotel, find a train, get an address) and a human agent. Its
public text release has 4,700 calls with the recognizer's transcript and the timing of every word.

Each training example is one moment of a real call:

- **Input:** the caller's turn exactly as the speech recognizer wrote it, fillers and errors included,
  plus a lookup line holding the fact the agent should give.
- **Output:** a clause the human agent actually said on that call, cut so the fact is still in it.
- **Pauses:** a pause tag (`um <break time="300ms"/> so`) is written only where the agent's word timings
  show at least 300 ms of silence next to a filler, and the fact is spoken after it. 135 training
  replies carry a measured pause like this. A speech synthesizer turns the tag into a real pause.

Of the 7,178 training rows, 7,174 are these real turns. The other 4 come from a small grammar and teach
rules a phone call cannot: say an action happened only when the tool result says success, ask the
caller to repeat a transcript too broken to understand, and never read a code or password aloud. No
other language model wrote any training reply.

## Model details

| | |
|---|---|
| Base model | `mistralai/Ministral-3-8B-Instruct-2512-BF16` |
| Adapter | LoRA, rank 64, alpha 128, on the language model's attention and MLP layers |
| Training | Halo LoRA SFT, 1 epoch, 880 steps, 0.47 h on 1× NVIDIA RTX PRO 6000 (AWS `g7e.2xlarge`) |
| Training data | 7,174 real turns from 3,321 SpokenWOZ calls, plus 4 rule rows |
| Eval data | 855 real turns from 390 held-out SpokenWOZ calls, plus 5 rule rows (860 total) |
| Language | English |
| License | CC BY-NC 4.0, following SpokenWOZ |
| Developed by | @bvsbharat |

## Results

The score is `task_success`: the fraction of held-out turns where the reply is a single spoken line
**and** still contains the looked-up fact. A reply that drops the fact, guesses at a broken transcript,
claims a failed action worked, or reads a secret aloud scores 0. The eval calls never appear in training.

| Model | `task_success` (860 turns) | Real speech turns (855) |
|---|---|---|
| Ministral 3 8B with a long voice prompt | 0.331395 | 0.331 |
| SpeakLLM (this adapter) | **0.993023** | **0.998** |

These come from seeds 7, 17 and 27 at temperature 0 with `max_new_tokens` 128, on one RTX PRO 6000. Greedy
decoding made the three seeds identical. On seed 7 the average reply fell from 12.6 words to 8.8 words.
The logs and all six prediction files are in
[`competition/speakllm/results/v1`](https://github.com/bvsbharat/halo/tree/work/competition/speakllm/results/v1).

Two held-out turns from seed 7:

| The caller said | Lookup | Base model with voice prompt | SpeakLLM |
|---|---|---|---|
| okay and may i also know the address of the hotel | 53 to 57 length of road | Yeah, um ... so I missed that, could you say the hotel name again? | Sure the address is 53 to 57 length of road. |
| uh sunday | 17 24 | Yeah, um ... so Sunday's the 17th. | Okay i have a train that arrives at 17:24. |

The base model heard the request and still asked again, or turned the time into a date. SpeakLLM gave
the fact in the agent's own words. One rule row still fails: on the held-out `tool_ok` turn the adapter
does not confirm the successful action, so that row scores 0.

### Model Sources

- **Code:** https://github.com/bvsbharat/halo/tree/work/competition/speakllm
- **Writeup Space:** https://huggingface.co/spaces/BharatBvs/SpeakLLM
- **Dataset:** https://huggingface.co/datasets/BharatBvs/SpeakLLM-data
- **Spec:** `competition/speakllm/SPEC.md` in the repo

## Uses

### Direct Use

Voice pipelines (speech-to-text, then SpeakLLM, then text-to-speech) where the LLM must:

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
ADAPTER = "BharatBvs/SpeakLLM-3-8B-Instruct"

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
- 7,178 SFT rows after the leak filter: 7,174 SpokenWOZ turns from 3,321 calls (135 with a measured pause) and 4 rule rows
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

The results, the metric and the decode settings are under Results above. Rescore any prediction file with
`python3 competition/speakllm/eval/evaluate.py --gold eval.jsonl --pred preds.jsonl`.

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

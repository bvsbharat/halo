---
language:
  - en
license: cc-by-nc-4.0
pretty_name: SpeakLLM data (SpokenWOZ-derived spoken replies)
tags:
  - speakllm
  - voice-agent
  - spokenwoz
  - halo-competition
task_categories:
  - text-generation
size_categories:
  - 1K<n<10K
source_datasets:
  - ssz1111/SpokenWOZ-Train-Text
configs:
  - config_name: sft
    data_files:
      - split: train
        path: train_sft.jsonl
  - config_name: offline_grpo
    data_files:
      - split: train
        path: train_offline_grpo.jsonl
  - config_name: eval
    data_files:
      - split: test
        path: eval.jsonl
---

# SpeakLLM data

Training and held-out eval data for **SpeakLLM**, made for the **White Circle Halo Competition**
(track `ft-mistral`). The adapter
[`BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA`](https://huggingface.co/BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA)
was trained on `train_sft.jsonl` with [Halo](https://github.com/whitecircle/halo) LoRA SFT, on top of
`mistralai/Ministral-3-8B-Instruct-2512-BF16`.

Each row teaches a voice agent to answer a speech-to-text transcript in one short spoken turn that keeps
the looked-up fact.

## Files

| File | Rows | Fields | Used for |
|---|---|---|---|
| `train_sft.jsonl` | 7,178 | `messages` | Halo LoRA SFT (the measured adapter) |
| `train_offline_grpo.jsonl` | 7,178 | `prompt`, `completions`, `rewards` | Halo Offline GRPO recipe (not in the measured score) |
| `eval.jsonl` | 860 | `id`, `split`, `task`, `kind`, `noise`, `source`, `facts`, `tool`, `secrets`, `messages` | held-out eval: 855 `speak`, plus one each of `tool_ok`, `tool_fail`, `repair`, `secret`, `drift` |

The eval rows come from the official SpokenWOZ dev dialogues, which the training rows do not use. The
`secret` row holds a made-up code, not a real credential.

## How it was built

No model wrote any line. The code is in the competition repository
([`competition/speakllm/`](https://github.com/bvsbharat/halo/tree/work/competition/speakllm)):

- `competition/speakllm/data/spokenwoz.py` builds the speak rows from SpokenWOZ word times and writes all three files.
- `competition/speakllm/data/generate.py` defines the tool, repair, secret and drift rows and the Offline GRPO groups that `spokenwoz.py` adds. Prompts seen in training are dropped from the eval file.
- `competition/speakllm/schema.py` holds the scorer and reward.

```bash
python3 competition/speakllm/data/spokenwoz.py --out-dir data/speakllm --seed 7
```

With seed 7 and SpokenWOZ-Train-Text at revision `d3aad10f2e5a37e7e1e84375f0db368b5872a044`, this
command rebuilds the three files here byte for byte.

## Source and license

Derived from **SpokenWOZ** (Si et al., *SpokenWOZ: A Large-Scale Speech-Text Benchmark for Spoken
Task-Oriented Dialogue Agents*, NeurIPS 2023, https://arxiv.org/abs/2305.13040), through its public text
release [`ssz1111/SpokenWOZ-Train-Text`](https://huggingface.co/datasets/ssz1111/SpokenWOZ-Train-Text)
(`data.json` and `valListFile.json`). SpokenWOZ is licensed CC BY-NC 4.0, and so is this dataset:
non-commercial use only, with attribution to the SpokenWOZ authors.

**No audio** is included or was downloaded. Only the transcripts and word times are used. Hospital and
police dialogues are dropped, and phone, postcode and email slots are skipped.

## Scoring

```bash
python3 competition/speakllm/eval/evaluate.py --gold eval.jsonl --pred preds.jsonl
```

`preds.jsonl` holds `{"id", "completion"}` rows. `task_success` is the fraction of turns that are spoken
and still contain the fact. Without `--pred`, the script scores the gold replies, which score 1.

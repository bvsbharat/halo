# SpeakLLM

Chat models are trained as chat agents. **SpeakLLM** post-trains
[`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
with Halo LoRA SFT into a **voice agent**: it takes a messy speech-to-text
transcript and answers in one short spoken line a person would say, with the
looked-up fact still in it.

| | |
|---|---|
| Track | `ft-mistral` · White Circle [Halo Competition](https://whitecircle.com/halo/competition/terms.md) |
| Metric | `task_success` (spoken reply **and** the fact present) |
| Held-out | 860 turns · seeds 7 / 17 / 27 · temperature 0 |
| Baseline | `0.331395` (same checkpoint + long voice prompt, no fine-tune) |
| SpeakLLM | `0.993023` (LoRA adapter) |
| Hardware | `RTX 6000 PRO` |
| Team lead | `@bvsbharat` |

Speak rows alone moved from 0.331 to 0.998. The single held-out `tool_ok`
case still fails on the adapter (baseline got it). The measured score is
SFT-only; an Offline GRPO recipe is in-tree but not in these numbers.

## What it does

- Hears SpokenWOZ-style STT turns (false starts, fillers, cutoffs) plus a lookup line.
- Speaks one short clause. At most one `um`, only as `um <break time="300ms"/> so` when word times show a real pause.
- Does not invent a fact, claim a failed tool succeeded, or read a code/password aloud.

Full product statement: [`competition/speakllm/README.md`](competition/speakllm/README.md) ·
build contract: [`competition/speakllm/SPEC.md`](competition/speakllm/SPEC.md) ·
one-page submission: [`competition/SUBMISSION.md`](competition/SUBMISSION.md) ·
manifest: [`competition/submission.yaml`](competition/submission.yaml) ·
analysis UI: [`competition/speakllm/writeup/`](competition/speakllm/writeup/).

## Quick start

CPU smoke (gold replies + SpokenWOZ fixture):

```bash
bash competition/speakllm/scripts/smoke_generate.sh data/speakllm-smoke
```

Train LoRA inside the Halo image (1 GPU):

```bash
bash competition/speakllm/scripts/train_sft.sh
```

Score held-out predictions:

```bash
python3 competition/speakllm/eval/evaluate.py \
  --gold data/speakllm/eval.jsonl \
  --pred data/speakllm/preds.jsonl
```

Local writeup preview:

```bash
cd competition/speakllm/writeup && npm install && npm run dev
```

## Repo layout (what landed here)

| Path | Role |
|---|---|
| `competition/speakllm/` | SpeakLLM data builder, schema, recipes, eval, writeup |
| `competition/submission.yaml` | Judged manifest |
| `halo/` | Halo 1.3.0 training toolkit (this checkout starts from Halo's `competition` branch) |
| `AGENTS.md` | Competition rules for coding agents |

This repository is a Halo Competition participant copy. The public hand-in is the
fork [`bvsbharat/halo`](https://github.com/bvsbharat/halo) on branch `work`.
Judges score the code + manifest there; they do not score a PR to `whitecircle/halo`.

## Builds on

- SpokenWOZ (Si et al., NeurIPS 2023), CC BY-NC 4.0: text and word times only; audio unused
- [How to Make Voice Agents Sound Human](https://bvsbharat.com/posts/2026/prompting-voice-agents-realistic-speech): baseline prompt lineage
- PhoneLLM say/do rule only (weights / PhoneBench unused)
- [Halo](https://github.com/whitecircle/halo) and [docs](https://whitecircle.com/halo/docs)

## Limits

No waveform training and no TTS-to-STT round trip yet. SpokenWOZ rows are CC BY-NC 4.0.
Adapter and datasets are not on a public Hugging Face repo until the final publish step.
Partner platforms were unused for this measurement.

## Halo Competition cutoff

Final code must be in the public fork before Dec 13, 2026, 11:59 PM PT
(Dec 14, 7:59 AM UTC). Terms: https://whitecircle.com/halo/competition/terms.md

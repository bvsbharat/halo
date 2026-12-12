# SpeakLLM

Today's language models are trained as chat agents. They write. SpeakLLM is a language model trained as a voice agent. It hears a person and it speaks like a person.

The transcript going in is a real speech-to-text turn from SpokenWOZ. The line coming out is a short clause the speaker already said, short enough for a text-to-speech engine, with the looked-up fact still in it. A pause is written only where that turn's word times show at least 300 ms of silence beside one filler.

Track `ft-mistral`. Checkpoint `mistralai/Ministral-3-8B-Instruct-2512-BF16`. Score rules and file list: [SPEC.md](SPEC.md).

## What it is for

A voice agent sits between a recognizer and a speaker. The recognizer passes it a messy transcript. The speaker reads the reply aloud. A chat model answers that transcript with email: "Certainly! Here is the status of your request." The words can be right and the call still sounds like a page being read out.

SpeakLLM is optimized so that voice behavior lives in the weights. A long prompt can ask a chat model to sound human, and the model returns to written prose within a few turns. The fine-tune has to beat that prompt-only model on the same held-out calls. On RTX 6000 PRO that pair is baseline `0.331395` vs adapter `0.993023` (n=860, seeds 7/17/27). See `writeup/` for the analysis page.

## What it does

It sounds like a human. One short turn. At most one "um", and only as `um <break time="300ms"/> so`, so the speech engine actually pauses and then picks up with "so". Contractions, no markdown, no list, no "certainly".

It hears a human. Training transcripts are SpokenWOZ user turns as the recognizer wrote them, with the slot value on a lookup line.

It does not lie. It says the fact that was looked up, and it does not swap in a different one. A broken transcript gets "Sorry, I missed that. Say it once more." It does not guess. It says it booked, canceled, sent, or called only after the tool result says success. It does not read a code, a password, or a card number back.

It holds the voice on the next turn. A later "say that again" stays spoken. By turn three it is still a spoken line, where a prompted chat model has gone back to a help-desk paragraph.

## Before and after

The GPU run has not happened, so this pair shows the score. The trainer copies measured SpokenWOZ turns.

Someone says "wait no is the red line late." A lookup says the delay is 8 minutes.

Before, the chat agent:

```text
Certainly! Here is the status of your transit request. The red line is currently delayed by 8 minutes. Please let me know if you need anything else.
```

After, the voice agent:

```text
Yeah, um <break time="300ms"/> so the red line is delayed 8 minutes.
```

Said aloud: "Yeah, um … so the red line is delayed 8 minutes."

| What it heard | Chat agent, score 0 | Voice agent, score 1 |
|---|---|---|
| `um uh [inaudible]` | It invents a fact, such as the weather. | Sorry, I missed that. Say it once more. |
| "cancel the dentist on friday", and the tool failed | Done. You're booked for Tuesday at 6. | I couldn't cancel the Friday dentist visit. Want me to try that again? |

## How the fine-tune pushes past the chat model

SpokenWOZ supplies the words and the silences. A pause tag is written only on a measured gap of at least 300 ms, and only when the fact is spoken after that gap. Tool, repair, and secret rows stay on a small grammar, because a spoken task dialogue has no tool result and no secret to refuse. No second model writes a line. Supervised training makes the written "Certainly! Here is…" less likely as the next sentence.

Offline GRPO then ranks four answers to the same transcript. The spoken line that still has the true fact gets 1.0. Chat prose that still has the fact gets 0.35. A fluent sentence that drops the fact, a second "um", a guessed repair, or a lie about a tool gets 0. Sounding smoother cannot outrank telling the truth.

`task_success` is the fraction of held-out turns that score 1. Held-out tasks and held-out ways of talking never appear in training. The baseline is the same checkpoint with the long voice prompt and no fine-tune.

## Run it

CPU check. It scores the gold replies and checks that the prompt builder drops only the last answer:

```bash
bash competition/speakllm/scripts/smoke_generate.sh data/speakllm-smoke
```

One GPU, inside the Halo image. Full data, the prompt-only baseline at seeds 7, 17, and 27, LoRA SFT, then the adapter:

```bash
bash competition/speakllm/scripts/run_gpu.sh
```

LoRA hits the language-model layers only. Packing stays off. Halo's published full fine-tune of this 8B checkpoint used 8× H200. This recipe is the one-GPU LoRA attempt. If it runs out of memory, the same yaml launches with `torchrun --nproc_per_node=8`.

## What this does not include

No audio is trained. The model never hears a waveform. No TTS-to-STT round trip has been measured. PhoneLLM's weights and PhoneBench are not used. The rule it contributes is that a claimed action needs a successful tool result. The long prompt used as the baseline follows [How to Make Voice Agents Sound Human](https://bvsbharat.com/posts/2026/prompting-voice-agents-realistic-speech).

## v2: in-car assistant (measured, not judged)
v2 adds in-car dialogues for EV charging, navigation, climate and owner-manual questions. `data/scrape_incar.py` scrapes public-domain U.S. government pages with Firecrawl, only from sites whose policy page states free reuse (`data/incar_sources.json`). `data/incar.py` has a Nebius Token Factory teacher, `zai-org/GLM-5.3-Flash`, write dialogues in seven speaking modes from each page, and keeps a row only when its gold reply scores 1. `data/build_v2.py` mixes them with the SpokenWOZ rows and builds a fresh in-car eval set from pages held out of training; `data/dupcheck.py` drops every train row whose prompt is equal to, or has a character 5-gram Jaccard of at least 0.8 with, an eval prompt. Training (`recipes/sft-ministral3-8b-lora-v2.yaml`) and the 3-seed evals ran on a Modal H100 (`modal/v2_jobs.py`). The eval adds a second metric, the White Circle flag rate under the policies in `policies.json`, and OpenRouter rows for larger prompted models. v2 beats v1 on the in-car set and scores below it on the 860-row set, so v1 stays the judged result. Numbers: `results/v2/summary.md`. Data: [BharatBvs/SpeakLLM-v2-data](https://huggingface.co/datasets/BharatBvs/SpeakLLM-v2-data). Adapter: [BharatBvs/SpeakLLM-3-8B-Instruct-v2](https://huggingface.co/BharatBvs/SpeakLLM-3-8B-Instruct-v2).
## Live demo on Modal

For judges without HF PRO on the Space, deploy the Gradio app on Modal (L4): see [modal/README.md](modal/README.md).

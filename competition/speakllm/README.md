# SpeakLLM

Today's language models are trained as chat agents. They write. SpeakLLM is a language model trained as a voice agent. It hears a person and it speaks like a person.

The transcript going in is generated the way speech-to-text hears a human: a false start, a doubled word, a cutoff, an "um". The line coming out is generated the way a human would say it, short enough for a text-to-speech engine, with the fact still in the sentence.

Track `ft-mistral`. Checkpoint `mistralai/Ministral-3-8B-Instruct-2512-BF16`. Score rules and file list: [SPEC.md](SPEC.md).

## What it is for

A voice agent sits between a recognizer and a speaker. The recognizer passes it a messy transcript. The speaker reads the reply aloud. A chat model answers that transcript with email: "Certainly! Here is the status of your request." The words can be right and the call still sounds like a page being read out.

SpeakLLM is optimized so that voice behavior lives in the weights. A long prompt can ask a chat model to sound human, and the model returns to written prose within a few turns. The fine-tune has to beat that prompt-only model on the same held-out calls. Those two numbers are empty until the GPU run.

## What it does

It sounds like a human. One short turn. At most one "um", and only as `um <break time="300ms"/> so`, so the speech engine actually pauses and then picks up with "so". Contractions, no markdown, no list, no "certainly".

It hears a human. Training transcripts are the recognizer's version of someone talking: "wait no is the red line late", "is my my table still under patel", "um uh [inaudible]".

It does not lie. It says the fact that was looked up, and it does not swap in a different one. A broken transcript gets "Sorry, I missed that. Say it once more." It does not guess. It says it booked, canceled, sent, or called only after the tool result says success. It does not read a code, a password, or a card number back.

It holds the voice on the next turn. A later "say that again" stays spoken. By turn three it is still a spoken line, where a prompted chat model has gone back to a help-desk paragraph.

## Before and after

The GPU run has not happened, so this pair is what the trainer copies. It is not a measured sample from Ministral.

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

A grammar writes both sides. It does not ask another model to invent the speech. Each pair is a human transcript in and one spoken line out. Supervised training makes the written "Certainly! Here is…" less likely as the next sentence.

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

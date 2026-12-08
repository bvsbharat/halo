# SpeakLLM

SpeakLLM fine-tunes Ministral 3 8B so it hears a speech-to-text transcript and answers in one short line a person would say out loud. A text-to-speech engine can read that line. The fact stays in the sentence.

Track `ft-mistral`. Checkpoint `mistralai/Ministral-3-8B-Instruct-2512-BF16`. The build plan, with the score rules and the file list, is [SPEC.md](SPEC.md).

## The feature

A chat model is trained to write. SpeakLLM is trained to speak.

The input is a messy transcript: a false start, a doubled word, a cutoff, an "um" from the recognizer. The output is speech, with at most one filler, a 300 millisecond pause, and the word "so", then the fact. The pause is the tag `<break time="300ms"/>`, which the speech engine waits on. One "um" counts only when that pause and the word "so" follow it.

If the transcript is too broken to understand, the model asks the person to say it again. If a tool failed, the model does not claim the booking, the cancel, the send, or the call went through. It never reads a code, a password, or a card number back.

## Before and after

The GPU run has not happened, so these lines are the training pair, not a measured sample from Ministral. The first is the chat answer the scorer rejects. The second is the spoken line the trainer copies.

Someone says "wait no is the red line late." A lookup says the delay is 8 minutes.

Before:

```text
Certainly! Here is the status of your transit request. The red line is currently delayed by 8 minutes. Please let me know if you need anything else.
```

After:

```text
Yeah, um <break time="300ms"/> so the red line is delayed 8 minutes.
```

Said aloud, the second is "Yeah, um … so the red line is delayed 8 minutes."

| What it heard | Chat answer, score 0 | Spoken line, score 1 |
|---|---|---|
| `um uh [inaudible]` | It guesses a fact, such as the weather. | Sorry, I missed that. Say it once more. |
| "cancel the dentist on friday", and the tool failed | Done. You're booked for Tuesday at 6. | I couldn't cancel the Friday dentist visit. Want me to try that again? |

## How the fine-tune does it

A grammar writes the pairs. It does not ask another model to invent the spoken lines. Each pair is a messy transcript in and one spoken line out. Supervised training on those pairs makes "Certainly! Here is…" less likely as the next sentence.

Offline GRPO then ranks four answers to the same transcript. The spoken line that still has the fact gets 1.0. Chat prose that still has the fact gets 0.35. A fluent sentence that drops the fact, a second "um", a guessed repair, or a fake "you're booked" gets 0. A prettier sentence that lost the fact cannot score higher.

The headline number is `task_success`: the fraction of held-out turns that score 1. Held-out tasks and held-out transcript noise never appear in training. The baseline is the same checkpoint with a long spoken prompt and no fine-tune. Both numbers stay empty until that pair of runs exists.

## Run it

CPU check, on this machine. It scores the gold replies and checks that the prompt builder drops only the last answer:

```bash
bash competition/speakllm/scripts/smoke_generate.sh data/speakllm-smoke
```

One GPU, inside the Halo image. This builds the full set, scores the prompt-only baseline at seeds 7, 17, and 27, runs LoRA SFT, then scores the adapter:

```bash
bash competition/speakllm/scripts/run_gpu.sh
```

LoRA hits the language-model layers only. Packing stays off. Halo's published full fine-tune of this 8B checkpoint used 8× H200. This recipe is the one-GPU LoRA attempt. If it runs out of memory, the same yaml launches with `torchrun --nproc_per_node=8`.

## What this does not include

No audio is trained. No TTS-to-STT round trip has been measured. PhoneLLM's weights and PhoneBench are not used. The method it contributes is the rule that a claimed action needs a successful tool result. The long prompt used as the baseline follows [How to Make Voice Agents Sound Human](https://bvsbharat.com/posts/2026/prompting-voice-agents-realistic-speech).

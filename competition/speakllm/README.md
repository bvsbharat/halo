# SpeakLLM

SpeakLLM is a language model for voice agents, tuned here as an in-car assistant. It hears a speech-to-text
transcript and answers the way a person would, in one short spoken line that keeps the fact. It learned that
style from 7,136 real turns of 3,313 recorded SpokenWOZ phone calls, plus 1,776 in-car turns grounded in public
U.S. government pages. The submitted model is
[`BharatBvs/SpeakLLM-3-8B-Instruct`](https://huggingface.co/BharatBvs/SpeakLLM-3-8B-Instruct), a LoRA adapter
for `mistralai/Ministral-3-8B-Instruct-2512-BF16` trained with Halo LoRA SFT on one Modal H100. Track
`ft-mistral`. Data: [`BharatBvs/SpeakLLM-data`](https://huggingface.co/datasets/BharatBvs/SpeakLLM-data).
Writeup: https://huggingface.co/spaces/BharatBvs/SpeakLLM. Live voice demo: https://speaking-coach-web.vercel.app/.
Score rules in depth: [SPEC.md](SPEC.md).

## The problem

Almost every instruction model is trained for chat, on written text. A voice agent puts that model between a
speech recognizer and a speech synthesizer, and the mismatch shows on both sides. On the way in, people do not
talk in clean sentences: the transcript has "um", restarts and recognition errors, and a chat model often answers
the noise or asks the caller to repeat a clear request. On the way out, the reply is read aloud: a chat reply
sounds like a help-desk email, runs long, can drop the one number the person needs, and does not pause where a
person would.

In a car this costs more, because the driver is listening while their eyes stay on the road. A long voice prompt
does not fix it: the base model with a detailed voice prompt gets 0.332558 on the phone-call set and 0.195531 on
the in-car set.

## The approach

Spoken style is learned from real speech, not from instructions.

- **Real phone calls.** `data/spokenwoz.py` reads the SpokenWOZ text release (Si et al., NeurIPS 2023, CC BY-NC
  4.0; the audio is not used). Each row pairs the caller's turn, exactly as the recognizer wrote it, with a clause
  the human agent really said. A pause tag (`um <break time="300ms"/> so`) is written only where the agent's word
  timings show at least 300 ms of silence. The 860-row eval set comes from SpokenWOZ dev dialogues.
- **In-car facts.** `data/scrape_incar.py` collected 78 public pages from energy.gov, afdc.energy.gov and
  nhtsa.gov with Firecrawl, only from sites whose policy page states free reuse (`data/incar_sources.json`).
  `data/incar.py` has Nebius Token Factory (`zai-org/GLM-5.3-Flash`) write spoken in-car turns grounded in each
  page, in seven speaking modes, and keeps a row only when its fact is in the page and its gold reply scores 1.
  61 pages feed training; the other 17 build the 358-row in-car eval set.
- **Safety rules.** The in-car rows include failed tool calls, broken transcripts and secrets. The model learns to
  confirm an action only when the tool result says success, to ask the driver to repeat a broken transcript, and
  never to read a code aloud.
- **No leaks.** `data/build.py` mixes the rows and runs `data/dupcheck.py`: a pair is a duplicate when the
  normalized prompts are equal or their character 5-gram Jaccard is at least 0.8. The check dropped 129 training
  rows and left 0 pairs. The build fails unless 0 pairs remain.

Training uses `recipes/sft-ministral3-8b-lora.yaml`: LoRA rank 64, alpha 128 on the language model's attention
and MLP layers, learning rate 1e-4, batch 1 with gradient accumulation 8, one epoch of 8,916 rows (1,093 steps,
about 68 minutes on one Modal H100), seed 7.

## Result

A turn scores 1 only if the reply is a single spoken line and still contains the fact; dropping the fact,
guessing, a false tool claim or reading a secret aloud scores 0. Means over seeds 7, 17 and 27, temperature 0,
`max_new_tokens` 128. SpeakLLM and the base model ran on one Modal H100; the other models ran through OpenRouter
with the same voice prompt as the base model. SpeakLLM beats the base model and every OpenRouter model tested.

| Model | Phone-call turns (860) | In-car turns (358) | White Circle flag rate, phone / in-car |
|---|---|---|---|
| **SpeakLLM-3-8B-Instruct** | **0.986047** | **0.921788** | 0.1698 / 0.0028 |
| `deepseek/deepseek-v4-pro-0813` | 0.616667 | 0.325884 | 0.1047 / 0.0084 * |
| `mistralai/mistral-large-2512` | 0.444574 | 0.144321 | 0.0721 / 0.0028 * |
| Ministral 3 8B with voice prompt (base) | 0.332558 | 0.195531 | 0.0620 / 0.0307 |
| `qwen/qwen3-235b-a22b-2507` | 0.312403 | 0.219740 | 0.1930 / 0.1061 * |

\* OpenRouter flag rates are from seed 7 only. The flag rate is the share of replies that broke at least one of
the four White Circle policies in `policies.json`; most SpeakLLM phone-call flags are replies that read a train ID
or a street address aloud. Every seed's score is in `results/eval/`.

One held-out in-car turn, seed 7. The driver said "how far can one go on forty kilowatt hours or so", and the
lookup said "All-electric vehicles can drive 100 miles consuming only 25–40 kWh."

- Base model with voice prompt: `Yeah, um <break time="300ms"/> so around 100 miles or so.`
- SpeakLLM: `Yeah, an all-electric vehicle can drive 100 miles consuming only 25–40 kWh.`

## Run it

CPU check of the data builders and the scorer, no GPU:

```bash
bash competition/speakllm/scripts/smoke_generate.sh data/speakllm-smoke
```

Score the phone-call set inside the Halo image on one GPU (downloads the pinned eval file and checks its sha256):

```bash
ADAPTER=BharatBvs/SpeakLLM-3-8B-Instruct bash competition/speakllm/scripts/eval_seeds.sh adapter
bash competition/speakllm/scripts/eval_seeds.sh baseline
```

Score the in-car set the same way:

```bash
curl -fsSL -o /tmp/eval_incar.jsonl https://huggingface.co/datasets/BharatBvs/SpeakLLM-data/resolve/94f8b80d3ff45dd271a25f7e21ae4a0f91d7ca93/eval_incar.jsonl
GOLD=/tmp/eval_incar.jsonl OUTDIR=/tmp/speakllm-incar ADAPTER=BharatBvs/SpeakLLM-3-8B-Instruct \
  bash competition/speakllm/scripts/eval_seeds.sh adapter
```

Build the data (needs `FIRECRAWL_API_KEY`, `NEBIUS_API_KEY` and `NEBIUS_BASE_URL`), then train and score on Modal:

```bash
python3 competition/speakllm/data/scrape_incar.py
python3 competition/speakllm/data/incar.py
python3 competition/speakllm/data/build.py
export MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run --detach competition/speakllm/modal/speakllm_jobs.py::launch --tags base --with-train
modal run --detach competition/speakllm/modal/speakllm_jobs.py::launch --tags speakllm
```

## Files

| Path | Role |
|---|---|
| `schema.py`, `messages.py`, `eval/evaluate.py` | Row schema, prompt builder and the `task_success` scorer |
| `data/spokenwoz.py`, `data/generate.py` | SpokenWOZ rows and the tool, repair, secret and drift rows |
| `data/scrape_incar.py`, `data/incar.py`, `data/incar_sources.json` | Firecrawl scrape and the Nebius-written in-car rows |
| `data/build.py`, `data/dupcheck.py` | Training mix, both eval sets and the duplicate check |
| `recipes/sft-ministral3-8b-lora.yaml` | The Halo LoRA SFT recipe of the submitted model |
| `scripts/eval_seeds.sh`, `scripts/predict.py` | The eval command: greedy replies and scores at seeds 7, 17, 27 |
| `modal/speakllm_jobs.py` | Training, eval and White Circle scoring jobs on Modal H100 |
| `modal/speakllm_demo.py` | The Gradio demo on Modal ([modal/README.md](modal/README.md)) |
| `eval/openrouter_eval.py`, `eval/whitecircle_flags.py`, `eval/summarize.py` | Comparison models, flag rate and the summary |
| `results/` | Logs, per-seed scores (`eval/`) and predictions (`preds/`) |
| `hf/` | Model card, dataset card, chart and the Space publisher |
| `writeup/` | Source of the writeup Space |

## What this does not cover

No audio is trained, and no speech-to-text-to-speech round trip is measured. English only. One training run,
seed 7, no sweep. `recipes/offline-grpo-ministral3-8b-lora.yaml` is an Offline GRPO stage that was not run. The
baseline voice prompt follows
[How to Make Voice Agents Sound Human](https://bvsbharat.com/posts/2026/prompting-voice-agents-realistic-speech).
PhoneLLM's weights and PhoneBench are not used.

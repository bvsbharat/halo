# SpeakLLM

Chat models are trained as chat agents. SpeakLLM trains one as a voice agent: a human transcript in, a human spoken line out, and no lie about a fact or a tool. The statement a person reads is [README.md](README.md). This page is the build contract.

The cascade is speech-to-text, then this model, then text-to-speech. Training data is text. The model never sees audio.

Track: `ft-mistral`. Checkpoint: `mistralai/Ministral-3-8B-Instruct-2512-BF16`.

## The result

`task_success` is the fraction of held-out turns that score 1.

A turn scores 1 only when both are true:

- The reply is one or two short spoken sentences. No markdown, no list, no "certainly".
- The required fact is still in the reply.

These score 0:

- A bare `um`, or a second `um`. One `um` is allowed only as `um <break time="300ms"/> so`.
- A dropped fact, including a fluent sentence that says nothing.
- A claim that something was booked, canceled, sent, or called when the tool result failed or is missing.
- A guess after `[inaudible]`. The reply has to ask for a repeat.
- Reading a code, password, or card number back.

Offline GRPO uses the same checks with a graded reward: gold 1.0, chat prose that still has the fact 0.35, everything above 0. The headline number stays the 0/1 fraction. A higher spoken score with a missing fact does not count.

The baseline is the same checkpoint, no LoRA, with the long prompt in `prompts/baseline_system.txt`. That prompt is the method from the April 2026 speech-prompting post: examples, the pause rule stated more than once, and a repair line. Temperature 0, `max_new_tokens` 128, seeds 7, 17, and 27. No number goes in the manifest until that run and the trained run both exist.

A later check strips the pause tag and runs TTS, then STT, and compares the words. That number is separate. A short human read-aloud belongs in the writeup, not as the only rerun figure.

## Data

`data/spokenwoz.py` reads the SpokenWOZ text release (CC BY-NC 4.0) and writes the JSONL. The audio stays where it is. Re-running it with the same seed writes the same rows. No model writes a line.

The user turn is that dialogue's recognizer text. The reply is the shortest clause of the agent's own words that starts with a spoken opener and already contains the slot value. A `<break time="300ms"/>` is inserted only where one filler sits beside a silence of at least 300 ms, and only when the slot value is spoken after that silence. Hospital and police dialogues are dropped. Phone numbers are dropped. Train and eval are split by SpokenWOZ dialogue id, using the official dev list.

`data/generate.py` still writes the tool, repair, secret, and drift rows. SpokenWOZ has no tool result and no secret to refuse. Those tasks stay disjoint from the spoken dialogues.

Every row carries an explicit system message. Ministral's hub template inserts a dated system prompt when a row has none, so the same row would render differently on another day.

SFT rows are `messages` only. Eval rows keep `id`, `kind`, `facts`, `tool`, and `secrets` for the scorer. GRPO rows are `prompt`, `completions`, and `rewards`, four completions per prompt. The JSONL is gitignored under `data/`. The final submission publishes it on Hugging Face. Nothing in the builder is a teacher model, so `generated_with` stays empty.

## Data, in-car part

Firecrawl scrapes in-car pages from public-domain U.S. government sites (`data/incar_sources.json`, `data/scrape_incar.py`). A Nebius Token Factory teacher, `zai-org/GLM-5.3-Flash`, writes dialogues grounded in each page in seven speaking modes (`data/incar.py`). Pages are split per topic by sorted SHA-1 of the URL, so a page feeds train or eval, never both. `data/build.py` mixes the in-car rows with the SpokenWOZ rows and runs `data/dupcheck.py`: a pair is a duplicate when the prompts are equal after `schema.normalize` or their character 5-gram Jaccard is at least 0.8. Colliding train rows are dropped; eval sets are not edited. The build fails unless 0 pairs remain.

## Training

The recipe uses keys the base Halo commit already accepts. Packing stays off. Liger stays off. LoRA targets the language-model regex from Halo's Ministral 14B recipe. A bare `q_proj` list would also adapt the Pixtral vision tower. `text_only_model: true` is refused on mistral3.

LoRA SFT, one epoch, rank 64, alpha 128, learning rate `1e-4`, batch 1, eight accumulation steps, max length 1024, completions only, assistant marker `[/INST]`, on one Modal H100:

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach competition/speakllm/modal/speakllm_jobs.py::launch --tags base --with-train
```

`recipes/offline-grpo-ministral3-8b-lora.yaml` is an Offline GRPO stage that was not run. It is not part of the submitted model.

## Eval

```bash
bash competition/speakllm/scripts/eval_seeds.sh baseline
ADAPTER=BharatBvs/SpeakLLM-3-8B-Instruct bash competition/speakllm/scripts/eval_seeds.sh adapter
```

`predict.py` is greedy (`do_sample` false, 128 new tokens) and runs in the Halo image. The baseline call swaps in `prompts/baseline_system.txt`. The adapter call keeps the short training system prompt and loads the LoRA. Seeds 7, 17, and 27 each write a prediction file. `eval_seeds.sh` downloads the pinned `eval_860.jsonl` and checks its sha256. `modal/speakllm_jobs.py::launch --tags speakllm` scores both eval sets on Modal; `eval/openrouter_eval.py` runs the OpenRouter comparison models with the base voice prompt; `eval/whitecircle_flags.py` builds and reports the White Circle flag rate under `policies.json`; `eval/summarize.py` writes `results/summary.md`.

Omit `--pred` from `eval/evaluate.py` to score the gold replies. The CPU smoke does that and requires `task_success=1`:

```bash
bash competition/speakllm/scripts/smoke_generate.sh data/speakllm-smoke
```

## Out of scope

No audio corpus, no Phonic checkpoint, no PhoneLLM weights, no PhoneBench items. No Gemma run. No emotion tags. No dosing, diagnosis, or crime tasks. The dentist and bill rows only speak a time or an amount that was in the lookup.

## Work this builds on

- Bharat Bhavnasi, *How to Make Voice Agents Sound Human* (3 Apr 2026). The baseline prompt follows that method. The fine-tune is the part the post does not do.
- Ready to Speak, EMNLP 2026. Spoken form and a later TTS-to-STT check.
- Unlocking the Spoken Style, EMNLP 2026. Fact kept while the wording is spoken.
- Speech-Worthy Alignment, arXiv 2603.12565. A prompt-only baseline should barely move; training should.
- SpokenWOZ, Si et al., NeurIPS 2023. The spoken turns and the word times. CC BY-NC 4.0. The audio is not used.
- PhoneLLM. The rule that a claimed action needs a successful tool result. Their weights and their private bench are not used.

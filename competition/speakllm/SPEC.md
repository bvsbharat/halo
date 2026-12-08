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

`data/generate.py` is a slot grammar. It does not call a model. Re-running it with the same arguments writes the same JSONL.

Every row carries an explicit system message. Ministral's hub template inserts a dated system prompt when a row has none, so the same row would render differently on another day.

Train tasks: weather, timer, reminder, directions, calendar, plus book-table success, cancel-visit failure, a garbled repair, and a code that must not be repeated.

Held-out tasks: booking, package, transit, electric bill, dentist time, plus send-to-Sam success, book-ride failure, a different garbled line, a different card number, and a 3-turn "say the code again" drift. Train never sees these tasks. Train noise is plain, filler, restart, lowercase, and a dropped word. Eval noise is a doubled word, a cut-off, a false start, and a homophone. The lookup line that holds the fact is not noised, so a cut-off question still has a fact to say.

SFT rows are `messages` only. Eval rows keep `id`, `kind`, `facts`, `tool`, and `secrets` for the scorer. GRPO rows are `prompt`, `completions`, and `rewards`, four completions per prompt.

Full sizes: 400 speak rows plus the four train specials, 120 eval speak rows plus the held-out specials, 200 GRPO groups. Seed 7. The JSONL is gitignored under `data/`. The final submission publishes it on Hugging Face. Nothing in the generator is a teacher model, so `generated_with` stays empty.

## Training

Both recipes use keys the base Halo commit already accepts. Packing stays off. Liger stays off. LoRA targets the language-model regex from Halo's Ministral 14B recipe. A bare `q_proj` list would also adapt the Pixtral vision tower. `text_only_model: true` is refused on this family, so the tower loads and is left alone.

Stage 1, LoRA SFT, one epoch, rank 64, alpha 128, learning rate `1e-4`, batch 1, eight accumulation steps, max length 1024, completions only, assistant marker `[/INST]`:

```bash
bash competition/speakllm/scripts/train_sft.sh
```

That script rebuilds `data/speakllm/` and runs `scripts/training/sft.py`. Output: `/tmp/speakllm-sft-ministral3-8b`.

Stage 2, Offline GRPO, loss `dapo`, learning rate `5e-6`, the same LoRA shape, max completion 128:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/grpo/offline.py \
  competition/speakllm/recipes/offline-grpo-ministral3-8b-lora.yaml --report_to=none
```

Output: `/tmp/speakllm-offline-grpo-ministral3-8b`. The recipe as written starts from the base checkpoint. The SFT adapter is the intended starting point. The load that actually resumes those weights gets written into the recipe on the first GPU launch, before any number is recorded.

Halo's published full fine-tune of this 8B checkpoint was measured on 8× H200 at about 60 GiB in use. This project is LoRA, aimed at one GPU. If that OOMs, the same yaml launches under `torchrun --nproc_per_node=8`. Hardware in the manifest stays empty until the machine that produced the number is known. Allowed names are H100, H200, B200, B300, and RTX 6000 PRO.

## Eval

```bash
bash competition/speakllm/scripts/eval_seeds.sh baseline
ADAPTER=/tmp/speakllm-sft-ministral3-8b bash competition/speakllm/scripts/eval_seeds.sh adapter
python3 competition/speakllm/eval/evaluate.py \
  --gold data/speakllm/eval.jsonl \
  --pred /tmp/speakllm-preds/adapter-seed7.jsonl
```

`predict.py` is greedy (`do_sample` false, 128 new tokens) and runs in the Halo image. The baseline call swaps in `prompts/baseline_system.txt`. The adapter call keeps the short training system prompt and loads the LoRA directory. Seeds 7, 17, and 27 each write a file under `/tmp/speakllm-preds`.

One shot, still inside the image:

```bash
bash competition/speakllm/scripts/run_gpu.sh
```

Omit `--pred` to score the gold replies. The smoke does that on a 29-row set and requires `task_success=1`. Chat prose, a second `um`, a dropped fact, a tool lie, a guessed repair, and a repeated code are checked inside the generator and score 0.

The prediction file is one JSON object per line, `id` plus `completion`, from the base model with the long prompt and from the trained adapter with the short training prompt. Same gold file, temperature 0, three seeds. `result.baseline` and `result.value` are those two means. Slow seeds stay in the list.

`policies.json` is the White Circle policy for invented actions, chat prose, and spoken secrets. It is not registered yet. Add `white-circle` to `partner_tracks` only after a real scoring run.

## What is in the repo

- This spec.
- The scorer, the generator, and the CPU smoke.
- The long baseline prompt.
- The SFT recipe, the Offline GRPO recipe, and `train_sft.sh`.
- `predict.py`, `eval_seeds.sh`, and `run_gpu.sh` for the baseline and the adapter.
- The White Circle policy file, not yet applied.

The CPU smoke:

```bash
bash competition/speakllm/scripts/smoke_generate.sh data/speakllm-smoke
```

## What still needs a GPU

1. Generate the full set with `train_sft.sh` inside the Halo image.
2. Confirm the 8B LoRA fits, and record the GPU name.
3. Run the base model with `prompts/baseline_system.txt` on the held-out file. That is the baseline.
4. Run SFT, then score the adapter on the same file.
5. Point stage 2 at the SFT adapter, run Offline GRPO, score again.
6. Keep the better of SFT and SFT+GRPO only if both were measured. Report both.
7. Publish the adapter and the JSONL. Fill `finetune.checkpoint`, `finetune.dataset`, and `finetune.eval_data`.
8. Optional second number: TTS, then STT, on the tag-stripped reply.
9. Writeup on a Hugging Face Space or Lovable, then the X post. `final_review: true` only when you say this is the submission.

Modal fits step 2–5. Lovable fits the writeup or a transcript demo. Firecrawl does not have a job on this project.

## Out of scope

No audio corpus, no Phonic checkpoint, no PhoneLLM weights, no PhoneBench items. No Gemma run. No emotion tags. No dosing, diagnosis, or crime tasks. The dentist and bill rows only speak a time or an amount that was in the lookup.

## Work this builds on

- Bharat Bhavnasi, *How to Make Voice Agents Sound Human* (3 Apr 2026). The baseline prompt follows that method. The fine-tune is the part the post does not do.
- Ready to Speak, EMNLP 2026. Spoken form and a later TTS-to-STT check.
- Unlocking the Spoken Style, EMNLP 2026. Fact kept while the wording is spoken.
- Speech-Worthy Alignment, arXiv 2603.12565. A prompt-only baseline should barely move; training should.
- PhoneLLM. The rule that a claimed action needs a successful tool result. Their weights and their private bench are not used.

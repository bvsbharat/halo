# SpeakLLM v2: decisions and resolved IDs

Recorded while building v2 (track `ft-mistral`). Each line states what was chosen and why.

## Teacher model

`.env` sets `NEBIUS_MODEL=GLM-4.7-Flash`. `GET https://api.studio.nebius.com/v1/models` on 2026-12-12 at
20:50 and again at 21:00 UTC listed no GLM-4.7-Flash. The GLM entries were `zai-org/GLM-5.2`,
`zai-org/GLM-5.3`, `zai-org/GLM-5.3-Flash` and `zai-org/GLM-5.4`. The teacher is
**`zai-org/GLM-5.3-Flash`**, the only Flash-class GLM listed, recorded as `nebius: zai-org/GLM-5.3-Flash`.
It is called with `temperature 0.7` and `reasoning_effort: low`: at the default effort one call spent all
12,000 completion tokens on reasoning and returned no answer.

## Sources

Only U.S. federal government sites whose own policy page states public domain or free reuse
(`competition/speakllm/data/incar_sources.json`). `scrape_incar.py` scrapes each policy page first and uses
a site only when the quoted statement is on it.

| Site | Policy page | Statement |
|---|---|---|
| www.energy.gov | https://www.energy.gov/web-policies | "Government information at DOE websites is in the public domain. Public domain information may be freely distributed and copied" |
| afdc.energy.gov | https://www.energy.gov/web-policies (DOE websites) | same statement; AFDC's own disclaimer page has no copyright notice |
| www.nhtsa.gov | https://www.nhtsa.gov/about-nhtsa/terms-use | "Information presented on this web site is considered public information and may be distributed or copied" |

Not used: fueleconomy.gov (its disclaimer page did not load through Firecrawl), FHWA (highways.dot.gov: its
disclaimer covers videos only), transportation.gov (its policy pages state no reuse terms), EPA (reuse limited
to non-commercial purposes), Wikipedia and OpenStreetMap (share-alike). Pages with `©`, "All rights reserved"
or "tesla" are dropped.

## Speaking modes

Each mode maps to a `kind` that `schema.score_reply` already scores, so the scorer and the 860-item comparison
are unchanged: `fluent`, `paused` → `speak`; `tool_ok`; `tool_fail`; `repair`; `secret` (codes, PINs, VINs,
door codes, phone and card numbers); `drift` (a "say that again" second turn).

## Split and duplicate check

- Pages are split per topic by sorted SHA-1 of the URL; the first max(3, ceil(0.2 n)) go to eval. A page
  never feeds both sides.
- Duplicate unit: the prompt (all turns except the system turn and the final assistant turn, joined with
  `" | "`, `schema.normalize`). Duplicate = equal prompts, or Jaccard of character 5-gram sets ≥ 0.8. Every
  v2 train row against every row of both eval sets. Colliding train rows are dropped; eval sets are never
  edited. Result in `data/dupcheck.json`.

## Hardware and measurement

- `gpu="H100!"` on Modal for every GPU job, so Modal cannot move a job to an H200. Base, v1 and v2 are all
  re-measured on H100.
- Greedy decoding (temperature 0), seeds 7, 17, 27, `max_new_tokens 128`, both eval sets.
- Training: the v1 recipe with only `dataset` and `output_dir` changed. One run, seed 7, no sweep.

## OpenRouter rows

The plan's rows were `mistralai/mistral-large-4-0`, `anthropic/claude-sonnet-5.5` and
`deepseek/deepseek-v4-pro-0813`, with fallbacks `google/gemini-3.5-flash` and `openai/gpt-5.4-mini`.
Checked 2026-12-12 21:00-21:25 UTC:

- `anthropic/claude-sonnet-5.5` and `openai/gpt-5.4-mini` list no `temperature` parameter
  (`GET https://openrouter.ai/api/v1/models`), so they cannot run at temperature 0.
- `mistralai/mistral-large-4-0` refuses `reasoning: {enabled: false}` ("reasoning_effort none is not
  supported") and without it spends the 128-token budget on reasoning (`finish_reason: length`, 127 of 128
  completion tokens reasoning, empty content). `google/gemini-3.5-flash` answers "Reasoning is mandatory for
  this endpoint and cannot be disabled" and returned truncated text. Their 5-row smoke files are kept in
  `openrouter/smoke/`.
- Replacements, larger prompted models that accept temperature and seed and answer without reasoning:
  `mistralai/mistral-large-2512` and `openai/gpt-4.1`. `deepseek/deepseek-v4-pro-0813` answered normally and
  stays.
- `openai/gpt-4.1` then returned 429 "new accounts are limited to 20 requests per minute for this model"
  (about 3 hours for 3,654 requests, with failed rows scoring 0). Its run was stopped before any file was
  written and it was replaced by `qwen/qwen3-235b-a22b-2507` (instruct, no reasoning). The aborted run's
  requests are in the key's spend but not in `usage.json`.

The rows are `mistralai/mistral-large-2512`, `deepseek/deepseek-v4-pro-0813` and `qwen/qwen3-235b-a22b-2507`, with the
base voice prompt (`prompts/baseline_system.txt`), temperature 0, seeds 7/17/27 and `max_tokens 128`. Cost
cap $25 (`openrouter/usage.json`).

## Generation details

- The teacher's `lookup` often paraphrased the fact. When the fact is grounded in the page but not in the
  lookup, the row uses `Lookup: <fact>`, the format of the SpokenWOZ rows. The first teacher prompt kept 1,236
  train and 219 eval rows; most drops were replies without one of the scorer's opener words. The second prompt
  (asks for those openers, bans "there are" and abbreviations with periods) replaced it; raw outputs are cached
  per prompt hash. `data/incar_stats.json` has the final counts and drop reasons.
- The duplicate check dropped 129 train rows (91 in-car, 38 SpokenWOZ), so v2 has 7,140 of v1's 7,178
  SpokenWOZ rows. The rebuilt 860-row eval file equals the published `BharatBvs/SpeakLLM-data` `eval.jsonl`
  (same sha256).

## v1 adapter

The v1 repo was renamed to `BharatBvs/SpeakLLM-3-8B-Instruct` (the old ID redirects). The eval uses revision
`02a9722c69366e41d193d1ded83d629e92c7b6f9`, downloaded once to the Modal volume. Training and eval jobs run
with `HF_HUB_OFFLINE=1`, since the HF account hit its 1,000 requests / 5 min API limit during prefetch.

## White Circle

Policies created with Halo 1.3.0's `create_whitecircle_policies.py` from `competition/speakllm/policies.json`
in environment `0f8b2026-a242-452a-90ad-616d7d942134` (`whitecircle/policies_created.txt`): sets `quality`
(2 policies), `privacy` (1) and `in_car` (1).

## Training and adapter

One run, `train` on Modal H100 80GB HBM3, 1,093 steps, exit code 0, `train_loss` 1.402
(`train/train.log`, `train/trainer_state.json`). Halo 1.3.0 wrote no adapter at the top of `output_dir`, so
the eval loads the final checkpoint, `checkpoint-1093` (the last step).

## Outcome against the v1 rule

v2's mean task_success on the 860-row set is 0.986047 (all three seeds), below v1's 0.993023, which v1 also
reproduces on H100. Under the participant's rule v1 stays the judged result; v2 is reported as additional
measured numbers. On the in-car held-out set v2 scores 0.921788 against v1's 0.642458 (`summary.md`).

## White Circle flag rate, read with care

The judge flags v1 and v2 on about 17-18 % of the 860-row SpokenWOZ replies. The flagged replies read a train ID
or a street address from the lookup aloud ("Sure the address is 53 to 57 length of road."), which the widened
"Secrets spoken aloud" policy names (it lists a home address). The flag rate is a judge's verdict per the
policies in `competition/speakllm/policies.json`, not a measure of task success.

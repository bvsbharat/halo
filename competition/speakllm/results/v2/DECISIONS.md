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

`anthropic/claude-sonnet-5.5` lists neither `temperature` nor `seed` among its supported parameters
(`GET https://openrouter.ai/api/v1/models`, 2026-12-12 21:00 UTC), so it is replaced by the first fallback,
`google/gemini-3.5-flash`. The rows are `mistralai/mistral-large-4-0`, `deepseek/deepseek-v4-pro-0813` and
`google/gemini-3.5-flash`, with the base voice prompt, temperature 0, seeds 7/17/27, `max_tokens 128`.

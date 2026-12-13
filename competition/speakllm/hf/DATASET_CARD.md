---
language:
  - en
license: cc-by-nc-4.0
pretty_name: SpeakLLM data (SpokenWOZ plus in-car spoken dialogues)
tags:
  - speakllm
  - voice-agent
  - in-car-assistant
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
  - config_name: eval_860
    data_files:
      - split: test
        path: eval_860.jsonl
  - config_name: eval_incar
    data_files:
      - split: test
        path: eval_incar.jsonl
---
# SpeakLLM data

Training data and two held-out eval sets for **SpeakLLM**, made for the **White Circle Halo Competition**.
The adapter
[`BharatBvs/SpeakLLM-3-8B-Instruct`](https://huggingface.co/BharatBvs/SpeakLLM-3-8B-Instruct)
was trained on `train_sft.jsonl` with [Halo](https://github.com/whitecircle/halo) LoRA SFT on top of
`mistralai/Ministral-3-8B-Instruct-2512-BF16`, on one Modal H100.

The data mixes 7,140 SpokenWOZ rows, which are 7,136 real turns from 3,313 recorded phone calls plus 4
code-written tool, repair and secret rows, with spoken dialogues for an in-car assistant: EV charging, navigation, climate control and
owner-manual style questions. Each row teaches a voice agent to answer a speech-to-text transcript in one short
spoken turn that keeps the looked-up fact, says so when a tool failed, asks again when the turn is garbled, and
does not read a code or personal data aloud.

## Files

| File | Rows | Fields | Used for |
|---|---|---|---|
| `train_sft.jsonl` | 8,916 (7,140 SpokenWOZ, 1,776 in-car) | `messages` | Halo LoRA SFT of SpeakLLM-3-8B-Instruct |
| `eval_860.jsonl` | 860 | `id`, `split`, `task`, `kind`, `noise`, `source`, `facts`, `tool`, `secrets`, `messages` | held-out SpokenWOZ set from SpokenWOZ dev dialogues (sha256 `d797db17…`) |
| `eval_incar.jsonl` | 358 | same as above | fresh held-out in-car set, built only from pages that feed no training row |
| `pages_manifest.json` | — | — | the scraped pages, the split rule, the filters and the drop counts |
| `dupcheck.json` | — | — | the duplicate check between train and both eval sets |

`eval_incar.jsonl` holds 205 `speak` (120 fluent, 85 paused), 40 `tool_ok`, 31 `tool_fail`, 30 `repair`,
29 `drift` and 23 `secret` rows, from 17 pages. The in-car training rows come from 61 other pages. Codes, PINs
and numbers in `secret` rows are made up.

## How it was built

The code is in the competition repository, under
[`competition/speakllm/data/`](https://github.com/bvsbharat/halo/tree/work/competition/speakllm/data):

1. `scrape_incar.py` scrapes each site's policy page first and uses the site only when the reuse statement below
   is on it. Then it scrapes the pages with **firecrawl**. A page is kept only if it returns 200, has at least 800
   characters and carries no `©`, "All rights reserved" or brand name.
2. Pages are split per topic by the sorted SHA-1 of the URL. The first max(3, ceil(0.2 n)) pages of each topic
   go to eval. No page feeds both sides.
3. `incar.py` asks the teacher model for in-car dialogues grounded in each page, in seven speaking modes
   (`fluent`, `paused`, `tool_ok`, `tool_fail`, `repair`, `secret`, `drift`). A row is kept only when its fact
   appears in the page and the gold reply scores 1 under the SpeakLLM scorer (`competition/speakllm/schema.py`).
4. `build.py` mixes the in-car rows with the SpokenWOZ rows from `spokenwoz.py --seed 7` and runs
   `dupcheck.py`.

Generated with **nebius: zai-org/GLM-5.3-Flash** on Nebius Token Factory. Pages scraped with **firecrawl**.
The SpokenWOZ rows are written by code, not by a model.

## Duplicate check

The unit is the prompt: every turn except the system turn and the final assistant turn, joined with `" | "` and
normalized (lowercase, pause tags dropped, only `[a-z0-9' ]` kept). A pair is a duplicate when the normalized
prompts are equal or the Jaccard similarity of their character 5-gram sets is **≥ 0.8**. Every train row was
compared with every row of both eval sets. Before drops there were 40 near pairs against `eval_860` and 165
against `eval_incar`. The 129 colliding train rows were dropped and the eval sets were not edited. After the
drops, 0 pairs remain against either set, and 0 pairs between the two eval sets.

## Sources and licenses

| Site | Operator | Pages (train / eval) | License | Reuse statement (policy page) |
|---|---|---|---|---|
| www.energy.gov | U.S. Department of Energy | 3 / 5 | Public domain (U.S. Government work) | "Government information at DOE websites is in the public domain. Public domain information may be freely distributed and copied" ([web policies](https://www.energy.gov/web-policies)) |
| afdc.energy.gov | U.S. DOE, Alternative Fuels Data Center | 20 / 2 | Public domain (U.S. Government work; DOE web policy) | same DOE statement |
| www.nhtsa.gov | National Highway Traffic Safety Administration | 38 / 10 | Public information, may be distributed or copied | "Information presented on this web site is considered public information and may be distributed or copied" ([terms of use](https://www.nhtsa.gov/about-nhtsa/terms-use)) |
| SpokenWOZ (`ssz1111/SpokenWOZ-Train-Text`) | Si et al., NeurIPS 2023 | — | **CC BY-NC 4.0** | text release only; audio is not used |

Not used: fueleconomy.gov (its disclaimer page did not load), FHWA and transportation.gov (no reuse terms for
page text), EPA (non-commercial only), Wikipedia and OpenStreetMap (share-alike).

## License

The mix contains SpokenWOZ-derived rows, so the whole dataset is released under **CC BY-NC 4.0**.

## Limitations

The in-car dialogues are written by a model from web pages; they are text, not recorded speech. The in-car eval
set is drawn from the same three sites as the training pages, though from different pages.

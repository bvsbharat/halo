#!/usr/bin/env python3
# ruff: noqa: T201
"""Build the SpeakLLM training mix and its two eval sets.

train_sft.jsonl = SpokenWOZ train rows (spokenwoz.build, seed 7) + in-car train rows
(incar.py), minus every train row that dupcheck finds against either eval set,
shuffled with random.Random(7). eval_860.jsonl is the 860-row SpokenWOZ held-out set
(SpokenWOZ dev dialogues); eval_incar.jsonl is built from held-out pages only. The script fails unless
the check reports 0 pairs after the drops. Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "data"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import spokenwoz  # noqa: E402
from dupcheck import METHOD, THRESHOLD, find_pairs, prompt_text  # noqa: E402

RESULTS = REPO / "competition" / "speakllm" / "results" / "data"
PUBLISHED_EVAL = (
    "https://huggingface.co/datasets/BharatBvs/SpeakLLM-data/resolve/"
    "94f8b80d3ff45dd271a25f7e21ae4a0f91d7ca93/eval_860.jsonl"
)
EVAL_ROWS = 860


def _load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prompts(rows: list[dict]) -> list[tuple[str, str]]:
    return [(row["id"], prompt_text(row["messages"])) for row in rows]


def build(out_dir: Path, cache: Path) -> None:
    woz_dir = out_dir / "spokenwoz"
    spokenwoz.build(woz_dir, cache, 7)
    rebuilt = woz_dir / "eval.jsonl"
    rebuilt_rows = _load(rebuilt)
    if len(rebuilt_rows) != EVAL_ROWS:
        raise SystemExit(f"rebuilt SpokenWOZ eval has {len(rebuilt_rows)} rows, expected {EVAL_ROWS}")
    published = out_dir / "published_eval.jsonl"
    if not published.exists():
        urllib.request.urlretrieve(PUBLISHED_EVAL, published)
    same = _sha256(rebuilt) == _sha256(published)
    eval_860 = rebuilt_rows if same else _load(published)
    if len(eval_860) != EVAL_ROWS:
        raise SystemExit(f"eval_860 has {len(eval_860)} rows")
    eval_incar = _load(out_dir / "incar_eval.jsonl")
    woz_train = [
        {"id": f"spokenwoz-sft-{index:05d}", "messages": row["messages"]}
        for index, row in enumerate(_load(woz_dir / "train_sft.jsonl"))
    ]
    incar_train = _load(out_dir / "incar_train.jsonl")
    train = woz_train + [{"id": row["id"], "messages": row["messages"]} for row in incar_train]

    before = {}
    dropped: set[str] = set()
    for name, rows in (("eval_860", eval_860), ("eval_incar", eval_incar)):
        pairs = find_pairs(_prompts(train), _prompts(rows))
        before[name] = {
            "pairs": len(pairs),
            "exact": sum(pair["kind"] == "exact" for pair in pairs),
            "near": sum(pair["kind"] == "near" for pair in pairs),
            "examples": pairs[:20],
        }
        dropped.update(pair["train"] for pair in pairs)
    kept = [row for row in train if row["id"] not in dropped]
    after = {}
    for name, rows in (("eval_860", eval_860), ("eval_incar", eval_incar)):
        after[name] = len(find_pairs(_prompts(kept), _prompts(rows)))
    if any(after.values()):
        raise SystemExit(f"duplicate pairs remain after drops: {after}")
    eval_overlap = len(find_pairs(_prompts(eval_incar), _prompts(eval_860)))

    random.Random(7).shuffle(kept)
    _write(out_dir / "train_sft.jsonl", [{"messages": row["messages"]} for row in kept])
    _write(out_dir / "eval_860.jsonl", eval_860)
    _write(out_dir / "eval_incar.jsonl", eval_incar)

    RESULTS.mkdir(parents=True, exist_ok=True)
    dupcheck = {
        "method": METHOD,
        "threshold": THRESHOLD,
        "train_rows_checked": len(train),
        "eval_rows": {"eval_860": len(eval_860), "eval_incar": len(eval_incar)},
        "pairs_before_drops": before,
        "dropped_train_ids": sorted(dropped),
        "pairs_after_drops": after,
        "eval_incar_vs_eval_860_pairs": eval_overlap,
    }
    (RESULTS / "dupcheck.json").write_text(json.dumps(dupcheck, indent=2) + "\n", encoding="utf-8")
    incar_kept = [row for row in incar_train if row["id"] not in dropped]
    stats = {
        "eval_860": {
            "rows": len(eval_860),
            "source": "rebuilt with spokenwoz.py --seed 7"
            if same
            else "published BharatBvs/SpeakLLM-data eval_860.jsonl",
            "rebuilt_sha256": _sha256(rebuilt),
            "published_sha256": _sha256(published),
            "rebuilt_equals_published": same,
            "by_kind": dict(Counter(row["kind"] for row in eval_860)),
        },
        "eval_incar": {
            "rows": len(eval_incar),
            "by_kind": dict(Counter(row["kind"] for row in eval_incar)),
            "by_mode": dict(Counter(row["noise"] for row in eval_incar)),
            "by_topic": dict(Counter(row["task"] for row in eval_incar)),
            "pages": len({row["source"] for row in eval_incar}),
        },
        "train_sft": {
            "rows": len(kept),
            "spokenwoz_rows": sum(row["id"].startswith("spokenwoz-") for row in kept),
            "incar_rows": len(incar_kept),
            "incar_by_mode": dict(Counter(row["noise"] for row in incar_kept)),
            "incar_by_topic": dict(Counter(row["task"] for row in incar_kept)),
            "incar_pages": len({row["source"] for row in incar_kept}),
            "dropped_by_dupcheck": len(dropped),
        },
        "train_eval_page_overlap": len({row["source"] for row in incar_train} & {row["source"] for row in eval_incar}),
    }
    if stats["train_eval_page_overlap"]:
        raise SystemExit("a page feeds both in-car train and in-car eval")
    (RESULTS / "build_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(
        f"train_sft={len(kept)} eval_860={len(eval_860)} eval_incar={len(eval_incar)} "
        f"dropped={len(dropped)} pairs_before={ {k: v['pairs'] for k, v in before.items()} } pairs_after={after} "
        f"eval_860_published_match={same}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO / "data" / "speakllm")
    parser.add_argument("--cache", type=Path, default=spokenwoz.CACHE)
    args = parser.parse_args()
    build(args.out_dir, args.cache)


if __name__ == "__main__":
    main()

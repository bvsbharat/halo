#!/usr/bin/env python3
# ruff: noqa: T201
"""Exact and near-duplicate check of SpeakLLM training rows against eval rows.

The unit is the prompt: every turn of a row except the system turn and the final
assistant turn (the gold), joined with " | " and passed through schema.normalize.
Two prompts are duplicates when they are equal, or when the Jaccard similarity of
their character 5-gram sets is at least 0.8. Candidates come from prefix filtering
(rarest grams first, prefix length |A| - ceil(t |A|) + 1), which finds every pair at
or above the threshold; each candidate is then scored exactly. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from schema import normalize  # noqa: E402

GRAM = 5
THRESHOLD = 0.8
METHOD = (
    "prompt = all turns except the system turn and the final assistant turn, joined with ' | ', "
    "schema.normalize; duplicate = equal prompts, or Jaccard of character 5-gram sets >= 0.8; "
    "every train row against every eval row (prefix-filter candidates, exact Jaccard on each)"
)


def prompt_text(messages: list[dict]) -> str:
    turns = [message for message in messages if message.get("role") != "system"]
    if turns and turns[-1].get("role") == "assistant":
        turns = turns[:-1]
    return normalize(" | ".join(message.get("content") or "" for message in turns))


def grams(text: str) -> frozenset[str]:
    if len(text) < GRAM:
        return frozenset({text})
    return frozenset(text[index : index + GRAM] for index in range(len(text) - GRAM + 1))


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    shared = len(left & right)
    return shared / (len(left) + len(right) - shared)


def find_pairs(train: list[tuple[str, str]], held: list[tuple[str, str]], threshold: float = THRESHOLD) -> list[dict]:
    """train and held are (id, prompt) lists. Returns every duplicate pair."""
    train_sets = [(row_id, text, grams(text)) for row_id, text in train]
    held_sets = [(row_id, text, grams(text)) for row_id, text in held]
    frequency = Counter(gram for _row_id, _text, gset in train_sets + held_sets for gram in gset)

    def ordered(gset: frozenset[str]) -> list[str]:
        return sorted(gset, key=lambda gram: (frequency[gram], gram))

    def prefix(gset: frozenset[str]) -> list[str]:
        order = ordered(gset)
        return order[: len(order) - math.ceil(threshold * len(order)) + 1]

    index: dict[str, list[int]] = defaultdict(list)
    exact: dict[str, list[int]] = defaultdict(list)
    for position, (_row_id, text, gset) in enumerate(held_sets):
        exact[text].append(position)
        for gram in prefix(gset):
            index[gram].append(position)
    pairs = []
    for row_id, text, gset in train_sets:
        candidates = set(exact.get(text, []))
        for gram in prefix(gset):
            candidates.update(index.get(gram, []))
        for position in sorted(candidates):
            held_id, held_text, held_set = held_sets[position]
            if held_text == text:
                pairs.append({"train": row_id, "eval": held_id, "kind": "exact", "jaccard": 1.0})
                continue
            small, large = sorted((len(gset), len(held_set)))
            if small < threshold * large:
                continue
            score = jaccard(gset, held_set)
            if score >= threshold:
                pairs.append({"train": row_id, "eval": held_id, "kind": "near", "jaccard": round(score, 4)})
    return pairs


def brute(
    train: list[tuple[str, str]], held: list[tuple[str, str]], threshold: float = THRESHOLD
) -> list[tuple[str, str]]:
    found = []
    for row_id, text in train:
        for held_id, held_text in held:
            if text == held_text or jaccard(grams(text), grams(held_text)) >= threshold:
                found.append((row_id, held_id))
    return found


def fixture() -> None:
    base = "how far can i drive on a full charge in cold weather\nLookup: about 200 miles"
    near = base.replace("cold weather", "cold weathers")
    half = "how far can i drive on a full charge today | Lookup: 90 percent"
    train = [("t-exact", normalize(base)), ("t-near", normalize(near)), ("t-half", normalize(half))]
    held = [("e-1", normalize(base))]
    pairs = find_pairs(train, held)
    found = {(pair["train"], pair["kind"]) for pair in pairs}
    near_score = jaccard(grams(normalize(near)), grams(normalize(base)))
    half_score = jaccard(grams(normalize(half)), grams(normalize(base)))
    assert ("t-exact", "exact") in found, pairs
    assert ("t-near", "near") in found and 0.8 <= near_score < 0.95, (pairs, near_score)
    assert not any(pair["train"] == "t-half" for pair in pairs) and half_score < 0.6, (pairs, half_score)
    rng = random.Random(7)
    words = [
        "charge",
        "range",
        "cold",
        "heat",
        "seat",
        "tire",
        "map",
        "exit",
        "lane",
        "stop",
        "pin",
        "code",
        "call",
        "text",
        "home",
        "work",
        "fast",
        "slow",
    ]
    pool = [" ".join(rng.choice(words) for _ in range(rng.randint(3, 9))) for _ in range(300)]
    left = [(f"t{index}", text) for index, text in enumerate(pool[:200])]
    right = [(f"e{index}", text) for index, text in enumerate(pool[150:])]
    fast = sorted((pair["train"], pair["eval"]) for pair in find_pairs(left, right))
    assert fast == sorted(brute(left, right)), "prefix filter missed a pair that brute force found"
    assert fast, "random fixture produced no pair to compare"
    print(f"dupcheck fixture ok (near={near_score:.3f} half={half_score:.3f} random_pairs={len(fast)})", flush=True)


def _rows(path: Path) -> list[tuple[str, str]]:
    out = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle):
            if line.strip():
                row = json.loads(line)
                out.append((row.get("id") or f"{path.stem}-{number:05d}", prompt_text(row["messages"])))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--eval", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.fixture:
        fixture()
        return
    if args.train is None or not args.eval:
        raise SystemExit("--train and at least one --eval are required unless --fixture")
    train = _rows(args.train)
    for path in args.eval:
        pairs = find_pairs(train, _rows(path))
        print(json.dumps({"eval": str(path), "train_rows": len(train), "pairs": len(pairs)}))


if __name__ == "__main__":
    main()

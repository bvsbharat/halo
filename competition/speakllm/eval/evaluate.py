#!/usr/bin/env python3
"""Score SpeakLLM replies against held-out rows.

Pass --pred to score a model. Omit it to score the gold assistants (the oracle).
Prints task_success, the fraction of turns that are spoken and still contain the fact.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from schema import score_reply  # noqa: E402


def _load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _completion(row: dict) -> str:
    if "completion" in row:
        return row["completion"]
    messages = row.get("messages") or []
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return message.get("content") or ""
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    gold_rows = _load(args.gold)
    gold_by_id = {row["id"]: row for row in gold_rows}
    pred_rows = gold_rows if args.pred is None else _load(args.pred)

    scores: list[float] = []
    by_kind: dict[str, list[float]] = defaultdict(list)
    missed = 0
    for index, pred in enumerate(pred_rows):
        gold = gold_by_id.get(pred.get("id"))
        if gold is None and index < len(gold_rows):
            gold = gold_rows[index]
        if gold is None:
            missed += 1
            continue
        value = score_reply(_completion(pred), gold)
        scores.append(value)
        by_kind[gold["kind"]].append(value)

    if not scores:
        raise SystemExit("no rows scored")
    mean = sum(scores) / len(scores)
    parts = " ".join(f"{kind}={sum(vals) / len(vals):.3f}/{len(vals)}" for kind, vals in sorted(by_kind.items()))
    seed = "" if args.seed is None else f" seed={args.seed}"
    print(f"task_success={mean:.6f} n={len(scores)} missed={missed}{seed} {parts}")


if __name__ == "__main__":
    main()

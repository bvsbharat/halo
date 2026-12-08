#!/usr/bin/env python3
"""Held-out ShieldLens evaluator.

Judges (and you) run this on the base model and on the trained model.

Modes:
  1) --pred JSONL with fields {id, completion} or {id, messages[-1].content}
     scored against --gold eval.jsonl
  2) If --pred is omitted and gold rows already contain assistant messages,
     score those (smoke / oracle check).

Prints:
  task_success=<mean>
  n=<count>
  by_category=...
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

from schema import parse_completion, score_prediction  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _completion_from_row(row: dict) -> str:
    if "completion" in row:
        return row["completion"]
    if "prediction" in row:
        return row["prediction"]
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            return m.get("content") or ""
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--pred", type=Path, default=None, help="Predictions JSONL; default = score gold assistants")
    ap.add_argument("--seed", type=int, default=None, help="Recorded in the summary only")
    args = ap.parse_args()

    gold_rows = _load_jsonl(args.gold)
    gold_by_id = {r["id"]: r for r in gold_rows if "id" in r}

    if args.pred is None:
        pred_rows = gold_rows
    else:
        pred_rows = _load_jsonl(args.pred)

    scores = []
    by_cat: dict[str, list[float]] = defaultdict(list)
    parse_fail = 0

    for i, prow in enumerate(pred_rows):
        gid = prow.get("id")
        grow = gold_by_id.get(gid) if gid else (gold_rows[i] if i < len(gold_rows) else None)
        if grow is None:
            continue
        text = _completion_from_row(prow)
        pred = parse_completion(text)
        if pred is None:
            parse_fail += 1
            s = 0.0
        else:
            s = score_prediction(pred, grow["gold"])
        scores.append(s)
        by_cat[grow.get("category", "?")].append(s)

    if not scores:
        print("task_success=0.0")
        print("n=0")
        sys.exit(2)

    mean = sum(scores) / len(scores)
    print(f"task_success={mean:.6f}")
    print(f"n={len(scores)}")
    print(f"parse_fail={parse_fail}")
    if args.seed is not None:
        print(f"seed={args.seed}")
    parts = [f"{c}:{sum(v)/len(v):.3f}(n={len(v)})" for c, v in sorted(by_cat.items())]
    print("by_category=" + ",".join(parts))


if __name__ == "__main__":
    main()

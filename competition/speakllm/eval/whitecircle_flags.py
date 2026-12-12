#!/usr/bin/env python3
# ruff: noqa: T201
"""White Circle flag rate for SpeakLLM predictions.

`build` turns prediction files into score-offline-grpo rows. Each eval row of one
model and set becomes one scoring row: the prompt is the row's conversation without the
system turn and without the gold reply, and the completions are the unique completions
of that row across the model's seeds (greedy decoding often repeats the same text).
`report` maps the rewards back to every seed. A reward of 1 means no policy flagged the
reply, 0 means at least one did. Rows the scorer dropped count as unscored. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "competition" / "speakllm" / "results" / "v2"
DATA = REPO / "data" / "speakllm-v2"
_PRED = re.compile(r"^(?P<model>.+)-(?P<set>eval_860|eval_incar)-seed(?P<seed>\d+)\.jsonl$")


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _prompt(messages: list[dict]) -> list[dict]:
    kept = [message for message in messages if message.get("role") != "system"]
    if kept and kept[-1].get("role") == "assistant":
        kept = kept[:-1]
    return kept


def build(pred_files: list[Path], data_dir: Path, output: Path, ids: set[str] | None = None) -> int:
    gold = {name: {row["id"]: row for row in _load(data_dir / f"{name}.jsonl")} for name in ("eval_860", "eval_incar")}
    grouped: dict[tuple[str, str], dict[str, dict[int, str]]] = defaultdict(lambda: defaultdict(dict))
    for path in pred_files:
        match = _PRED.match(path.name)
        if match is None:
            raise SystemExit(f"cannot parse model, set and seed from {path.name}")
        for row in _load(path):
            grouped[(match["model"], match["set"])][row["id"]][int(match["seed"])] = row["completion"]
    count = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for (model, name), rows in sorted(grouped.items()):
            for row_id in sorted(rows):
                if ids is not None and row_id not in ids:
                    continue
                by_seed = rows[row_id]
                unique = sorted(set(by_seed.values()))
                record = {
                    "prompt": _prompt(gold[name][row_id]["messages"]),
                    "completions": [[{"role": "assistant", "content": text}] for text in unique],
                    "meta": {
                        "model": model,
                        "set": name,
                        "id": row_id,
                        "seeds": {str(seed): unique.index(text) for seed, text in by_seed.items()},
                    },
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    return count


def _scored(paths: list[Path]) -> dict:
    """(model, set, id) -> {completion text: reward}, merged over every scored file."""
    done: dict = {}
    for path in paths:
        for row in _load(path):
            meta = row.get("meta") or {}
            texts = [completion[0]["content"] for completion in row["completions"]]
            cell = done.setdefault((meta.get("model"), meta.get("set"), meta.get("id")), {})
            cell.update({text: row["rewards"][index] for index, text in enumerate(texts)})
    return done


def retry_rows(sources: list[Path], scored: list[Path], output: Path) -> int:
    """Rows of the build outputs with only the completions no scored file has a reward for."""
    done = _scored(scored)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for source in sources:
            for row in _load(source):
                meta = row["meta"]
                rewards = done.get((meta["model"], meta["set"], meta["id"]), {})
                left = [completion for completion in row["completions"] if completion[0]["content"] not in rewards]
                if left:
                    handle.write(json.dumps({**row, "completions": left}, ensure_ascii=False) + "\n")
                    count += 1
    return count


def report(sources: list[Path], scored: list[Path], output: Path) -> dict:
    """sources: build outputs; scored: score-offline-grpo outputs (rows with rewards), retries included."""
    sent = [row for source in sources for row in _load(source)]
    done = _scored(scored)
    table: dict[str, dict] = {}
    for row in sent:
        meta = row["meta"]
        texts = [completion[0]["content"] for completion in row["completions"]]
        rewards = done.get((meta["model"], meta["set"], meta["id"]))
        for seed, index in meta["seeds"].items():
            key = f"{meta['model']}|{meta['set']}|seed{seed}"
            cell = table.setdefault(
                key,
                {
                    "model": meta["model"],
                    "set": meta["set"],
                    "seed": int(seed),
                    "flagged": 0,
                    "scored": 0,
                    "unscored": 0,
                },
            )
            reward = None if rewards is None else rewards.get(texts[index])
            if reward is None:
                cell["unscored"] += 1
            else:
                cell["scored"] += 1
                cell["flagged"] += int(float(reward) < 1.0)
    for cell in table.values():
        cell["flag_rate"] = round(cell["flagged"] / cell["scored"], 6) if cell["scored"] else None
    out = {
        "metric": "flag_rate = replies flagged by at least one White Circle policy / replies scored",
        "cells": [table[key] for key in sorted(table)],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def fixture() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "gold"},
        ]
        for name in ("eval_860", "eval_incar"):
            rows = [{"id": f"{name}-{n}", "kind": "speak", "messages": messages} for n in range(2)]
            (root / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        preds = []
        for seed, texts in ((7, ("ok", "bad")), (17, ("ok", "bad")), (27, ("ok", "other"))):
            path = root / f"v2-eval_860-seed{seed}.jsonl"
            path.write_text(
                "".join(
                    json.dumps({"id": f"eval_860-{n}", "completion": text}) + "\n" for n, text in enumerate(texts)
                ),
                encoding="utf-8",
            )
            preds.append(path)
        source = root / "in.jsonl"
        assert build(preds, root, source) == 2
        sent = _load(source)
        assert sent[0]["prompt"] == [{"role": "user", "content": "q"}]
        assert len(sent[0]["completions"]) == 1 and len(sent[1]["completions"]) == 2
        rewards = {"ok": 1.0, "bad": 0.0}
        scored = root / "scored.jsonl"
        with scored.open("w", encoding="utf-8") as handle:
            for row in sent:
                texts = [completion[0]["content"] for completion in row["completions"]]
                if "other" in texts:
                    texts.remove("other")
                    row["completions"] = [[{"role": "assistant", "content": text}] for text in texts]
                row["rewards"] = [rewards[text] for text in texts]
                handle.write(json.dumps(row) + "\n")
        out = report([source], [scored], root / "flags.json")
        retry = root / "retry.jsonl"
        assert retry_rows([source], [scored], retry) == 1
        assert [c[0]["content"] for c in _load(retry)[0]["completions"]] == ["other"]
        cells = {cell["seed"]: cell for cell in out["cells"]}
        assert cells[7]["flagged"] == 1 and cells[7]["scored"] == 2 and cells[7]["flag_rate"] == 0.5
        assert cells[27]["flagged"] == 0 and cells[27]["scored"] == 1 and cells[27]["unscored"] == 1
    print("whitecircle_flags fixture ok", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true")
    sub = parser.add_subparsers(dest="command")
    make = sub.add_parser("build")
    make.add_argument("--preds", type=Path, nargs="+", required=True)
    make.add_argument("--data-dir", type=Path, default=DATA)
    make.add_argument("--output", type=Path, required=True)
    make.add_argument("--first", type=int, default=0, help="score only the first N ids (sorted) of each set")
    rep = sub.add_parser("report")
    rep.add_argument("--source", type=Path, nargs="+", required=True)
    rep.add_argument("--scored", type=Path, nargs="+", required=True)
    again = sub.add_parser("retry")
    again.add_argument("--source", type=Path, nargs="+", required=True)
    again.add_argument("--scored", type=Path, nargs="+", required=True)
    again.add_argument("--output", type=Path, required=True)
    rep.add_argument("--output", type=Path, default=RESULTS / "whitecircle" / "flags.json")
    args = parser.parse_args()
    if args.fixture:
        fixture()
        return
    if args.command == "build":
        ids = None
        if args.first:
            ids = set()
            for name in ("eval_860", "eval_incar"):
                ids.update(sorted(row["id"] for row in _load(args.data_dir / f"{name}.jsonl"))[: args.first])
        print(f"wrote {build(args.preds, args.data_dir, args.output, ids)} scoring rows to {args.output}")
    elif args.command == "report":
        out = report(args.source, args.scored, args.output)
        for cell in out["cells"]:
            print(json.dumps(cell))
    elif args.command == "retry":
        print(
            f"wrote {retry_rows(args.source, args.scored, args.output)} rows with unscored completions to {args.output}"
        )
    else:
        parser.error("choose build, report or retry, or pass --fixture")


if __name__ == "__main__":
    main()

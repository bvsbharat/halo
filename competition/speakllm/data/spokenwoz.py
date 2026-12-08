#!/usr/bin/env python3
"""SpeakLLM rows from SpokenWOZ word times.

The user turn is the recognizer's text. The spoken reply is a short clause
from the agent's own words that already contains the slot value. A pause tag
is written only where that turn has a silence of at least 300 ms beside one
filler. Hospital and police dialogues are dropped. No model writes a line.
SpokenWOZ is CC BY-NC 4.0. The audio is not downloaded.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generate import _grpo, _specials, _write  # noqa: E402
from schema import BREAK, TRAIN_SYSTEM, reward_reply, score_reply  # noqa: E402

TEXT_URL = "https://huggingface.co/datasets/ssz1111/SpokenWOZ-Train-Text/resolve/main/data.json"
VAL_URL = "https://huggingface.co/datasets/ssz1111/SpokenWOZ-Train-Text/resolve/main/valListFile.json"
CACHE = REPO / "data" / "spokenwoz"
PAUSE_MS = 300
BLOCKED = {"hospital", "police"}
SKIP_DOMAIN = BLOCKED | {"profile", "general", "booking"}
SKIP_VALUE = {"", "none", "dontcare", "not mentioned", "?", "yes", "no"}
FILLERS = {"um", "uh", "hmm", "hm", "mhm", "ah", "huh", "erm"}
GENERIC = {
    "hotel",
    "restaurant",
    "train",
    "taxi",
    "attraction",
    "centre",
    "center",
    "east",
    "west",
    "north",
    "south",
    "area",
    "city",
    "town",
}
STARTS = {
    "it's",
    "that's",
    "you're",
    "i'll",
    "i'm",
    "don't",
    "can't",
    "couldn't",
    "won't",
    "yeah",
    "sorry",
    "okay",
    "yes",
    "sure",
    "alright",
    "there's",
    "we're",
    "let's",
}

_FIXTURE = {
    "FIX0001": {
        "goal": {"train": {"info": {"leaveat": "15:30"}}},
        "log": [
            {
                "tag": "user",
                "text": "uh when does the train leave",
                "words": [
                    {"Word": "uh", "BeginTime": 0, "EndTime": 200},
                    {"Word": "when", "BeginTime": 240, "EndTime": 400},
                    {"Word": "does", "BeginTime": 420, "EndTime": 560},
                    {"Word": "the", "BeginTime": 580, "EndTime": 700},
                    {"Word": "train", "BeginTime": 720, "EndTime": 1000},
                    {"Word": "leave", "BeginTime": 1020, "EndTime": 1300},
                ],
                "dialog_act": {},
                "span_info": [],
            },
            {
                "tag": "system",
                "text": "okay . uh , it leaves at 15:30 .",
                "words": [
                    {"Word": "okay", "BeginTime": 2000, "EndTime": 2300},
                    {"Word": "uh", "BeginTime": 2400, "EndTime": 2600},
                    {"Word": "it", "BeginTime": 3100, "EndTime": 3250},
                    {"Word": "leaves", "BeginTime": 3280, "EndTime": 3600},
                    {"Word": "at", "BeginTime": 3620, "EndTime": 3750},
                    {"Word": "15:30", "BeginTime": 3780, "EndTime": 4300},
                ],
                "dialog_act": {"train-inform": [["leaveat", "15:30"]]},
                "span_info": [["train-inform", "leaveat", "15:30", 0, 1]],
            },
            {
                "tag": "user",
                "text": "is there a later one",
                "words": [
                    {"Word": "is", "BeginTime": 5000, "EndTime": 5200},
                    {"Word": "there", "BeginTime": 5220, "EndTime": 5400},
                    {"Word": "a", "BeginTime": 5420, "EndTime": 5500},
                    {"Word": "later", "BeginTime": 5520, "EndTime": 5800},
                    {"Word": "one", "BeginTime": 5820, "EndTime": 6000},
                ],
                "dialog_act": {},
                "span_info": [],
            },
            {
                "tag": "system",
                "text": "yes the next train leaves at 16:45 .",
                "words": [
                    {"Word": "yes", "BeginTime": 7000, "EndTime": 7200},
                    {"Word": "the", "BeginTime": 7240, "EndTime": 7400},
                    {"Word": "next", "BeginTime": 7420, "EndTime": 7700},
                    {"Word": "train", "BeginTime": 7720, "EndTime": 8000},
                    {"Word": "leaves", "BeginTime": 8020, "EndTime": 8300},
                    {"Word": "at", "BeginTime": 8320, "EndTime": 8450},
                    {"Word": "16:45", "BeginTime": 8480, "EndTime": 9000},
                ],
                "dialog_act": {"train-inform": [["leaveat", "16:45"]]},
                "span_info": [["train-inform", "leaveat", "16:45", 0, 1]],
            },
        ],
    }
}


def _norm(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace(BREAK, " "))
    return re.sub(r"\s+", " ", cleaned).strip()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    urllib.request.urlretrieve(url, dest)


def _load_dialogues(cache: Path) -> tuple[dict, set[str]]:
    _download(TEXT_URL, cache / "data.json")
    _download(VAL_URL, cache / "valListFile.json")
    dialogues = json.loads((cache / "data.json").read_text(encoding="utf-8"))
    raw = (cache / "valListFile.json").read_text(encoding="utf-8").strip()
    if raw.startswith("["):
        dev_ids = {str(item) for item in json.loads(raw)}
    else:
        dev_ids = {line.strip() for line in raw.splitlines() if line.strip()}
    return dialogues, dev_ids


def _blocked(dialogue: dict) -> bool:
    for turn in dialogue["log"]:
        for act in turn.get("dialog_act") or {}:
            if act.split("-")[0].lower() in BLOCKED:
                return True
    return False


def _tokens(turn: dict) -> list[tuple[str, int]]:
    tokens = []
    previous = None
    for word in turn.get("words") or []:
        text = str(word.get("Word") or "").strip()
        begin = int(word["BeginTime"])
        end = int(word["EndTime"])
        gap = 0 if previous is None else begin - previous
        previous = end
        if _norm(text):
            tokens.append((text, gap))
    return tokens


def _fact_span(norms: list[str], fact: str) -> tuple[int, int] | None:
    stream = []
    for index, norm in enumerate(norms):
        for piece in norm.split():
            stream.append((piece, index))
    wanted = fact.split()
    if not wanted:
        return None
    for start in range(len(stream) - len(wanted) + 1):
        if [stream[start + offset][0] for offset in range(len(wanted))] == wanted:
            indexes = [stream[start + offset][1] for offset in range(len(wanted))]
            return min(indexes), max(indexes) + 1
    return None


def _pause_indexes(tokens: list[tuple[str, int]]) -> set[int]:
    found = set()
    for index, (text, gap) in enumerate(tokens):
        if _norm(text) not in FILLERS:
            continue
        after = tokens[index + 1][1] if index + 1 < len(tokens) else 0
        if gap >= PAUSE_MS or after >= PAUSE_MS:
            found.add(index)
    return found


def _render(tokens: list[tuple[str, int]], start: int, end: int, filler: int | None) -> str:
    parts = []
    index = start
    while index < end:
        if filler is not None and index == filler:
            parts.append(f"um {BREAK} so")
            index += 1
            if index < end and _norm(tokens[index][0]) == "so":
                index += 1
            continue
        word = tokens[index][0].strip(" .,?!;:")
        if word:
            parts.append(word)
        index += 1
    if not parts:
        return ""
    line = " ".join(parts)
    line = line[0].upper() + line[1:]
    if line[-1] not in ".!?":
        line += "."
    return line


def _candidates(tokens: list[tuple[str, int]], fact: str) -> list[tuple[int, int, int, str]]:
    norms = [_norm(text) for text, _gap in tokens]
    span = _fact_span(norms, fact)
    if span is None:
        return []
    fact_lo, fact_hi = span
    pauses = _pause_indexes(tokens)
    found = []
    limit = len(tokens)
    for length in range(4, 25):
        for start in range(0, limit - length + 1):
            end = start + length
            if start > fact_lo or end < fact_hi:
                continue
            if norms[start] not in STARTS:
                continue
            fillers = [index for index in range(start, end) if norms[index] in FILLERS]
            if len(fillers) > 1:
                continue
            filler = fillers[0] if fillers else None
            if filler is not None and (filler not in pauses or filler >= fact_lo):
                continue
            line = _render(tokens, start, end, filler)
            if filler is not None:
                after = _norm(line.split("so", 1)[-1])
                if fact not in after or len(after.split()) < 2:
                    continue
            rank = (0 if filler is not None else 1, length, start)
            found.append((*rank, line))
    found.sort()
    return found


def _usable_value(domain: str, slot: str, value: str) -> str | None:
    if domain in SKIP_DOMAIN:
        return None
    slot_name = slot.lower()
    if any(piece in slot_name for piece in ("phone", "postcode", "email")):
        return None
    raw = str(value).strip()
    fact = _norm(raw)
    if fact in SKIP_VALUE or fact in GENERIC or len(fact) < 3:
        return None
    digits = re.sub(r"\D", "", raw)
    if len(digits) >= 5 and re.fullmatch(r"[\d\s:./-]+", raw):
        return None
    return fact


def _row(dialogue_id: str, turn: int, domain: str, split: str, user: str, gold: str, fact: str) -> dict:
    paused = BREAK in gold
    return {
        "id": f"{split}-{dialogue_id}-{turn:03d}",
        "split": split,
        "task": domain,
        "kind": "speak",
        "noise": "timed-pause" if paused else "timed-fluent",
        "source": dialogue_id,
        "facts": [fact],
        "tool": "none",
        "secrets": [],
        "messages": [
            {"role": "system", "content": TRAIN_SYSTEM},
            {"role": "user", "content": f"{user}\nLookup: {fact}"},
            {"role": "assistant", "content": gold},
        ],
    }


def _best_line(turn: dict) -> tuple[str, str, str] | None:
    tokens = _tokens(turn)
    if len(tokens) < 4:
        return None
    best = None
    for span in turn.get("span_info") or []:
        if len(span) < 3:
            continue
        domain = str(span[0]).split("-")[0].lower()
        fact = _usable_value(domain, str(span[1]), str(span[2]))
        if fact is None:
            continue
        for rank in _candidates(tokens, fact):
            line = rank[-1]
            spec = {"kind": "speak", "facts": [fact], "tool": "none", "secrets": []}
            if score_reply(line, spec) != 1.0:
                continue
            choice = (rank[0], -len(fact.split()), rank[1], domain, fact, line)
            if best is None or choice < best:
                best = choice
            break
    if best is None:
        return None
    return best[3], best[4], best[5]


def _other_fact(dialogue: dict, fact: str, gold: str) -> str | None:
    gold_norm = _norm(gold)
    for turn in dialogue["log"]:
        for span in turn.get("span_info") or []:
            if len(span) < 3:
                continue
            domain = str(span[0]).split("-")[0].lower()
            other = _usable_value(domain, str(span[1]), str(span[2]))
            if other is None or other == fact:
                continue
            if other in gold_norm or fact in other:
                continue
            return other
    return None


def _group(row: dict, dialogue: dict) -> dict:
    if row["kind"] != "speak":
        return _grpo(row)
    gold = row["messages"][-1]["content"]
    spec = {"kind": "speak", "facts": row["facts"], "tool": "none", "secrets": []}
    other = _other_fact(dialogue, row["facts"][0], gold)
    if other is None:
        wrong = f"Yeah, um {BREAK} so that is all set."
    else:
        wrong = f"Yeah, um {BREAK} so it's {other}."
    completions = [
        gold,
        f"Certainly! Here is the answer: {gold}",
        f"Um um {gold}",
        wrong,
    ]
    return {
        "prompt": row["messages"][:-1],
        "completions": [[{"role": "assistant", "content": text}] for text in completions],
        "rewards": [reward_reply(text, spec) for text in completions],
    }


def _speak_rows(dialogues: dict, dev_ids: set[str]) -> tuple[list[dict], list[dict], dict[str, dict]]:
    train, held = [], []
    kept = {}
    for dialogue_id in sorted(dialogues):
        dialogue = dialogues[dialogue_id]
        if _blocked(dialogue):
            continue
        split = "eval" if dialogue_id in dev_ids else "train"
        log = dialogue["log"]
        for index in range(1, len(log)):
            if log[index].get("tag") != "system" or log[index - 1].get("tag") != "user":
                continue
            heard = " ".join(text for text, _gap in _tokens(log[index - 1])).strip()
            if len(heard.split()) < 2:
                continue
            picked = _best_line(log[index])
            if picked is None:
                continue
            domain, fact, gold = picked
            row = _row(dialogue_id, index, domain, split, heard, gold, fact)
            (held if split == "eval" else train).append(row)
            kept[row["id"]] = dialogue
    return train, held, kept


def _check(train: list[dict], held: list[dict]) -> None:
    train_ids = {row["source"] for row in train if row["kind"] == "speak"}
    eval_ids = {row["source"] for row in held if row["kind"] == "speak"}
    overlap = train_ids & eval_ids
    if overlap:
        raise SystemExit(f"train and eval dialogues overlap: {sorted(overlap)[:5]}")
    if not any(BREAK in row["messages"][-1]["content"] for row in train):
        raise SystemExit("train has no measured pause")
    if not any(BREAK in row["messages"][-1]["content"] for row in held):
        raise SystemExit("eval has no measured pause")
    if not any(BREAK not in row["messages"][-1]["content"] for row in train):
        raise SystemExit("train has no fluent spoken line")
    for row in train + held:
        spec = {"kind": row["kind"], "facts": row["facts"], "tool": row["tool"], "secrets": row["secrets"]}
        gold = row["messages"][-1]["content"]
        if score_reply(gold, spec) != 1.0:
            raise SystemExit(f"gold scored below 1: {row['id']} :: {gold}")
        if row["kind"] != "speak":
            continue
        chatty = f"Certainly! Here is the answer: {gold}"
        if reward_reply(chatty, spec) != 0.35 or score_reply(chatty, spec) != 0.0:
            raise SystemExit(f"chatty contrast broke on {row['id']}")


def build_fixture() -> None:
    train, held, _kept = _speak_rows(_FIXTURE, {"FIX0001"})
    if train or len(held) != 2:
        raise SystemExit(f"fixture row count train={len(train)} eval={len(held)}")
    paused = [row for row in held if BREAK in row["messages"][-1]["content"]]
    fluent = [row for row in held if BREAK not in row["messages"][-1]["content"]]
    if len(paused) != 1 or len(fluent) != 1:
        raise SystemExit("fixture did not keep one paused line and one fluent line")
    if "15:30" not in paused[0]["messages"][-1]["content"] or "16:45" not in fluent[0]["messages"][-1]["content"]:
        raise SystemExit("fixture dropped the slot value")
    for row in held:
        spec = {"kind": row["kind"], "facts": row["facts"], "tool": row["tool"], "secrets": row["secrets"]}
        if score_reply(row["messages"][-1]["content"], spec) != 1.0:
            raise SystemExit(f"fixture gold missed: {row['messages'][-1]['content']}")
    print("spokenwoz fixture ok", flush=True)


def _drop_seen_prompts(train: list[dict], held: list[dict]) -> list[dict]:
    seen = {message["content"] for row in train for message in row["messages"] if message["role"] == "user"}
    kept = []
    for row in held:
        prompts = [message["content"] for message in row["messages"] if message["role"] == "user"]
        if any(prompt in seen for prompt in prompts):
            continue
        kept.append(row)
    return kept


def build(out_dir: Path, cache: Path, seed: int) -> None:
    dialogues, dev_ids = _load_dialogues(cache)
    train, held, kept = _speak_rows(dialogues, dev_ids)
    held = _drop_seen_prompts(train, held)
    train.extend(_specials("train"))
    held.extend(_specials("eval"))
    _check(train, held)
    groups = []
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    for index in order:
        row = train[index]
        group = _group(row, kept.get(row["id"], {"log": []}))
        if group["rewards"][0] != 1.0 or len(set(group["rewards"])) < 2:
            raise SystemExit(f"GRPO spread broke on {row['id']}: {group['rewards']}")
        groups.append(group)
    sft_rows = [{"messages": row["messages"]} for row in train]
    _write(out_dir / "train_sft.jsonl", sft_rows)
    _write(out_dir / "eval.jsonl", held)
    _write(out_dir / "train_offline_grpo.jsonl", groups)
    pauses = sum(BREAK in row["messages"][-1]["content"] for row in train + held if row["kind"] == "speak")
    print(
        f"seed={seed} train_sft={len(sft_rows)} eval={len(held)} grpo_groups={len(groups)} measured_pauses={pauses}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    if args.fixture:
        build_fixture()
        return
    if args.out_dir is None:
        raise SystemExit("--out-dir is required unless --fixture")
    build(args.out_dir, args.cache, args.seed)


if __name__ == "__main__":
    main()

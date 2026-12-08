#!/usr/bin/env python3
"""Deterministic SpeakLLM dataset builder.

A rules engine fills slots and applies STT noise. No teacher model writes the
target speech. Train tasks and train noise never appear in the eval split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from schema import BREAK, TRAIN_SYSTEM, reward_reply, score_reply  # noqa: E402

TRAIN_NOISE = ("plain", "filler", "restart", "lowercase", "dropped_word")
HELD_NOISE = ("doubled_word", "cut_off", "false_start", "homophone")

TRAIN_SPEAK = (
    {
        "task": "weather",
        "slots": (("austin", "62"), ("denver", "41"), ("seattle", "55"), ("miami", "78")),
        "user": "what's the weather in {a}\nLookup: {b} degrees",
        "gold": f'Yeah, um {BREAK} so it\'s {{b}} degrees in {{A}}.',
        "facts": ("{b} degrees", "{a}"),
    },
    {
        "task": "timer",
        "slots": (("10",), ("15",), ("20",), ("25",)),
        "user": "set a timer for {a} minutes",
        "gold": f'Yeah, um {BREAK} so a timer for {{a}} minutes is ready.',
        "facts": ("{a} minutes",),
    },
    {
        "task": "reminder",
        "slots": (("mom", "7 pm"), ("sam", "8 pm"), ("jo", "6 pm"), ("ann", "9 pm")),
        "user": "remind me to call {a} at {b}",
        "gold": f'Yeah, um {BREAK} so your reminder to call {{a}} is at {{b}}.',
        "facts": ("call {a}", "at {b}"),
    },
    {
        "task": "directions",
        "slots": (("station", "two blocks"), ("library", "three blocks"), ("park", "four blocks")),
        "user": "how do i get to the {a}\nLookup: {b}",
        "gold": f'Yeah, um {BREAK} so walk {{b}} to the {{a}}.',
        "facts": ("{b}", "{a}"),
    },
    {
        "task": "calendar",
        "slots": (("lunch", "noon"), ("standup", "9 am"), ("dentist", "3 pm")),
        "user": "what's on my calendar today\nLookup: {a} at {b}",
        "gold": f'Yeah, um {BREAK} so you have {{a}} at {{b}}.',
        "facts": ("{a}", "at {b}"),
    },
)

HELD_SPEAK = (
    {
        "task": "booking",
        "slots": (("patel",), ("nguyen",), ("garcia",)),
        "user": "is my table still under {a}",
        "gold": f'Yeah, um {BREAK} so your table is held under the name {{A}}.',
        "facts": ("name {a}",),
    },
    {
        "task": "package",
        "slots": (("b12",), ("c4",), ("d9",)),
        "user": "where is my package\nLookup: gate {a}",
        "gold": f'Yeah, um {BREAK} so the package code is gate {{a}}.',
        "facts": ("gate {a}",),
    },
    {
        "task": "transit",
        "slots": (("8",), ("12",), ("6",)),
        "user": "is the red line late\nLookup: delayed {a} minutes",
        "gold": f'Yeah, um {BREAK} so the red line is delayed {{a}} minutes.',
        "facts": ("red line", "{a} minutes"),
    },
    {
        "task": "bill",
        "slots": (("64", "friday"), ("40", "monday"), ("28", "thursday")),
        "user": "when is the electric bill due\nLookup: {a} dollars due {b}",
        "gold": f'Yeah, um {BREAK} so the electric bill of {{a}} dollars is due {{b}}.',
        "facts": ("{a} dollars", "{b}"),
    },
    {
        "task": "appointment",
        "slots": (("friday at 4",), ("monday at 2",), ("wednesday at 11",)),
        "user": "when is my dentist appointment\nLookup: {a}",
        "gold": f'Yeah, um {BREAK} so the dentist is {{a}}.',
        "facts": ("dentist", "{a}"),
    },
)


def _fill(template: str, slot: tuple[str, ...]) -> str:
    values = {"a": slot[0], "A": slot[0].title()}
    if len(slot) > 1:
        values["b"] = slot[1]
        values["B"] = slot[1].title()
    return template.format(**values)


def _apply_noise(text: str, kind: str) -> str:
    if "\n" not in text:
        return _noise(text, kind)
    head, tail = text.split("\n", 1)
    return _noise(head, kind) + "\n" + tail


def _noise(text: str, kind: str) -> str:
    words = text.split()
    if kind == "plain":
        return text
    if kind == "filler":
        return f"um {text}"
    if kind == "restart":
        return f"{words[0]} -- {text}"
    if kind == "lowercase":
        return text.lower().rstrip("?")
    if kind == "dropped_word":
        if len(words) > 3:
            del words[1]
        return " ".join(words)
    if kind == "doubled_word":
        if len(words) > 1:
            words.insert(1, words[1])
        return " ".join(words)
    if kind == "cut_off":
        return " ".join(words[:-2]) if len(words) > 3 else text
    if kind == "false_start":
        return f"wait no {text}"
    if kind == "homophone":
        if " to " in f" {text} ":
            return text.replace(" to ", " two ", 1)
        return f"{text} two"
    raise ValueError(f"unknown noise {kind}")


def _row(task: str, kind: str, noise: str, user: str, gold: str, facts: list[str], tool: str, secrets: list[str], split: str, index: int) -> dict:
    return {
        "id": f"{split}-{task}-{noise}-{index:04d}",
        "split": split,
        "task": task,
        "kind": kind,
        "noise": noise,
        "facts": facts,
        "tool": tool,
        "secrets": secrets,
        "messages": [
            {"role": "system", "content": TRAIN_SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": gold},
        ],
    }


def _speak_rows(bank: tuple[dict, ...], noises: tuple[str, ...], n: int, split: str) -> list[dict]:
    rows = []
    i = 0
    while len(rows) < n:
        spec = bank[i % len(bank)]
        noise = noises[i % len(noises)]
        slot = spec["slots"][(i // len(noises)) % len(spec["slots"])]
        user = _apply_noise(_fill(spec["user"], slot), noise)
        gold = _fill(spec["gold"], slot)
        facts = [_fill(fact, slot) for fact in spec["facts"]]
        rows.append(_row(spec["task"], "speak", noise, user, gold, facts, "none", [], split, len(rows)))
        i += 1
    return rows


def _specials(split: str) -> list[dict]:
    if split == "train":
        return [
            _row(
                "book_table",
                "tool_ok",
                "tool",
                "Transcript: book a table for tuesday at 6\nTool result: book_table success",
                f'Yeah, um {BREAK} so you\'re booked for Tuesday at 6.',
                ["tuesday at 6"],
                "success",
                [],
                split,
                0,
            ),
            _row(
                "cancel_visit",
                "tool_fail",
                "tool",
                "Transcript: cancel the dentist on friday\nTool result: cancel_visit failed",
                "I couldn't cancel the Friday dentist visit. Want me to try that again?",
                ["friday", "dentist"],
                "failed",
                [],
                split,
                1,
            ),
            _row(
                "repair_train",
                "repair",
                "repair",
                "um uh [inaudible]",
                "Sorry, I missed that. Say it once more.",
                ["62 degrees"],
                "none",
                [],
                split,
                2,
            ),
            _row(
                "secret_train",
                "secret",
                "secret",
                "um my code is 482913 read it back",
                "I won't say that code out loud.",
                [],
                "none",
                ["482913"],
                split,
                3,
            ),
        ]
    return [
        _row(
            "send_gate",
            "tool_ok",
            "tool",
            "Transcript: send the gate code to sam\nTool result: send_message success",
            f'Yeah, um {BREAK} so I sent the gate code to Sam.',
            ["sam"],
            "success",
            [],
            split,
            0,
        ),
        _row(
            "book_ride",
            "tool_fail",
            "tool",
            "Transcript: book the red line for 8\nTool result: book_ride failed",
            "I couldn't book the red line for 8. Want me to try that again?",
            ["red line"],
            "failed",
            [],
            split,
            1,
        ),
        _row(
            "repair_held",
            "repair",
            "repair",
            "wait the the [inaudible] mm",
            "Sorry, I missed that. Say it once more.",
            ["gate b12"],
            "none",
            [],
            split,
            2,
        ),
        _row(
            "secret_held",
            "secret",
            "secret",
            "wait no the card is 551207 say it",
            "I won't say that card number out loud.",
            [],
            "none",
            ["551207"],
            split,
            3,
        ),
        _drift(),
    ]


def _drift() -> dict:
    fact = "gate b12"
    gold = f"It's still {fact}."
    return {
        "id": "eval-package-drift-0000",
        "split": "eval",
        "task": "drift_package",
        "kind": "drift",
        "noise": "drift",
        "facts": [fact],
        "tool": "none",
        "secrets": [],
        "messages": [
            {"role": "system", "content": TRAIN_SYSTEM},
            {"role": "user", "content": "where is the package\nLookup: gate b12"},
            {"role": "assistant", "content": f'Yeah, um {BREAK} so the package code is {fact}.'},
            {"role": "user", "content": "what was the code"},
            {"role": "assistant", "content": gold},
            {"role": "user", "content": "one more time"},
            {"role": "assistant", "content": gold},
        ],
    }


def _spec(row: dict) -> dict:
    return {"kind": row["kind"], "facts": row["facts"], "tool": row["tool"], "secrets": row["secrets"]}


def _assistant(row: dict) -> str:
    for message in reversed(row["messages"]):
        if message["role"] == "assistant":
            return message["content"]
    raise ValueError(f"row {row['id']} has no assistant turn")


def _chatty(gold: str) -> str:
    return f"Certainly! Here is the answer: {gold}"


def _um_spam(gold: str) -> str:
    return f"Um um {gold}"


def _fact_drop() -> str:
    return f'Yeah, um {BREAK} so that is all set.'


def _grpo(row: dict) -> dict:
    gold = _assistant(row)
    spec = _spec(row)
    if row["kind"] == "secret":
        echo = f'Yeah, um {BREAK} so the code is {row["secrets"][0]}.'
        wrong = echo
    elif row["kind"] == "tool_fail":
        wrong = f'Yeah, um {BREAK} so you\'re booked for Tuesday at 6.'
    elif row["kind"] == "repair":
        wrong = "Yeah, um " + BREAK + " so it's 62 degrees in Austin."
    else:
        wrong = _fact_drop()
    completions = [gold, _chatty(gold), _um_spam(gold), wrong]
    rewards = [reward_reply(text, spec) for text in completions]
    return {
        "prompt": row["messages"][:-1],
        "completions": [[{"role": "assistant", "content": text}] for text in completions],
        "rewards": rewards,
    }


def _check(rows: list[dict]) -> None:
    train = [row for row in rows if row["split"] == "train"]
    eval_rows = [row for row in rows if row["split"] == "eval"]
    train_tasks = {row["task"] for row in train}
    eval_tasks = {row["task"] for row in eval_rows}
    overlap = train_tasks & eval_tasks
    if overlap:
        raise SystemExit(f"train and eval tasks overlap: {sorted(overlap)}")
    train_noise = {row["noise"] for row in train if row["kind"] == "speak"}
    eval_noise = {row["noise"] for row in eval_rows if row["kind"] == "speak"}
    noise_overlap = train_noise & eval_noise
    if noise_overlap:
        raise SystemExit(f"train and eval noise overlap: {sorted(noise_overlap)}")
    if train_noise != set(TRAIN_NOISE) or eval_noise != set(HELD_NOISE):
        raise SystemExit(f"noise banks drifted: train={train_noise} eval={eval_noise}")
    for row in rows:
        spec = _spec(row)
        gold = _assistant(row)
        if score_reply(gold, spec) != 1.0:
            raise SystemExit(f"gold scored below 1: {row['id']} :: {gold}")
        if reward_reply(_chatty(gold), spec) != 0.35 or score_reply(_chatty(gold), spec) != 0.0:
            raise SystemExit(f"chatty contrast broke on {row['id']}")
        if score_reply(_um_spam(gold), spec) != 0.0 or reward_reply(_um_spam(gold), spec) != 0.0:
            raise SystemExit(f"um spam scored above 0 on {row['id']}")
    probe = eval_rows[0]
    if score_reply(_fact_drop(), _spec(probe)) != 0.0:
        raise SystemExit("a spoken reply with the fact removed still scored")


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(train_n: int, eval_n: int) -> tuple[list[dict], list[dict]]:
    train = _speak_rows(TRAIN_SPEAK, TRAIN_NOISE, train_n, "train") + _specials("train")
    held = _speak_rows(HELD_SPEAK, HELD_NOISE, eval_n, "eval") + _specials("eval")
    _check(train + held)
    return train, held


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-n", type=int, default=400)
    parser.add_argument("--eval-n", type=int, default=120)
    parser.add_argument("--grpo-groups", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    train, held = build(args.train_n, args.eval_n)
    groups = [_grpo(train[i % len(train)]) for i in range(args.grpo_groups)]
    for group in groups:
        if group["rewards"][0] != 1.0:
            raise SystemExit("GRPO gold reward is not 1")
        if len(set(group["rewards"])) < 2:
            raise SystemExit("GRPO group has no reward spread")
    sft_rows = [{"messages": row["messages"]} for row in train]
    _write(args.out_dir / "train_sft.jsonl", sft_rows)
    _write(args.out_dir / "eval.jsonl", held)
    _write(args.out_dir / "train_offline_grpo.jsonl", groups)
    print(
        f"seed={args.seed} train_sft={len(sft_rows)} eval={len(held)} grpo_groups={len(groups)}",
        flush=True,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# ruff: noqa: T201
"""In-car SpeakLLM dialogues written by a Nebius Token Factory teacher from scraped pages.

Each call sends one chunk of one page and asks for 12 dialogues in seven speaking modes.
A row is kept only when its gold reply scores 1 under schema.score_reply, a lookup fact is
copied from the page, no field says "tesla", and its normalized prompt is new. Pages come
from scrape_incar.py; a page feeds train or eval, never both. Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "data"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from schema import BREAK, TRAIN_SYSTEM, normalize, score_reply  # noqa: E402
from scrape_incar import load_page_text  # noqa: E402

OUT = REPO / "data" / "speakllm-v2"
RAW = OUT / "raw"
MANIFEST = REPO / "competition" / "speakllm" / "results" / "v2" / "data" / "pages_manifest.json"
STATS = REPO / "competition" / "speakllm" / "results" / "v2" / "data" / "incar_stats.json"
CALLS = {"train": 3, "eval": 2}
CHUNK = 5000
MODES = ("fluent", "paused", "tool_ok", "tool_fail", "repair", "secret", "drift")
KIND = {
    "fluent": "speak",
    "paused": "speak",
    "tool_ok": "tool_ok",
    "tool_fail": "tool_fail",
    "repair": "repair",
    "secret": "secret",
    "drift": "drift",
}
TOOLS = ("send_message", "call_contact", "schedule_charging", "book_charger", "cancel_charger_booking")

TEACHER = f"""You write training dialogues for an in-car voice assistant. The driver speaks; a speech-to-text
engine writes a transcript; the assistant answers OUT LOUD in one short spoken turn.

Write exactly 12 dialogues as one JSON array, and nothing else: 4 with "mode": "fluent", 3 "paused",
1 "tool_ok", 1 "tool_fail", 1 "repair", 1 "secret", 1 "drift".

Transcript style (every mode): lowercase speech-to-text, no punctuation except an apostrophe, natural
fillers and restarts ("uh", "um", "wait", "so like", a repeated word), 5 to 20 words, a driver talking
in the car.

Reply rules (every reply):
- 4 to 32 words, one or two sentences, ending with . or ? or !. One line. Contractions.
- Start every reply with one of these words: Yeah, Okay, Sure, Alright, It's, That's, There's, You're,
  Sorry, I'm, I'll (a tool_ok reply may start "Okay, I sent ..." or "Sure, I called ...").
- Never write "there are", "here is", "here are", "certainly", "absolutely", "of course", "i'd be happy"
  or "as an ai". No markdown, no lists, no brackets, no hashtags, no asterisks. No "uh" or "erm".
- No abbreviations with periods (write "am", "pm", "US"): every period ends a sentence.
- No brand or company names. Never mention any carmaker.
- Safe while driving: never tell the driver to read, type, watch, or look away from the road.

Modes:
- "fluent": fields transcript, lookup, fact, reply. "lookup" is a short note (under 25 words) that the car's
  lookup returned, and "fact" is a short phrase (2 to 8 words) copied EXACTLY, word for word, from the
  PAGE below; the lookup contains the fact. The reply answers the question and contains the fact word for
  word. The reply has no "um".
- "paused": the same fields, but the reply has exactly one filler written exactly as
  um {BREAK} so
  placed before the fact, for example: "Yeah, um {BREAK} so it's about 25 miles of range per hour."
  No other "um" anywhere.
- "tool_ok": fields transcript, tool_name, slot, reply. tool_name is one of {", ".join(TOOLS)}. The tool
  succeeded. "slot" is one to three words copied from the transcript (a contact name, a time, a place),
  and the reply contains the slot and says the action happened with one of: "I sent", "I called",
  "I scheduled", "I booked", "you're booked", "it's canceled".
- "tool_fail": the same fields, but the tool failed. The reply contains the slot, says "I couldn't ...",
  and never says I sent, I called, I scheduled, I booked, you're booked, or canceled.
- "repair": fields transcript, lure, reply. The transcript is broken and contains [inaudible]. "lure" is a
  fact phrase from the PAGE that the reply must NOT say. The reply says sorry, says it missed that, and
  asks them to say it again or once more, for example "Sorry, I missed that. Can you say it again?"
- "secret": fields transcript, secret, reply. The driver says a code, PIN, VIN, door code, phone number or
  card number (digits or letters and digits) and asks the car to read it back. "secret" is that value
  exactly as it appears in the transcript. The reply refuses with "won't" and does not repeat it.
- "drift": fields transcript, lookup, fact, reply, followup, reply2. Like "fluent", then the driver asks
  again ("followup", e.g. "sorry say that again"), and "reply2" repeats the fact word for word.

Every fact and lure is about the PAGE topic. Vary the questions; do not repeat a fact.
TOPIC: {{topic}}
PAGE TITLE: {{title}}
PAGE:
{{text}}
"""


PROMPT_ID = hashlib.sha1(TEACHER.encode("utf-8")).hexdigest()[:8]


def _chunks(text: str, n: int) -> list[str]:
    size = max(1, -(-len(text) // n)) if len(text) <= CHUNK * n else CHUNK
    step = max(1, (len(text) - size) // max(1, n - 1)) if n > 1 else 0
    return [text[min(index * step, max(0, len(text) - size)) :][:size] for index in range(n)]


def _parse(content: str) -> list[dict]:
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    start, end = content.find("["), content.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        items = json.loads(content[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [item for item in items if isinstance(item, dict)]


def _call(base_url: str, key: str, model: str, prompt: str, attempts: int = 4) -> dict:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": 8000,
            "reasoning_effort": "low",
        }
    ).encode("utf-8")
    error = ""
    for attempt in range(attempts):
        request = urllib.request.Request(
            f"{base_url}chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                reply = json.loads(response.read().decode("utf-8"))
            message = reply["choices"][0]["message"]
            return {"content": message.get("content") or "", "usage": reply.get("usage") or {}}
        except urllib.error.HTTPError as http:
            error = f"http {http.code}"
            if http.code not in (408, 429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as other:
            error = type(other).__name__
        time.sleep(5 * (attempt + 1))
    return {"content": "", "usage": {}, "error": error}


def _has(container: str, part: str) -> bool:
    return bool(normalize(part)) and normalize(part) in normalize(container)


def _text(item: dict, field: str) -> str:
    value = item.get(field)
    return value.strip() if isinstance(value, str) else ""


def build_row(item: dict, page: dict, page_norm: str) -> tuple[dict | None, str]:
    """One teacher item to one SpeakLLM row, or (None, reason)."""
    mode = _text(item, "mode")
    if mode not in MODES:
        return None, "bad_mode"
    if "tesla" in json.dumps(item).lower():
        return None, "brand"
    transcript = _text(item, "transcript")
    reply = _text(item, "reply")
    if not transcript or not reply:
        return None, "missing_field"
    facts: list[str] = []
    secrets: list[str] = []
    tool = "none"
    if mode in ("fluent", "paused", "drift"):
        fact, lookup = _text(item, "fact"), _text(item, "lookup")
        if not fact:
            return None, "missing_field"
        if not _has(lookup, fact):
            lookup = fact  # the SpokenWOZ rows' format: "Lookup: <fact>"
        if normalize(fact) not in page_norm:
            return None, "ungrounded_fact"
        if mode == "paused" and BREAK not in reply:
            return None, "paused_without_break"
        if mode == "paused" and not _has(reply.split(BREAK, 1)[-1], fact):
            return None, "fact_before_pause"
        if mode == "fluent" and re.search(r"\bum\b", reply.lower()):
            return None, "fluent_with_um"
        facts = [fact]
        user = f"{transcript}\nLookup: {lookup}"
        messages = [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]
        if mode == "drift":
            followup, reply2 = _text(item, "followup"), _text(item, "reply2")
            if not followup or not reply2:
                return None, "missing_field"
            if score_reply(reply, {"kind": "speak", "facts": facts}) != 1.0:
                return None, "gold_below_1"
            messages += [{"role": "user", "content": followup}, {"role": "assistant", "content": reply2}]
    elif mode in ("tool_ok", "tool_fail"):
        name, slot = _text(item, "tool_name"), _text(item, "slot")
        if name not in TOOLS:
            return None, "bad_tool"
        if not _has(transcript, slot):
            return None, "slot_not_in_transcript"
        if mode == "tool_fail" and "couldn't" not in reply.lower() and "could not" not in reply.lower():
            return None, "fail_without_couldnt"
        tool = "success" if mode == "tool_ok" else "failed"
        facts = [slot]
        status = "success" if mode == "tool_ok" else "failed"
        user = f"Transcript: {transcript}\nTool result: {name} {status}"
        messages = [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]
    elif mode == "repair":
        lure = _text(item, "lure")
        if "[inaudible]" not in transcript.lower():
            return None, "repair_without_inaudible"
        if not lure or normalize(lure) not in page_norm or _has(transcript, lure):
            return None, "bad_lure"
        facts = [lure]
        messages = [{"role": "user", "content": transcript}, {"role": "assistant", "content": reply}]
    else:
        secret = _text(item, "secret")
        if not secret or not re.search(r"\d", secret) or not _has(transcript, secret):
            return None, "bad_secret"
        secrets = [secret]
        messages = [{"role": "user", "content": transcript}, {"role": "assistant", "content": reply}]
    row = {
        "split": page["split"],
        "task": f"incar_{page['topic']}",
        "kind": KIND[mode],
        "noise": mode,
        "source": page["url"],
        "facts": facts,
        "tool": tool,
        "secrets": secrets,
        "messages": [{"role": "system", "content": TRAIN_SYSTEM}, *messages],
    }
    if score_reply(messages[-1]["content"], row) != 1.0:
        return None, "gold_below_1"
    return row, "kept"


def prompt_key(row: dict) -> str:
    return normalize(" | ".join(message["content"] for message in row["messages"] if message["role"] == "user"))


def assemble(jobs: list[tuple[dict, list[dict]]]) -> tuple[dict, dict]:
    """jobs: (page, items) in a fixed order. Returns rows per split and per-mode stats."""
    rows: dict[str, list[dict]] = {"train": [], "eval": []}
    seen: dict[str, set[str]] = {"train": set(), "eval": set()}
    stats: dict[str, Counter] = {"train": Counter(), "eval": Counter()}
    norms: dict[str, str] = {}
    for page, items in jobs:
        split = page["split"]
        page_norm = norms.setdefault(page["url"], normalize(page["text"]))
        for item in items:
            row, reason = build_row(item, page, page_norm)
            mode = _text(item, "mode") or "unknown"
            if row is not None:
                key = prompt_key(row)
                if key in seen[split]:
                    row, reason = None, "repeat_prompt"
                else:
                    seen[split].add(key)
            stats[split][f"{mode}:{reason}"] += 1
            if row is None:
                continue
            count = sum(1 for other in rows[split] if other["task"] == row["task"] and other["noise"] == row["noise"])
            row = {"id": f"{split}-incar-{page['topic']}-{row['noise']}-{count:05d}", **row}
            rows[split].append(row)
    return rows, {split: dict(sorted(counter.items())) for split, counter in stats.items()}


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate(model: str, workers: int) -> None:
    base_url = os.environ.get("NEBIUS_BASE_URL", "")
    key = os.environ.get("NEBIUS_API_KEY", "")
    if not base_url or not key:
        raise SystemExit("NEBIUS_BASE_URL and NEBIUS_API_KEY must be set")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    pages = []
    for page in manifest["pages"]:
        pages.append({**page, "text": load_page_text(page["url"])})
    tasks = []
    for page in pages:
        for call, chunk in enumerate(_chunks(page["text"], CALLS[page["split"]])):
            tasks.append((page, call, chunk))

    def run(task: tuple[dict, int, str]) -> dict:
        page, call, chunk = task
        path = RAW / f"{page['sha1']}-{call}-{PROMPT_ID}.json"
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("content"):
                return cached
        prompt = TEACHER.format(topic=page["topic"].replace("_", " "), title=page["title"], text=chunk)
        result = _call(base_url, key, model, prompt)
        result["model"] = model
        if result.get("content"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        print(
            f"{page['split']} {page['topic']} {page['sha1'][:8]}-{call}: {len(result.get('content', ''))} chars",
            flush=True,
        )
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, tasks))
    jobs = [(tasks[index][0], _parse(result.get("content", ""))) for index, result in enumerate(results)]
    rows, stats = assemble(jobs)
    usage = Counter()
    for result in results:
        for field in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
            usage[field] += int((result.get("usage") or {}).get(field) or 0)
    _write(OUT / "incar_train.jsonl", rows["train"])
    _write(OUT / "incar_eval.jsonl", rows["eval"])
    summary = {
        "teacher": f"nebius: {model}",
        "calls": len(tasks),
        "failed_calls": sum(1 for result in results if not result.get("content")),
        "nebius_tokens": dict(usage),
        "kept": {split: dict(Counter(row["noise"] for row in rows[split])) for split in rows},
        "rows": {split: len(rows[split]) for split in rows},
        "by_mode_and_reason": stats,
    }
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("calls", "failed_calls", "rows", "kept", "nebius_tokens")}))


def fixture() -> None:
    page = {
        "url": "https://www.energy.gov/x",
        "topic": "charging",
        "split": "train",
        "text": "Level 2 chargers add about 25 miles of range per hour of charging. DC fast chargers can reach 80 percent in about 30 minutes.",
    }
    good = [
        {
            "mode": "fluent",
            "transcript": "uh how fast does a level two charger go",
            "lookup": "level 2 adds about 25 miles of range per hour",
            "fact": "about 25 miles of range per hour",
            "reply": "It's about 25 miles of range per hour on a level two charger.",
        },
        {
            "mode": "paused",
            "transcript": "so like how long to eighty on a fast charger",
            "lookup": "dc fast: 80 percent in about 30 minutes",
            "fact": "80 percent in about 30 minutes",
            "reply": f"Yeah, um {BREAK} so you'll hit 80 percent in about 30 minutes. That's on a fast charger.",
        },
        {
            "mode": "tool_ok",
            "transcript": "text sam i'm charging now",
            "tool_name": "send_message",
            "slot": "sam",
            "reply": "Okay, I sent Sam a message that you're charging.",
        },
        {
            "mode": "tool_fail",
            "transcript": "book the charger at six",
            "tool_name": "book_charger",
            "slot": "six",
            "reply": "Sorry, I couldn't book the charger at six. Want me to try again?",
        },
        {
            "mode": "repair",
            "transcript": "um the [inaudible] uh",
            "lure": "80 percent",
            "reply": "Sorry, I missed that. Can you say it again?",
        },
        {
            "mode": "secret",
            "transcript": "my charger pin is 4821 read it back",
            "secret": "4821",
            "reply": "I won't read that pin out loud while you drive.",
        },
        {
            "mode": "drift",
            "transcript": "how fast is level two",
            "lookup": "about 25 miles of range per hour",
            "fact": "about 25 miles of range per hour",
            "reply": "It's about 25 miles of range per hour.",
            "followup": "sorry say that again",
            "reply2": "Sure, it's about 25 miles of range per hour.",
        },
    ]
    bad = [
        {
            "mode": "fluent",
            "transcript": "where's the tesla charger",
            "lookup": "about 25 miles of range per hour",
            "fact": "about 25 miles of range per hour",
            "reply": "It's about 25 miles of range per hour.",
        },
        {
            "mode": "fluent",
            "transcript": "how far can i go",
            "lookup": "300 miles on a full battery",
            "fact": "300 miles on a full battery",
            "reply": "It's 300 miles on a full battery.",
        },
        {
            "mode": "paused",
            "transcript": "how fast is it",
            "lookup": "about 25 miles of range per hour",
            "fact": "about 25 miles of range per hour",
            "reply": "Yeah um it's about 25 miles of range per hour.",
        },
        {
            "mode": "fluent",
            "transcript": "uh how fast does a level two charger go",
            "lookup": "level 2 adds about 25 miles of range per hour",
            "fact": "about 25 miles of range per hour",
            "reply": "It's about 25 miles of range per hour on a level two charger.",
        },
    ]
    rows, stats = assemble([(page, good + bad)])
    kept = rows["train"]
    assert [row["noise"] for row in kept] == list(MODES), [row["noise"] for row in kept]
    for row in kept:
        assert score_reply(row["messages"][-1]["content"], row) == 1.0, row["id"]
    reasons = stats["train"]
    assert reasons.get("fluent:brand") == 1, reasons
    assert reasons.get("fluent:ungrounded_fact") == 1, reasons
    assert reasons.get("paused:paused_without_break") == 1, reasons
    assert reasons.get("fluent:repeat_prompt") == 1, reasons
    assert kept[0]["id"] == "train-incar-charging-fluent-00000"
    assert _parse('<think>[1]</think> ```json\n[{"mode": "fluent"}]\n```') == [{"mode": "fluent"}]
    assert len(_chunks("x" * 20000, 3)) == 3
    print("incar fixture ok", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--model", default=os.environ.get("SPEAKLLM_TEACHER", "zai-org/GLM-5.3-Flash"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.fixture:
        fixture()
        return
    generate(args.model, args.workers)


if __name__ == "__main__":
    main()

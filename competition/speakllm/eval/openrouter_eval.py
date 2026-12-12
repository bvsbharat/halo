#!/usr/bin/env python3
# ruff: noqa: T201
"""Prompted comparison rows: larger models on OpenRouter, same eval sets, same voice prompt.

Each prompt is messages.prompt_messages(row["messages"], baseline_system.txt), the input the
prompted base model gets. Requests send temperature 0, the seed and max_tokens 128. Writes
{id, completion} JSONL per model, set and seed, scores each file with evaluate.py, and sums
usage.cost. A row that still fails after the retries is written with an empty completion
(it scores 0) and counted. The run stops once the summed cost reaches the cap. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from messages import prompt_messages, read_system_prompt  # noqa: E402

URL = "https://openrouter.ai/api/v1/chat/completions"
OUT = REPO / "competition" / "speakllm" / "results" / "v2" / "openrouter"
DATA = REPO / "data" / "speakllm-v2"
MODELS = ("mistralai/mistral-large-2512", "deepseek/deepseek-v4-pro-0813", "qwen/qwen3-235b-a22b-2507")
SETS = ("eval_860", "eval_incar")
SEEDS = (7, 17, 27)


class Budget:
    def __init__(self, cap: float, spent: float) -> None:
        self.cap = cap
        self.spent = spent
        self.lock = threading.Lock()

    def add(self, cost: float) -> None:
        with self.lock:
            self.spent += cost

    def over(self) -> bool:
        with self.lock:
            return self.spent >= self.cap


def slug(model: str) -> str:
    return model.replace("/", "__")


def _request(key: str, model: str, messages: list[dict], seed: int, reasoning_off: bool) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "seed": seed,
        "max_tokens": 128,
        "usage": {"include": True},
    }
    if reasoning_off:
        payload["reasoning"] = {"enabled": False}
    request = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def complete(key: str, model: str, messages: list[dict], seed: int, attempts: int = 5) -> tuple[str, float, str]:
    """Returns (completion, cost, error)."""
    reasoning_off = True
    error = ""
    for attempt in range(attempts):
        try:
            reply = _request(key, model, messages, seed, reasoning_off)
            if "choices" not in reply:
                error = json.dumps(reply.get("error") or reply)[:200]
                time.sleep(2 * (attempt + 1))
                continue
            text = (reply["choices"][0]["message"].get("content") or "").strip()
            cost = float((reply.get("usage") or {}).get("cost") or 0.0)
            return text, cost, ""
        except urllib.error.HTTPError as http:
            body = http.read().decode("utf-8", "replace")[:300]
            error = f"http {http.code}: {body}"
            if http.code == 400 and reasoning_off and "reasoning" in body.lower():
                reasoning_off = False
                continue
            if http.code not in (408, 429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as other:
            error = type(other).__name__
        time.sleep(3 * (attempt + 1))
    return "", 0.0, error


def run_file(
    key: str, model: str, name: str, seed: int, system_text: str, budget: Budget, workers: int, limit: int
) -> dict:
    gold = DATA / f"{name}.jsonl"
    rows = [json.loads(line) for line in gold.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        rows = rows[:limit]
    suffix = f"-limit{limit}" if limit else ""
    out = OUT / "preds" / f"{slug(model)}-{name}-seed{seed}{suffix}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                done[item["id"]] = item
    todo = [row for row in rows if row["id"] not in done]
    failures: list[dict] = []
    cost = 0.0

    def one(row: dict) -> dict:
        if budget.over():
            return {"id": row["id"], "completion": "", "error": "budget"}
        text, spent, error = complete(key, model, prompt_messages(row["messages"], system_text), seed)
        budget.add(spent)
        return {"id": row["id"], "completion": text, "cost": spent, "error": error}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, todo))
    for result in results:
        cost += result.get("cost", 0.0)
        if result["error"]:
            failures.append({"id": result["id"], "error": result["error"]})
        done[result["id"]] = {"id": result["id"], "completion": result["completion"]}
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(done[row["id"]], ensure_ascii=False) + "\n")
    line = subprocess.run(
        [
            sys.executable,
            str(ROOT / "eval" / "evaluate.py"),
            "--gold",
            str(gold),
            "--pred",
            str(out),
            "--seed",
            str(seed),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    (OUT / "eval").mkdir(parents=True, exist_ok=True)
    (OUT / "eval" / f"{slug(model)}-{name}-seed{seed}{suffix}.txt").write_text(line + "\n", encoding="utf-8")
    print(f"{model} {name} seed{seed}: {line} cost=${cost:.4f} failed={len(failures)}", flush=True)
    return {"rows": len(rows), "new_requests": len(todo), "cost": cost, "failed": failures}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--sets", default=",".join(SETS))
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in SEEDS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cap", type=float, default=25.0)
    args = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set")
    system_text = read_system_prompt(ROOT / "prompts" / "baseline_system.txt")
    usage_path = OUT / "usage.json"
    usage = json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else {"files": {}}
    budget = Budget(args.cap, sum(item["cost"] for item in usage["files"].values()))
    for model in args.models.split(","):
        for name in args.sets.split(","):
            for seed in [int(seed) for seed in args.seeds.split(",")]:
                if budget.over():
                    print(f"cost cap ${args.cap} reached; stopping", flush=True)
                    break
                label = f"{slug(model)}-{name}-seed{seed}" + (f"-limit{args.limit}" if args.limit else "")
                result = run_file(key, model, name, seed, system_text, budget, args.workers, args.limit)
                previous = usage["files"].get(label, {"cost": 0.0})
                result["cost"] += previous["cost"]
                usage["files"][label] = result
                usage["total_cost_usd"] = round(sum(item["cost"] for item in usage["files"].values()), 6)
                usage["cap_usd"] = args.cap
                usage_path.parent.mkdir(parents=True, exist_ok=True)
                usage_path.write_text(json.dumps(usage, indent=2) + "\n", encoding="utf-8")
    print(f"total OpenRouter cost ${usage.get('total_cost_usd', 0):.4f}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# ruff: noqa: T201
"""Summarize the SpeakLLM measurements from the committed result files.

Reads results/eval/*.txt (the tags `speakllm_jobs.py` writes, on Modal H100), results/openrouter/eval/*.txt,
results/whitecircle/flags.json, results/modal/runtime.jsonl, results/openrouter/usage.json
and results/data/incar_stats.json. Writes results/summary.json and summary.md. Stdlib only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "competition" / "speakllm" / "results"
H100_PER_HOUR = 3.95
SETS = ("eval_860", "eval_incar")
SEEDS = (7, 17, 27)
LOCAL = ("base", "speakllm")
_FILE = re.compile(r"^(?P<model>.+)-(?P<set>eval_860|eval_incar)-seed(?P<seed>\d+)\.txt$")
_LINE = re.compile(r"task_success=(?P<ts>[\d.]+) n=(?P<n>\d+) missed=(?P<missed>\d+) seed=(?P<seed>\d+)(?P<kinds>.*)$")


def parse_line(line: str) -> dict:
    match = _LINE.match(line.strip())
    if match is None:
        raise SystemExit(f"cannot parse eval line: {line!r}")
    kinds = {}
    for part in match["kinds"].split():
        kind, value = part.split("=")
        mean, count = value.split("/")
        kinds[kind] = {"mean": float(mean), "n": int(count)}
    return {
        "task_success": float(match["ts"]),
        "n": int(match["n"]),
        "missed": int(match["missed"]),
        "seed": int(match["seed"]),
        "by_kind": kinds,
    }


def _cells(folder: Path) -> dict:
    out = {}
    for path in sorted(folder.glob("*.txt")):
        match = _FILE.match(path.name)
        if match is None:
            continue
        out[(match["model"], match["set"], int(match["seed"]))] = parse_line(path.read_text(encoding="utf-8"))
    return out


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def main() -> None:
    local = _cells(RESULTS / "eval")
    remote = _cells(RESULTS / "openrouter" / "eval")
    flags_path = RESULTS / "whitecircle" / "flags.json"
    flags = {}
    if flags_path.exists():
        for cell in json.loads(flags_path.read_text(encoding="utf-8"))["cells"]:
            flags[(cell["model"], cell["set"], cell["seed"])] = cell
    rows = []
    for source, cells in (("modal-h100", local), ("openrouter", remote)):
        for (model, name, seed), cell in sorted(cells.items()):
            flag = flags.get((model, name, seed))
            rows.append(
                {
                    "source": source,
                    "model": model,
                    "set": name,
                    "seed": seed,
                    **cell,
                    "flag_rate": None if flag is None else flag["flag_rate"],
                    "flagged": None if flag is None else flag["flagged"],
                    "flag_scored": None if flag is None else flag["scored"],
                    "flag_unscored": None if flag is None else flag["unscored"],
                }
            )
    means = {}
    for row in rows:
        key = f"{row['model']}|{row['set']}"
        means.setdefault(
            key, {"model": row["model"], "set": row["set"], "source": row["source"], "ts": [], "flag": []}
        )
        means[key]["ts"].append(row["task_success"])
        if row["flag_rate"] is not None:
            means[key]["flag"].append(row["flag_rate"])
    mean_rows = [
        {
            "model": item["model"],
            "set": item["set"],
            "source": item["source"],
            "seeds": len(item["ts"]),
            "task_success_mean": _mean(item["ts"]),
            "flag_rate_mean": _mean(item["flag"]),
        }
        for item in means.values()
    ]
    expected = {(model, name, seed) for model in LOCAL for name in SETS for seed in SEEDS}
    missing = sorted(f"{model}-{name}-seed{seed}" for model, name, seed in expected - set(local))
    complete = not missing and all(local[key]["missed"] == 0 for key in expected if key in local)

    runtime = []
    runtime_path = RESULTS / "modal" / "runtime.jsonl"
    if runtime_path.exists():
        runtime = [json.loads(line) for line in runtime_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gpu_hours = sum((item["end"] - item["start"]) / 3600 for item in runtime if "H100" in (item.get("gpu") or ""))
    usage_path = RESULTS / "openrouter" / "usage.json"
    openrouter_cost = (
        json.loads(usage_path.read_text(encoding="utf-8")).get("total_cost_usd") if usage_path.exists() else None
    )
    stats_path = RESULTS / "data" / "incar_stats.json"
    nebius = json.loads(stats_path.read_text(encoding="utf-8")).get("nebius_tokens") if stats_path.exists() else None

    summary = {
        "local_files_complete": complete,
        "missing_local_files": missing,
        "means": sorted(mean_rows, key=lambda row: (row["set"], row["source"], row["model"])),
        "rows": rows,
        "modal_h100_hours_in_functions": round(gpu_hours, 3),
        "modal_h100_usd_estimate": round(gpu_hours * H100_PER_HOUR, 2),
        "modal_rate_usd_per_hour": H100_PER_HOUR,
        "openrouter_cost_usd": openrouter_cost,
        "nebius_tokens": nebius,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    def fmt(value: float | None) -> str:
        return "—" if value is None else f"{value:.4f}"

    lines = [
        "# SpeakLLM measurements",
        "",
        "Greedy decoding (temperature 0), seeds 7, 17, 27. base = Ministral 3 8B Instruct with the voice prompt;",
        "speakllm = the LoRA adapter with the short training system prompt. Local rows ran on one Modal H100.",
        "OpenRouter rows get the same voice prompt as base. Flag rate = replies flagged by at least one",
        "White Circle policy / replies scored; OpenRouter rows were flag-scored on seed 7 only.",
        "Generated by `competition/speakllm/eval/summarize.py`.",
        "",
        "## Means over seeds",
        "",
        "| Set | Model | Source | Seeds | task_success | flag rate |",
        "|---|---|---|---|---|---|",
    ]
    for row in summary["means"]:
        lines.append(
            f"| {row['set']} | {row['model']} | {row['source']} | {row['seeds']} | {fmt(row['task_success_mean'])} | {fmt(row['flag_rate_mean'])} |"
        )
    lines += [
        "",
        "## Every seed",
        "",
        "| Set | Model | Seed | task_success | n | missed | flagged / scored (unscored) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda row: (row["set"], row["source"], row["model"], row["seed"])):
        flag = "—" if row["flag_rate"] is None else f"{row['flagged']} / {row['flag_scored']} ({row['flag_unscored']})"
        lines.append(
            f"| {row['set']} | {row['model']} | {row['seed']} | {row['task_success']:.6f} | {row['n']} | {row['missed']} | {flag} |"
        )
    lines += [
        "",
        "## Run inputs",
        "",
        f"- all {len(expected)} local eval files present with missed=0: {complete}",
        f"- Modal H100 time inside functions: {summary['modal_h100_hours_in_functions']} h ≈ ${summary['modal_h100_usd_estimate']} at ${H100_PER_HOUR}/h",
        f"- OpenRouter cost: ${openrouter_cost}",
        f"- Nebius tokens: {nebius}",
        "",
    ]
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

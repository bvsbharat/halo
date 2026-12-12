#!/usr/bin/env python3
"""Greedy SpeakLLM completions. Run with the Halo image's python, on one GPU.

Writes JSONL of {id, completion}. --system-prompt replaces the system turn
(the long prompt-only baseline). --adapter loads a LoRA (local directory or Hub repo ID) on the base.
Temperature is 0. The seed is set even so, and three seeds are run by eval_seeds.sh.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from messages import prompt_messages, read_system_prompt  # noqa: E402

MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_policy(model_id: str, adapter: str | None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from halo.model_loading.dtype import configure_float32_matmul_precision
    from halo.model_loading.finalization import finalize_loaded_model

    if not torch.cuda.is_available():
        raise SystemExit("predict needs a CUDA GPU. Run it inside the Halo image.")
    configure_float32_matmul_precision()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    finalize_loaded_model(model)
    return model, processor


def _complete(model, processor, messages: list[dict], max_new_tokens: int) -> str:
    import torch

    tokenizer = getattr(processor, "tokenizer", processor)
    encoded = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    encoded = {key: value.to(model.device) for key, value in encoded.items() if hasattr(value, "to")}
    prompt_len = encoded["input_ids"].shape[-1]
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    new_tokens = generated[0, prompt_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--system-prompt", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    import random

    import torch

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    system_text = read_system_prompt(args.system_prompt)
    rows = _load_jsonl(args.gold)
    if args.limit is not None:
        rows = rows[: args.limit]
    model, processor = _load_policy(args.model, args.adapter)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows, start=1):
            messages = prompt_messages(row["messages"], system_text)
            completion = _complete(model, processor, messages, args.max_new_tokens)
            handle.write(json.dumps({"id": row["id"], "completion": completion}, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{index}/{len(rows)} {row['id']}", flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

"""Prompt rows for SpeakLLM generation. No torch.

The last assistant turn is the gold label and is not part of the prompt.
Earlier assistant turns stay, so a drift row still has its history.
"""

from __future__ import annotations

from pathlib import Path

from schema import TRAIN_SYSTEM


def prompt_messages(messages: list[dict], system_text: str | None = None) -> list[dict]:
    kept = list(messages)
    if kept and kept[-1].get("role") == "assistant":
        kept = kept[:-1]
    if system_text is None:
        return kept
    rest = [message for message in kept if message.get("role") != "system"]
    return [{"role": "system", "content": system_text.strip()}, *rest]


def read_system_prompt(path: Path | None) -> str | None:
    if path is None:
        return None
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"system prompt {path} is empty")
    return text


def _check() -> None:
    root = Path(__file__).resolve().parent
    baseline = read_system_prompt(root / "prompts" / "baseline_system.txt")
    assert baseline is not None
    assert baseline != TRAIN_SYSTEM
    drift = [
        {"role": "system", "content": TRAIN_SYSTEM},
        {"role": "user", "content": "where is the package\nLookup: gate b12"},
        {"role": "assistant", "content": "Yeah, the code is gate b12."},
        {"role": "user", "content": "one more time"},
        {"role": "assistant", "content": "It's still gate b12."},
    ]
    trained = prompt_messages(drift)
    assert [message["role"] for message in trained] == ["system", "user", "assistant", "user"]
    assert trained[0]["content"] == TRAIN_SYSTEM
    swapped = prompt_messages(drift, baseline)
    assert swapped[0]["content"] == baseline
    assert swapped[-1]["role"] == "user"
    assert all(message["role"] != "assistant" or "gate b12" in message["content"] for message in swapped)
    print("messages ok")


if __name__ == "__main__":
    _check()

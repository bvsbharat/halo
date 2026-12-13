#!/usr/bin/env python3
"""Publish SpeakLLM model card + static Hugging Face Space (free tier).

Gradio Spaces need HF PRO. Sources for a GPU Gradio demo stay in ./space/.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, create_repo

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[2]
WRITEUP = REPO_ROOT / "competition" / "speakllm" / "writeup"
MODEL_CARD = ROOT / "MODEL_CARD.md"
CHART = ROOT / "speakllm_benchmark.png"
STATIC_README = ROOT / "space-static" / "README.md"

USER = "BharatBvs"
MODEL_REPO = f"{USER}/SpeakLLM-3-8B-Instruct"
SPACE_REPO = f"{USER}/SpeakLLM"


def main() -> None:
    api = HfApi()
    print(f"logged in as {api.whoami()['name']}")

    create_repo(MODEL_REPO, repo_type="model", exist_ok=True, private=False)
    create_repo(
        SPACE_REPO,
        repo_type="space",
        exist_ok=True,
        private=False,
        space_sdk="static",
    )

    api.upload_file(
        path_or_fileobj=str(MODEL_CARD),
        path_in_repo="README.md",
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message="SpeakLLM model card for Halo Competition ft-mistral",
    )
    api.upload_file(
        path_or_fileobj=str(CHART),
        path_in_repo=CHART.name,
        repo_id=MODEL_REPO,
        repo_type="model",
        commit_message="SpeakLLM benchmark chart",
    )
    print(f"model -> https://huggingface.co/{MODEL_REPO}")

    subprocess.run(["npm", "run", "build"], cwd=str(WRITEUP), check=True)
    dist = WRITEUP / "dist"
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "site"
        shutil.copytree(dist, dest)
        shutil.copy2(STATIC_README, dest / "README.md")
        # Hub static Spaces serve from repo root; keep assets paths as Vite built them.
        api.upload_folder(
            folder_path=str(dest),
            repo_id=SPACE_REPO,
            repo_type="space",
            commit_message="Publish SpeakLLM static writeup Space",
            delete_patterns=["assets/*"],
        )
    print(f"space -> https://huggingface.co/spaces/{SPACE_REPO}")
    print("Gradio live demo sources: competition/speakllm/hf/space/ (needs HF PRO GPU).")


if __name__ == "__main__":
    main()

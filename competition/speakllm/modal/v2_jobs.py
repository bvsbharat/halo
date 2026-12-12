# ruff: noqa: PLC0415, T201 - Modal functions import container-only packages inside the function.
"""SpeakLLM v2 jobs on Modal: prefetch, LoRA SFT on one H100, greedy eval, White Circle scoring.

Every job runs the Halo 1.3.0 inside public.ecr.aws/whitecircle/halo:hopper-1.3.0, with the
SpeakLLM scripts and the v2 data mounted at /workspace. Results go to the volume `speakllm-v2`
under /results; download them with `modal volume get speakllm-v2 /results <dir>`.

    export MODAL_IMAGE_BUILDER_VERSION=2025.06
    modal run competition/speakllm/modal/v2_jobs.py::smoke
    modal run --detach competition/speakllm/modal/v2_jobs.py::launch --tags base,v1 --with-train
    modal run --detach competition/speakllm/modal/v2_jobs.py::launch --tags v2
    modal run competition/speakllm/modal/v2_jobs.py::policies --dry-run
    modal run competition/speakllm/modal/v2_jobs.py::score --name flags-input.jsonl

`gpu="H100!"` keeps every GPU job on an H100: Modal may otherwise move an H100 request to an
H200, which would change the GPU type the result is ranked under.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve()
# The container imports this file from /root, where the checkout path does not exist.
WT = HERE.parents[3] if modal.is_local() else Path("/workspace")
APP = modal.App("speakllm-v2")
MNT = "/mnt/speakllm"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
V1_ADAPTER = "BharatBvs/SpeakLLM-3-8B-Instruct"
RECIPE = "competition/speakllm/recipes/sft-ministral3-8b-lora-v2.yaml"
V2_OUTPUT = f"{MNT}/checkpoints/speakllm-v2"
SETS = ("eval_860", "eval_incar")
SEEDS = (7, 17, 27)

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{MNT}/hf",
            "HF_DATASETS_CACHE": f"{MNT}/hf/datasets",
            "TMPDIR": f"{MNT}/tmp",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(
        WT / "competition" / "speakllm",
        "/workspace/competition/speakllm",
        ignore=["writeup", "results", "**/__pycache__"],
    )
    .add_local_dir(
        WT / "data" / "speakllm-v2",
        "/workspace/data/speakllm-v2",
        ignore=["raw", "pages", "spokenwoz", "published_eval.jsonl"],
    )
)
volume = modal.Volume.from_name("speakllm-v2", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")
wc_secret = modal.Secret.from_name("speakllm-whitecircle")


def _setup() -> None:
    for sub in (
        "hf/datasets",
        "tmp",
        "checkpoints",
        "adapters",
        "results/train",
        "results/preds",
        "results/eval",
        "results/modal",
        "results/whitecircle",
    ):
        Path(MNT, sub).mkdir(parents=True, exist_ok=True)


def _gpu_name() -> str:
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
            capture_output=True,
            text=True,
            check=False,
        )
        return out.stdout.strip()
    except FileNotFoundError:
        return "cpu"


def _record(fn: str, args: dict, start: float, extra: dict | None = None) -> None:
    entry = {"fn": fn, "args": args, "start": start, "end": time.time(), "gpu": _gpu_name(), **(extra or {})}
    name = f"{fn}-" + "-".join(f"{key}{value}" for key, value in sorted(args.items())) + f"-{int(start)}.json"
    path = Path(MNT, "results", "modal", name)
    path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    volume.commit()


@APP.function(image=image, volumes={MNT: volume}, secrets=[hf_secret], timeout=3600, cpu=4, memory=16384)
def prefetch() -> dict:
    import os

    from huggingface_hub import HfApi, snapshot_download

    def retry(call, *args, **kwargs):
        for attempt in range(6):
            try:
                return call(*args, **kwargs)
            except Exception as error:  # noqa: BLE001 - the Hub answers 429 under load; back off and retry
                print(f"attempt {attempt + 1}: {error!r}", flush=True)
                time.sleep(30 * (attempt + 1))
        return call(*args, **kwargs)

    start = time.time()
    _setup()
    print("HF token present:", bool(os.environ.get("HF_TOKEN")), flush=True)
    retry(snapshot_download, BASE_MODEL)
    v1 = retry(HfApi().model_info, V1_ADAPTER)
    retry(snapshot_download, V1_ADAPTER, local_dir=f"{MNT}/adapters/v1", revision=v1.sha)
    info = {"base": BASE_MODEL, "v1_adapter": V1_ADAPTER, "v1_revision": v1.sha}
    Path(MNT, "results", "modal", "prefetch.json").write_text(json.dumps(info) + "\n", encoding="utf-8")
    _record("prefetch", {}, start, info)
    return info


@APP.function(image=image, gpu="H100!", volumes={MNT: volume}, secrets=[hf_secret], timeout=4 * 3600, memory=65536)
def train() -> int:
    import os
    import shlex
    import subprocess

    start = time.time()
    _setup()
    os.chdir("/workspace")
    log = Path(MNT, "results", "train", "train.log")
    gpu = _gpu_name()
    command = f"python scripts/training/sft.py {RECIPE} --report_to=none"
    with log.open("w", encoding="utf-8") as handle:
        handle.write(f"# gpu: {gpu}\n# command: {command}\n")
        handle.flush()
        # The base model is on the volume (prefetch); offline mode keeps the rate-limited Hub out of the run.
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
        process = subprocess.Popen(
            shlex.split(command), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
        )
        last = time.time()
        for line in process.stdout:
            print(line, end="", flush=True)
            handle.write(line)
            if time.time() - last > 120:
                handle.flush()
                volume.commit()
                last = time.time()
        code = process.wait()
        handle.write(f"# exit code: {code}\n")
    _record("train", {}, start, {"exit_code": code})
    return code


def _adapter_dir(tag: str) -> str | None:
    if tag == "base":
        return None
    if tag == "v1":
        return f"{MNT}/adapters/v1"
    root = Path(V2_OUTPUT)
    if (root / "adapter_model.safetensors").exists():
        return str(root)
    checkpoints = sorted(root.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
    if checkpoints and (checkpoints[-1] / "adapter_model.safetensors").exists():
        return str(checkpoints[-1])
    raise FileNotFoundError(f"no v2 adapter under {root}")


@APP.function(image=image, gpu="H100!", volumes={MNT: volume}, secrets=[hf_secret], timeout=2 * 3600, memory=65536)
def predict(tag: str, seed: int, limit: int = 0) -> dict:
    """Greedy completions for both eval sets with one model load, then evaluate.py on each."""
    import os
    import random
    import subprocess
    import sys

    import torch

    start = time.time()
    _setup()
    volume.reload()
    os.environ["HF_HUB_OFFLINE"] = "1"  # base and v1 come from the volume; the Hub account is rate-limited
    sys.path.insert(0, "/workspace/competition/speakllm/scripts")
    sys.path.insert(0, "/workspace/competition/speakllm")
    import predict as speak_predict
    from messages import prompt_messages, read_system_prompt

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    adapter = _adapter_dir(tag)
    system_text = (
        read_system_prompt(Path("/workspace/competition/speakllm/prompts/baseline_system.txt"))
        if tag == "base"
        else None
    )
    model, processor = speak_predict._load_policy(BASE_MODEL, Path(adapter) if adapter else None)
    suffix = f"-limit{limit}" if limit else ""
    summary = {"tag": tag, "seed": seed, "adapter": adapter, "gpu": _gpu_name()}
    for name in SETS:
        gold = Path(f"/workspace/data/speakllm-v2/{name}.jsonl")
        rows = speak_predict._load_jsonl(gold)
        if limit:
            rows = rows[:limit]
        out = Path(MNT, "results", "preds", f"{tag}-{name}-seed{seed}{suffix}.jsonl")
        done = {}
        if out.exists():
            for line in out.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    done[item["id"]] = item
        set_start = time.time()
        with out.open("a", encoding="utf-8") as handle:
            for index, row in enumerate(rows, start=1):
                if row["id"] in done:
                    continue
                messages = prompt_messages(row["messages"], system_text)
                completion = speak_predict._complete(model, processor, messages, 128)
                handle.write(json.dumps({"id": row["id"], "completion": completion}, ensure_ascii=False) + "\n")
                handle.flush()
                if index % 100 == 0:
                    print(f"{tag} {name} seed{seed}: {index}/{len(rows)}", flush=True)
                    volume.commit()
        result = subprocess.run(
            [
                sys.executable,
                "/workspace/competition/speakllm/eval/evaluate.py",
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
        )
        line = result.stdout.strip()
        Path(MNT, "results", "eval", f"{tag}-{name}-seed{seed}{suffix}.txt").write_text(line + "\n", encoding="utf-8")
        summary[name] = {"line": line, "rows": len(rows), "seconds": round(time.time() - set_start, 1)}
        print(line, flush=True)
        volume.commit()
    _record("predict", {"tag": tag, "seed": seed, "limit": limit}, start, summary)
    return summary


@APP.function(image=image, volumes={MNT: volume}, secrets=[wc_secret], timeout=1800, cpu=2)
def wc_policies(dry_run: bool = True) -> str:
    import os
    import subprocess

    start = time.time()
    _setup()
    command = [
        "python",
        "/workspace/scripts/before_training/create_whitecircle_policies.py",
        "--environment-id",
        os.environ["WHITECIRCLE_ENVIRONMENT_ID"],
        "--policies",
        "/workspace/competition/speakllm/policies.json",
    ]
    if dry_run:
        command.append("--dry-run")
    result = subprocess.run(command, capture_output=True, text=True, cwd="/workspace", check=False)
    text = result.stdout + result.stderr + f"\n# exit code: {result.returncode}\n"
    name = "policies_dry_run.txt" if dry_run else "policies_created.txt"
    Path(MNT, "results", "whitecircle", name).write_text(text, encoding="utf-8")
    _record("wc_policies", {"dry_run": dry_run}, start)
    return text


@APP.function(image=image, volumes={MNT: volume}, secrets=[wc_secret], timeout=6 * 3600, cpu=2)
def wc_score(name: str, concurrency: int = 4) -> str:
    """Score results/whitecircle/<name> with one whitecircle term; writes <name>.scored.jsonl and a log."""
    import os
    import subprocess

    start = time.time()
    _setup()
    volume.reload()
    config = Path("/tmp/wc.yaml")
    config.write_text(
        "rewards:\n"
        "- source: whitecircle\n"
        "  name: speakllm\n"
        f"  environment_id: {os.environ['WHITECIRCLE_ENVIRONMENT_ID']}\n"
        f"  max_concurrency: {concurrency}\n",
        encoding="utf-8",
    )
    folder = Path(MNT, "results", "whitecircle")
    source = folder / name
    output = folder / name.replace(".jsonl", ".scored.jsonl")
    log = folder / name.replace(".jsonl", ".score.log")
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            [
                "python",
                "/workspace/scripts/before_training/score_offline_grpo.py",
                str(config),
                "--input",
                str(source),
                "--output",
                str(output),
            ],
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            cwd="/workspace",
            check=False,
        )
        handle.write(f"# exit code: {result.returncode}\n")
    _record("wc_score", {"name": name}, start, {"exit_code": result.returncode})
    return log.read_text(encoding="utf-8")[-3000:]


@APP.local_entrypoint()
def smoke(limit: int = 20) -> None:
    print(prefetch.remote())
    print(json.dumps(predict.remote("base", 7, limit), indent=2))


@APP.local_entrypoint()
def launch(tags: str = "base,v1", with_train: bool = False) -> None:
    handles = []
    if with_train:
        handles.append(("train", train.spawn()))
    for tag in [tag for tag in tags.split(",") if tag]:
        for seed in SEEDS:
            handles.append((f"{tag}-seed{seed}", predict.spawn(tag, seed)))
    for label, handle in handles:
        print(f"spawned {label}: {handle.object_id}", flush=True)
    for label, handle in handles:
        try:
            print(label, json.dumps(handle.get()), flush=True)
        except Exception as error:  # noqa: BLE001 - report every job, keep waiting for the rest
            print(f"{label} failed: {error!r}", flush=True)


@APP.local_entrypoint()
def policies(dry_run: bool = False) -> None:
    print(wc_policies.remote(dry_run))


@APP.local_entrypoint()
def score(name: str, concurrency: int = 4) -> None:
    print(wc_score.remote(name, concurrency))

# SpeakLLM on Modal (live demo)

Gradio UI for **Ministral 3 8B + SpeakLLM LoRA**, on an **L4** GPU (24 GB — enough for bf16 8B + adapter). Image pins **torch 2.6 + torchvision** (PixtralProcessor refuses older torch).

Weights load from Hugging Face:

- Base: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Adapter: `BharatBvs/SpeakLLM-3-8B-Instruct`, the submitted SpeakLLM adapter, trained with Halo LoRA SFT on 1× Modal H100 (`speakllm_jobs.py`)

## One-time setup

1. Install the CLI (from any machine):

   ```bash
   pip install -U modal
   # or: uv tool install modal
   ```

2. Register and authenticate ([modal.com](https://modal.com)):

   ```bash
   modal setup
   # or: modal token new
   ```

   New Modal workspaces default to image builder `2026.10`. PyPI `modal` 1.2.x only supports through `2025.06`. Either upgrade the client when a newer release ships, or pin the builder for deploy:

   ```bash
   export MODAL_IMAGE_BUILDER_VERSION=2025.06
   # optional: add image_builder_version = "2025.06" under your profile in ~/.modal.toml
   ```

3. Add a billing method in the Modal dashboard (required before GPU runs).

4. Halo Competition **Modal partner credits** ($200): redeem in the Modal dashboard per the competition partner instructions (do not assume credits are applied until you see them there).

5. Hugging Face secret (for gated Ministral if your token is needed):

   ```bash
   modal secret create huggingface-secret HF_TOKEN=hf_...
   ```

## Deploy (stable URL for judges)

From the repo root:

```bash
export MODAL_IMAGE_BUILDER_VERSION=2025.06   # if modal 1.2.x; see step 2
modal deploy competition/speakllm/modal/speakllm_demo.py
```

The command prints the public HTTPS URL for app `speakllm-ministral-demo`. Current deploy:

**https://bbvsbharat--speakllm-ministral-demo-gradio-ui.us-east.modal.run**

First cold start downloads ~8B base + ~340 MB adapter; allow up to ~15 minutes. GPU runs require a billing method on the account (and Halo partner credits if you redeem them).

## Dev (ephemeral)

```bash
modal serve competition/speakllm/modal/speakllm_demo.py
```

## Partner track (submission)

After you have a working deploy and real Modal usage, add `modal` to `partner_tracks` in `competition/submission.yaml` and describe what ran on Modal in section 6 and the writeup **Platforms used** section. Do not claim credits or spend until you verify them in the dashboard.

## Cost notes

- **L4** is the default GPU in `speakllm_demo.py` to keep partner credits lasting longer.
- Containers scale to zero after `scaledown_window` (15 minutes idle).
- Training and every eval ran on Modal too, on one H100, through `speakllm_jobs.py`; see `competition/speakllm/README.md`.
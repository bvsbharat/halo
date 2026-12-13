---
title: SpeakLLM
emoji: 🎙️
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
license: cc-by-nc-4.0
short_description: Voice-agent LoRA demo for Ministral 3 8B
models:
  - mistralai/Ministral-3-8B-Instruct-2512-BF16
  - BharatBvs/SpeakLLM-3-8B-Instruct
tags:
  - speakllm
  - voice-agent
  - halo-competition
  - lora
---
# SpeakLLM Space (Gradio)

Gradio sources for a GPU demo of
[`BharatBvs/SpeakLLM-3-8B-Instruct`](https://huggingface.co/BharatBvs/SpeakLLM-3-8B-Instruct), a LoRA
adapter for Ministral 3 8B Instruct trained with Halo LoRA SFT on 1× Modal H100. The deployed demo runs on
Modal from `competition/speakllm/modal/speakllm_demo.py`; this folder is the same UI for a Space with a GPU.

- Measured: `task_success` 0.332558 for the base model with a voice prompt and 0.986047 for SpeakLLM on 860
  held-out phone-call turns; 0.195531 and 0.921788 on 358 held-out in-car turns (seeds 7, 17, 27, Modal H100).
- Writeup: https://huggingface.co/spaces/BharatBvs/SpeakLLM
- Live voice demo: https://speaking-coach-web.vercel.app/
- Code: https://github.com/bvsbharat/halo/tree/work/competition/speakllm
- Team lead: @bvsbharat

Made for the White Circle Halo Competition. Without a GPU, the example replies still show the target style.

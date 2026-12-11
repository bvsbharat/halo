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
  - BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA
tags:
  - speakllm
  - voice-agent
  - halo-competition
  - lora
---

# SpeakLLM Space

Try the SpeakLLM voice-agent LoRA on Ministral 3 8B Instruct.

- **Track:** Halo Competition `ft-mistral`
- **Measured:** baseline `task_success` 0.331395 → adapter 0.993023 (n=860, RTX 6000 PRO)
- **Team lead:** @bvsbharat
- **Model card:** https://huggingface.co/BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA
- **Code:** https://github.com/bvsbharat/halo/tree/work/competition/speakllm

This Space is for the White Circle Halo Competition.

Live generation needs GPU hardware on the Space (or run the model card snippet locally).
Without a GPU, example replies still illustrate the target style.

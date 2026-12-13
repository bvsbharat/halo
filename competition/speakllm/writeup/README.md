# SpeakLLM writeup (React + Vite)

Source of the writeup Space https://huggingface.co/spaces/BharatBvs/SpeakLLM for
[`BharatBvs/SpeakLLM-3-8B-Instruct`](https://huggingface.co/BharatBvs/SpeakLLM-3-8B-Instruct), trained with
Halo LoRA SFT on 1× Modal H100. Every number in `src/data.ts` is copied from
`competition/speakllm/results/summary.json`.

## Build

```bash
cd competition/speakllm/writeup
npm install
npm run build      # writes dist/
```

## Publish

`python3 competition/speakllm/hf/publish_space.py` builds `dist/`, adds `hf/space-static/README.md` and uploads
the folder to the Space, replacing the old `assets/*`. Edit `src/data.ts` only when a new measured result file
replaces these numbers.

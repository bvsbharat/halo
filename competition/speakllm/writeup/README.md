# SpeakLLM writeup (React + Vite)

Public-facing analysis page for the Halo Competition `ft-mistral` submission.
Numbers in `src/data.ts` are the measured held-out scores from the RTX 6000 PRO
run (baseline 0.331395 → adapter 0.993023, n=860, seeds 7/17/27).

## Run locally

```bash
cd competition/speakllm/writeup
npm install
npm run dev
```

## Build

```bash
npm run build
npm run preview
```

## Deploy

Ship `dist/` to a Hugging Face Space (static) or Lovable, then put the public URL
in `competition/submission.yaml` → `writeup`. Do not invent numbers; edit
`src/data.ts` only when a new measured log replaces these.

## Required sections covered

- Team lead
- What changed / method
- Before vs after metric
- Kind breakdown and seed table
- Limits
- Builds on
- Platforms used

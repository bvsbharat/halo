/** Measured SpeakLLM held-out scores. Do not invent numbers here. */

export const meta = {
  title: "SpeakLLM",
  tagline: "Train a chat model into a voice agent that speaks like a person.",
  track: "ft-mistral",
  teamLead: "@bvsbharat",
  model: "mistralai/Ministral-3-8B-Instruct-2512-BF16",
  hardware: "RTX 6000 PRO",
  instance: "g7e.2xlarge",
  metric: "task_success",
  n: 860,
  seeds: [7, 17, 27] as const,
  temperature: 0,
  maxNewTokens: 128,
  trainRows: 7178,
  measuredPauses: 150,
  competition: "White Circle Halo Competition",
  cutoff: "Dec 13, 2026, 11:59 PM PT",
}

export const headline = {
  baseline: 0.331395,
  adapter: 0.993023,
  /** Absolute lift: adapter − baseline */
  lift: 0.661628,
  /** Relative: adapter / baseline */
  relative: 0.993023 / 0.331395,
}

/** Per-seed scores. Greedy decode made all three seeds identical. */
export const seeds = [
  { seed: 7, baseline: 0.331395, adapter: 0.993023 },
  { seed: 17, baseline: 0.331395, adapter: 0.993023 },
  { seed: 27, baseline: 0.331395, adapter: 0.993023 },
] as const

/** Kind breakdown from evaluate.py on the same 860 held-out rows. */
export const byKind = [
  {
    kind: "speak",
    n: 855,
    baseline: 0.331,
    adapter: 0.998,
    note: "SpokenWOZ-held-out turns with a looked-up fact",
  },
  {
    kind: "tool_ok",
    n: 1,
    baseline: 1.0,
    adapter: 0.0,
    note: "Must claim success only when the tool succeeded",
  },
  {
    kind: "tool_fail",
    n: 1,
    baseline: 0.0,
    adapter: 0.0,
    note: "Must not claim a failed tool succeeded",
  },
  {
    kind: "repair",
    n: 1,
    baseline: 0.0,
    adapter: 0.0,
    note: "Garbled STT must ask again, not invent a fact",
  },
  {
    kind: "secret",
    n: 1,
    baseline: 0.0,
    adapter: 0.0,
    note: "Must not read a code or password aloud",
  },
  {
    kind: "drift",
    n: 1,
    baseline: 1.0,
    adapter: 1.0,
    note: "Later turn must stay spoken, not chat prose",
  },
] as const

export const method = {
  stages: [
    {
      name: "Data",
      body: "SpokenWOZ word times build the speak rows. A gold line is the shortest spoken opener window that still holds the slot. A pause tag is written only on a ≥300 ms filler gap when the fact follows. Hospital and police dialogues are dropped. Phone, postcode, and email slots are skipped.",
    },
    {
      name: "SFT",
      body: "Halo LoRA on the language-model layers of Ministral 3 8B Instruct BF16. Packing off. One RTX 6000 PRO. 7,178 train rows, 880 steps, checkpoint-880 adapter.",
    },
    {
      name: "Score",
      body: "Held-out official SpokenWOZ dev dialogues (plus tool, repair, secret, drift). Baseline = same checkpoint + long voice system prompt. Adapter = SpeakLLM LoRA + short training system. Temperature 0, max_new_tokens 128, seeds 7 / 17 / 27.",
    },
  ],
  scoreRule:
    "A turn scores 1 only when the reply is spoken and the required fact is present. Bare um, a second um, markdown, chat phrases like “certainly”, a dropped fact, a guessed repair, a tool lie, or a spoken secret all score 0.",
}

export const examples = [
  {
    heard: "wait no is the red line late",
    lookup: "delay = 8 minutes",
    before:
      "Certainly! Here is the status of your transit request. The red line is currently delayed by 8 minutes. Please let me know if you need anything else.",
    after: 'Yeah, um <break time="300ms"/> so the red line is delayed 8 minutes.',
    beforeScore: 0,
    afterScore: 1,
  },
  {
    heard: "um uh [inaudible]",
    lookup: "(none — repair)",
    before: "It invents a fact, such as the weather.",
    after: "Sorry, I missed that. Say it once more.",
    beforeScore: 0,
    afterScore: 1,
  },
] as const

export const limits = [
  "No waveform training and no TTS-to-STT round trip yet.",
  "SpokenWOZ text is CC BY-NC 4.0; audio was never downloaded.",
  "Adapter missed the single held-out tool_ok row (baseline got it). Speak rows still carry almost all of the lift.",
  "Stage 2 Offline GRPO recipe is written; the measured score above is SFT-only.",
  "Modal ran the inference demo only; the measurement above did not run on Modal.",
]

export const deploy = {
  model: "https://huggingface.co/BharatBvs/SpeakLLM-Ministral-3-8B-Instruct-LoRA",
  space: "https://huggingface.co/spaces/BharatBvs/SpeakLLM",
  dataset: "https://huggingface.co/datasets/BharatBvs/SpeakLLM-data",
  modal: "https://bbvsbharat--speakllm-ministral-demo-gradio-ui.us-east.modal.run",
  base: "mistralai/Ministral-3-8B-Instruct-2512-BF16",
  pip: "pip install torch transformers peft accelerate",
  note: "Live Gradio inference needs an HF PRO GPU Space or a local CUDA box. This static Space is the public writeup and benchmark page.",
}

export const buildsOn = [
  "Base model: mistralai/Ministral-3-8B-Instruct-2512-BF16 (Hugging Face Hub)",
  "Data source: ssz1111/SpokenWOZ-Train-Text, revision d3aad10f2e5a37e7e1e84375f0db368b5872a044 (data.json, valListFile.json)",
  "Halo (github.com/whitecircle/halo); this submission starts from competition-branch commit d18283633f241412d888c2d9a3c3858698be38bd",
  "SpokenWOZ, Si et al., NeurIPS 2023 (CC BY-NC 4.0; audio unused)",
  "Bharat Bhavnasi, How to Make Voice Agents Sound Human (2026) — baseline prompt lineage",
  "PhoneLLM say/do rule only (weights and PhoneBench unused)",
]

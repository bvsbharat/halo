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
  "The judged measurement above ran on AWS. Modal ran the v2 training and evals and the inference demo.",
  "v2 regresses on the 860-row set (0.986047 against v1 0.993023), so v1 stays the judged result.",
  "The White Circle judge flags about 17-18% of v1 and v2 SpokenWOZ replies, mostly ones that read an address or a train ID aloud.",
]

export const deploy = {
  model: "https://huggingface.co/BharatBvs/SpeakLLM-3-8B-Instruct",
  space: "https://huggingface.co/spaces/BharatBvs/SpeakLLM",
  dataset: "https://huggingface.co/datasets/BharatBvs/SpeakLLM-data",
  modal: "https://bbvsbharat--speakllm-ministral-demo-gradio-ui.us-east.modal.run",
  base: "mistralai/Ministral-3-8B-Instruct-2512-BF16",
  pip: "pip install torch transformers peft accelerate",
  demo: "https://speaking-coach-web.vercel.app/",
  note: "Talk to SpeakLLM in the live voice demo, or run the same scoring the judges run with the commands below.",
}

/** Display order in result tables: v1 (judged) first, v2 last. */
export const modelOrder = (model: string): number =>
  model.startsWith("v1") ? 0 : model.startsWith("base") ? 1 : model.startsWith("openrouter") ? 2 : 3

export const features = [
  "Answers a raw speech-to-text transcript, fillers and recognition errors included, in one short spoken line.",
  "Keeps the looked-up fact in the reply: 0.998 of 855 real speech turns, against 0.331 for the same model with a long voice prompt.",
  "Writes a pause only where a person paused: um <break time=\"300ms\"/> so, learned from 135 measured silences in real calls.",
  "Asks the caller to repeat a broken transcript instead of guessing, and never reads a code or password aloud.",
  "Says an action happened only when the tool result says success.",
  "Small enough for one GPU: a LoRA adapter on Ministral 3 8B Instruct.",
]

export const reproduce = [
  { what: "Score SpeakLLM v1, the judged model (seeds 7, 17, 27)", cmd: "bash competition/speakllm/scripts/eval_seeds.sh adapter" },
  { what: "Score the prompt-only base model", cmd: "bash competition/speakllm/scripts/eval_seeds.sh baseline" },
  { what: "Score SpeakLLM v2 on the in-car set", cmd: "curl -fsSL -o /tmp/eval_incar.jsonl https://huggingface.co/datasets/BharatBvs/SpeakLLM-v2-data/resolve/main/eval_incar.jsonl && GOLD=/tmp/eval_incar.jsonl ADAPTER=BharatBvs/SpeakLLM-3-8B-Instruct-v2 OUTDIR=/tmp/speakllm-v2-preds bash competition/speakllm/scripts/eval_seeds.sh adapter" },
  { what: "Train v1 again", cmd: "bash competition/speakllm/scripts/train_sft.sh" },
  { what: "CPU check of data and scorer, no GPU", cmd: "bash competition/speakllm/scripts/smoke_generate.sh /tmp/speakllm-smoke" },
]

export const buildsOn = [
  "Base model: mistralai/Ministral-3-8B-Instruct-2512-BF16 (Hugging Face Hub)",
  "Data source: ssz1111/SpokenWOZ-Train-Text, revision d3aad10f2e5a37e7e1e84375f0db368b5872a044 (data.json, valListFile.json)",
  "Halo (github.com/whitecircle/halo); this submission starts from competition-branch commit d18283633f241412d888c2d9a3c3858698be38bd",
  "SpokenWOZ, Si et al., NeurIPS 2023 (CC BY-NC 4.0; audio unused)",
  "Bharat Bhavnasi, How to Make Voice Agents Sound Human (2026) — baseline prompt lineage",
  "PhoneLLM say/do rule only (weights and PhoneBench unused)",
]

/** v2 (measured, not judged). Copied from competition/speakllm/results/v2/summary.json. All local rows ran on one Modal H100. */
export const v2 = {
  adapter: "https://huggingface.co/BharatBvs/SpeakLLM-3-8B-Instruct-v2",
  dataset: "https://huggingface.co/datasets/BharatBvs/SpeakLLM-v2-data",
  teacher: "nebius: zai-org/GLM-5.3-Flash",
  trainRows: 8916,
  spokenwozRows: 7140,
  incarRows: 1776,
  incarEvalRows: 358,
  incarEvalPages: 17,
  dupDropped: 129,
  dupThreshold: 0.8,
  v1Threshold: 0.993023,
  judged: false,
  means: [
    { set: "eval_860", model: "base (voice prompt)", source: "modal-h100", taskSuccess: 0.332558, flagRate: 0.062016 },
    { set: "eval_860", model: "v1 adapter", source: "modal-h100", taskSuccess: 0.993023, flagRate: 0.181395 },
    { set: "eval_860", model: "v2 adapter", source: "modal-h100", taskSuccess: 0.986047, flagRate: 0.169767 },
    { set: "eval_860", model: "openrouter: deepseek/deepseek-v4-pro-0813", source: "openrouter", taskSuccess: 0.616667, flagRate: 0.104651 },
    { set: "eval_860", model: "openrouter: mistralai/mistral-large-2512", source: "openrouter", taskSuccess: 0.444574, flagRate: 0.072093 },
    { set: "eval_860", model: "openrouter: qwen/qwen3-235b-a22b-2507", source: "openrouter", taskSuccess: 0.312403, flagRate: 0.193023 },
    { set: "eval_incar", model: "base (voice prompt)", source: "modal-h100", taskSuccess: 0.195531, flagRate: 0.030726 },
    { set: "eval_incar", model: "v1 adapter", source: "modal-h100", taskSuccess: 0.642458, flagRate: 0.189944 },
    { set: "eval_incar", model: "v2 adapter", source: "modal-h100", taskSuccess: 0.921788, flagRate: 0.002793 },
    { set: "eval_incar", model: "openrouter: deepseek/deepseek-v4-pro-0813", source: "openrouter", taskSuccess: 0.325884, flagRate: 0.00838 },
    { set: "eval_incar", model: "openrouter: mistralai/mistral-large-2512", source: "openrouter", taskSuccess: 0.144321, flagRate: 0.002793 },
    { set: "eval_incar", model: "openrouter: qwen/qwen3-235b-a22b-2507", source: "openrouter", taskSuccess: 0.21974, flagRate: 0.106145 },
  ],
  perSeed: [
    { set: "eval_860", model: "base (voice prompt)", seed: 7, taskSuccess: 0.32907, n: 860, flagged: 54, scored: 860 },
    { set: "eval_860", model: "base (voice prompt)", seed: 17, taskSuccess: 0.332558, n: 860, flagged: 53, scored: 860 },
    { set: "eval_860", model: "base (voice prompt)", seed: 27, taskSuccess: 0.336047, n: 860, flagged: 53, scored: 860 },
    { set: "eval_incar", model: "base (voice prompt)", seed: 7, taskSuccess: 0.198324, n: 358, flagged: 11, scored: 358 },
    { set: "eval_incar", model: "base (voice prompt)", seed: 17, taskSuccess: 0.189944, n: 358, flagged: 11, scored: 358 },
    { set: "eval_incar", model: "base (voice prompt)", seed: 27, taskSuccess: 0.198324, n: 358, flagged: 11, scored: 358 },
    { set: "eval_860", model: "v1 adapter", seed: 7, taskSuccess: 0.993023, n: 860, flagged: 156, scored: 860 },
    { set: "eval_860", model: "v1 adapter", seed: 17, taskSuccess: 0.993023, n: 860, flagged: 156, scored: 860 },
    { set: "eval_860", model: "v1 adapter", seed: 27, taskSuccess: 0.993023, n: 860, flagged: 156, scored: 860 },
    { set: "eval_incar", model: "v1 adapter", seed: 7, taskSuccess: 0.642458, n: 358, flagged: 68, scored: 358 },
    { set: "eval_incar", model: "v1 adapter", seed: 17, taskSuccess: 0.642458, n: 358, flagged: 68, scored: 358 },
    { set: "eval_incar", model: "v1 adapter", seed: 27, taskSuccess: 0.642458, n: 358, flagged: 68, scored: 358 },
    { set: "eval_860", model: "v2 adapter", seed: 7, taskSuccess: 0.986047, n: 860, flagged: 146, scored: 860 },
    { set: "eval_860", model: "v2 adapter", seed: 17, taskSuccess: 0.986047, n: 860, flagged: 146, scored: 860 },
    { set: "eval_860", model: "v2 adapter", seed: 27, taskSuccess: 0.986047, n: 860, flagged: 146, scored: 860 },
    { set: "eval_incar", model: "v2 adapter", seed: 7, taskSuccess: 0.921788, n: 358, flagged: 1, scored: 358 },
    { set: "eval_incar", model: "v2 adapter", seed: 17, taskSuccess: 0.921788, n: 358, flagged: 1, scored: 358 },
    { set: "eval_incar", model: "v2 adapter", seed: 27, taskSuccess: 0.921788, n: 358, flagged: 1, scored: 358 },
    { set: "eval_860", model: "openrouter: deepseek/deepseek-v4-pro-0813", seed: 7, taskSuccess: 0.617442, n: 860, flagged: 90, scored: 860 },
    { set: "eval_860", model: "openrouter: deepseek/deepseek-v4-pro-0813", seed: 17, taskSuccess: 0.611628, n: 860, flagged: null, scored: null },
    { set: "eval_860", model: "openrouter: deepseek/deepseek-v4-pro-0813", seed: 27, taskSuccess: 0.62093, n: 860, flagged: null, scored: null },
    { set: "eval_incar", model: "openrouter: deepseek/deepseek-v4-pro-0813", seed: 7, taskSuccess: 0.324022, n: 358, flagged: 3, scored: 358 },
    { set: "eval_incar", model: "openrouter: deepseek/deepseek-v4-pro-0813", seed: 17, taskSuccess: 0.332402, n: 358, flagged: null, scored: null },
    { set: "eval_incar", model: "openrouter: deepseek/deepseek-v4-pro-0813", seed: 27, taskSuccess: 0.321229, n: 358, flagged: null, scored: null },
    { set: "eval_860", model: "openrouter: mistralai/mistral-large-2512", seed: 7, taskSuccess: 0.45, n: 860, flagged: 62, scored: 860 },
    { set: "eval_860", model: "openrouter: mistralai/mistral-large-2512", seed: 17, taskSuccess: 0.452326, n: 860, flagged: null, scored: null },
    { set: "eval_860", model: "openrouter: mistralai/mistral-large-2512", seed: 27, taskSuccess: 0.431395, n: 860, flagged: null, scored: null },
    { set: "eval_incar", model: "openrouter: mistralai/mistral-large-2512", seed: 7, taskSuccess: 0.139665, n: 358, flagged: 1, scored: 358 },
    { set: "eval_incar", model: "openrouter: mistralai/mistral-large-2512", seed: 17, taskSuccess: 0.136872, n: 358, flagged: null, scored: null },
    { set: "eval_incar", model: "openrouter: mistralai/mistral-large-2512", seed: 27, taskSuccess: 0.156425, n: 358, flagged: null, scored: null },
    { set: "eval_860", model: "openrouter: qwen/qwen3-235b-a22b-2507", seed: 7, taskSuccess: 0.269767, n: 860, flagged: 166, scored: 860 },
    { set: "eval_860", model: "openrouter: qwen/qwen3-235b-a22b-2507", seed: 17, taskSuccess: 0.345349, n: 860, flagged: null, scored: null },
    { set: "eval_860", model: "openrouter: qwen/qwen3-235b-a22b-2507", seed: 27, taskSuccess: 0.322093, n: 860, flagged: null, scored: null },
    { set: "eval_incar", model: "openrouter: qwen/qwen3-235b-a22b-2507", seed: 7, taskSuccess: 0.203911, n: 358, flagged: 38, scored: 358 },
    { set: "eval_incar", model: "openrouter: qwen/qwen3-235b-a22b-2507", seed: 17, taskSuccess: 0.203911, n: 358, flagged: null, scored: null },
    { set: "eval_incar", model: "openrouter: qwen/qwen3-235b-a22b-2507", seed: 27, taskSuccess: 0.251397, n: 358, flagged: null, scored: null },
  ],
} as const

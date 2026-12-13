"""SpeakLLM Gradio Space: try the voice-agent LoRA on Ministral 3 8B."""

from __future__ import annotations

import os
import re
from functools import lru_cache

import gradio as gr

BASE_MODEL = os.environ.get(
    "SPEAKLLM_BASE",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16",
)
ADAPTER_ID = os.environ.get(
    "SPEAKLLM_ADAPTER",
    "BharatBvs/SpeakLLM-3-8B-Instruct",
)

TRAIN_SYSTEM = (
    "You hear a speech-to-text transcript and you answer out loud in one short turn. "
    'Use at most one filler, written exactly as: um <break time="300ms"/> so. '
    "A filler without that pause and the word so is wrong. "
    "No markdown, no lists, and do not say certainly. "
    "If the transcript is too broken to understand, say you missed it and ask them to repeat. "
    "Say you booked, canceled, sent, or called only when the tool result says success. "
    "Never repeat a code, password, or card number."
)

EXAMPLES = [
    [
        "wait no is the red line late",
        "8 minutes",
        'Yeah, um <break time="300ms"/> so the red line is delayed 8 minutes.',
    ],
    [
        "okay um what time does the train leave",
        "15:30",
        "It's 15:30.",
    ],
    [
        "um uh [inaudible]",
        "",
        "Sorry, I missed that. Say it once more.",
    ],
    [
        "cancel the dentist on friday",
        "tool=failed",
        "I couldn't cancel the Friday dentist visit. Want me to try that again?",
    ],
]

_BANNED = (
    "certainly",
    "absolutely",
    "i'd be happy",
    "as an ai",
    "here is",
    "here are",
    "of course",
)


def _user_content(transcript: str, lookup: str) -> str:
    transcript = (transcript or "").strip()
    lookup = (lookup or "").strip()
    if not lookup:
        return transcript
    if lookup.lower().startswith("tool="):
        return f"{transcript}\nTool result: {lookup.split('=', 1)[1].strip()}"
    return f"{transcript}\nLookup: {lookup}"


def score_demo_reply(spoken: str, fact: str) -> str:
    """Lightweight check for the Space (not the full Halo eval)."""
    text = (spoken or "").strip()
    fact = (fact or "").strip()
    folded = text.lower()
    if not text:
        return "score 0 · empty reply"
    if folded.count("um") > 1:
        return "score 0 · more than one um"
    if any(b in folded for b in _BANNED):
        return "score 0 · chat phrase"
    if re.search(r"[#*`|\[]|^\s*[-*]\s", text, re.M):
        return "score 0 · markdown / list"
    if fact and fact.lower() not in ("tool=failed", "tool=success") and fact.lower() not in folded:
        if not fact.lower().startswith("tool="):
            return "score 0 · missing fact"
    return "score 1 · spoken shape looks ok (demo checker)"


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU on this Space. Use a GPU Space or run locally.")

    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    try:
        model = PeftModel.from_pretrained(model, ADAPTER_ID)
        mode = f"adapter:{ADAPTER_ID}"
    except Exception as exc:  # noqa: BLE001 — show load path clearly in the UI
        mode = f"base-only ({exc.__class__.__name__}: adapter not loaded yet)"
    model.eval()
    return model, processor, mode


def generate(transcript: str, lookup: str, max_new_tokens: int = 128) -> tuple[str, str, str]:
    user = _user_content(transcript, lookup)
    if not user.strip():
        return "", "Enter a transcript.", ""

    try:
        import torch

        model, processor, mode = _load_model()
        messages = [
            {"role": "system", "content": TRAIN_SYSTEM},
            {"role": "user", "content": user},
        ]
        encoded = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        encoded = {k: v.to(model.device) for k, v in encoded.items() if hasattr(v, "to")}
        prompt_len = encoded["input_ids"].shape[-1]
        with torch.inference_mode():
            out = model.generate(
                **encoded,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
            )
        tok = getattr(processor, "tokenizer", processor)
        text = tok.decode(out[0, prompt_len:], skip_special_tokens=True).strip()
        check = score_demo_reply(text, lookup)
        return text, check, mode
    except Exception as exc:  # noqa: BLE001
        example = next((row for row in EXAMPLES if row[0] == transcript), None)
        fallback = example[2] if example else (
            'Yeah, um <break time="300ms"/> so I need a GPU Space (or a local GPU) to run live.'
        )
        return (
            fallback,
            f"live model unavailable · {exc}",
            "demo-fallback",
        )


def build() -> gr.Blocks:
    css = """
    .gradio-container {max-width: 920px !important; margin: auto;}
    #hero {padding: 1.25rem 0 0.5rem;}
    #hero h1 {font-size: 2.4rem; margin: 0 0 0.4rem; letter-spacing: -0.03em;}
    #hero p {opacity: 0.85; font-size: 1.05rem;}
    .metric {display:flex; gap:1rem; flex-wrap:wrap; margin: 0.75rem 0 1.25rem;}
    .metric div {background:#111814; border:1px solid #2a3a30; border-radius:12px; padding:0.85rem 1rem; min-width:140px;}
    .metric b {display:block; font-size:1.4rem; color:#e8ff6b;}
    """
    with gr.Blocks(title="SpeakLLM", theme=gr.themes.Soft(primary_hue="lime")) as demo:
        with gr.Row(elem_id="hero"):
            gr.HTML(
                """
                <div id="hero">
                  <h1>SpeakLLM</h1>
                  <p>Chat model → voice agent. Ministral 3 8B LoRA for the White Circle Halo Competition.</p>
                  <div class="metric">
                    <div><span>Base, phone calls</span><b>0.332558</b></div>
                    <div><span>SpeakLLM, phone calls</span><b>0.986047</b></div>
                    <div><span>Trained on</span><b>Modal H100</b></div>
                    <div><span>Held-out n</span><b>860</b></div>
                  </div>
                </div>
                """
            )

        with gr.Row():
            with gr.Column(scale=1):
                transcript = gr.Textbox(
                    label="Speech-to-text transcript",
                    lines=3,
                    placeholder="wait no is the red line late",
                )
                lookup = gr.Textbox(
                    label="Lookup / tool (optional)",
                    lines=1,
                    placeholder="8 minutes   or   tool=failed",
                )
                max_tokens = gr.Slider(32, 256, value=128, step=8, label="max_new_tokens")
                go = gr.Button("Speak", variant="primary")
            with gr.Column(scale=1):
                reply = gr.Textbox(label="Spoken reply", lines=4)
                check = gr.Textbox(label="Demo check", lines=1)
                mode = gr.Textbox(label="Load path", lines=1)

        gr.Examples(
            examples=EXAMPLES,
            inputs=[transcript, lookup, reply],
            label="Examples (click a row, then Speak for live output when GPU is on)",
        )

        gr.Markdown(
            f"""
### Deploy / load
- **Base:** `{BASE_MODEL}`
- **Adapter:** `{ADAPTER_ID}`
- **Code:** [github.com/bvsbharat/halo/tree/work](https://github.com/bvsbharat/halo/tree/work)
- Live generation needs a **GPU** Space (ZeroGPU / T4+) or a local CUDA box.
- If the adapter repo has no weights yet, this Space falls back to example replies.

```bash
pip install torch transformers peft accelerate
# then run the snippet from the model card
```
            """
        )

        go.click(generate, inputs=[transcript, lookup, max_tokens], outputs=[reply, check, mode])
        demo.load(lambda: None)  # warm container only; model loads on first Speak
    return demo


demo = build()

if __name__ == "__main__":
    demo.queue().launch()

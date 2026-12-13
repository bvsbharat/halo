"""SpeakLLM live demo on Modal (Ministral 3 8B + LoRA, Gradio).

Deploy:
  modal secret create huggingface-secret HF_TOKEN=hf_...
  modal deploy competition/speakllm/modal/speakllm_demo.py

Dev (ephemeral URL):
  modal serve competition/speakllm/modal/speakllm_demo.py
"""

from __future__ import annotations

import modal

APP_NAME = "speakllm-ministral-demo"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
ADAPTER_ID = "BharatBvs/SpeakLLM-3-8B-Instruct"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "transformers>=4.51.0,<5.28",
        "peft>=0.14.0",
        "accelerate>=1.4.0",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "gradio>=5.0.0,<6",
        "mistral-common>=1.5.0",
    )
    # Install CUDA torch last so nothing replaces it with a CPU wheel.
    # PixtralProcessor (Ministral 3) needs torch>=2.6 + torchvision.
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .run_commands(
        "python -c \"import torch, torchvision; "
        "assert torch.__version__.startswith('2.6'), torch.__version__; "
        "print('torch', torch.__version__, 'tv', torchvision.__version__)\""
    )
    .env(
        {
            "SPEAKLLM_BASE": BASE_MODEL,
            "SPEAKLLM_ADAPTER": ADAPTER_ID,
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
        }
    )
)

app = modal.App(APP_NAME, image=image)

hf_secret = modal.Secret.from_name("huggingface-secret")


@app.function(
    gpu="L4",
    secrets=[hf_secret],
    timeout=60 * 60,
    scaledown_window=15 * 60,
    min_containers=0,
    max_containers=2,
)
@modal.concurrent(max_inputs=4)
@modal.web_server(7860, startup_timeout=20 * 60)
def gradio_ui() -> None:
    import re

    import gradio as gr
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    train_system = (
        "You hear a speech-to-text transcript and you answer out loud in one short turn. "
        'Use at most one filler, written exactly as: um <break time="300ms"/> so. '
        "A filler without that pause and the word so is wrong. "
        "No markdown, no lists, and do not say certainly. "
        "If the transcript is too broken to understand, say you missed it and ask them to repeat. "
        "Say you booked, canceled, sent, or called only when the tool result says success. "
        "Never repeat a code, password, or card number."
    )

    examples = [
        [
            "wait no is the red line late",
            "8 minutes",
            'Yeah, um <break time="300ms"/> so the red line is delayed 8 minutes.',
        ],
        ["okay um what time does the train leave", "15:30", "It's 15:30."],
        ["um uh [inaudible]", "", "Sorry, I missed that. Say it once more."],
        [
            "cancel the dentist on friday",
            "tool=failed",
            "I couldn't cancel the Friday dentist visit. Want me to try that again?",
        ],
    ]

    banned = (
        "certainly",
        "absolutely",
        "i'd be happy",
        "as an ai",
        "here is",
        "here are",
        "of course",
    )

    def user_content(transcript: str, lookup: str) -> str:
        transcript = (transcript or "").strip()
        lookup = (lookup or "").strip()
        if not lookup:
            return transcript
        if lookup.lower().startswith("tool="):
            return f"{transcript}\nTool result: {lookup.split('=', 1)[1].strip()}"
        return f"{transcript}\nLookup: {lookup}"

    def score_demo_reply(spoken: str, fact: str) -> str:
        text = (spoken or "").strip()
        fact = (fact or "").strip()
        folded = text.lower()
        if not text:
            return "score 0 · empty reply"
        if folded.count("um") > 1:
            return "score 0 · more than one um"
        if any(b in folded for b in banned):
            return "score 0 · chat phrase"
        if re.search(r"[#*`|\[]|^\s*[-*]\s", text, re.M):
            return "score 0 · markdown / list"
        if fact and fact.lower() not in ("tool=failed", "tool=success") and fact.lower() not in folded:
            if not fact.lower().startswith("tool="):
                return "score 0 · missing fact"
        return "score 1 · spoken shape looks ok (demo checker)"

    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()}", flush=True)
    print(f"Loading processor from {BASE_MODEL}...", flush=True)
    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    print(f"Loading base model {BASE_MODEL}...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    print(f"Loading adapter {ADAPTER_ID}...", flush=True)
    model = PeftModel.from_pretrained(model, ADAPTER_ID)
    model.eval()
    load_mode = f"live · adapter {ADAPTER_ID}"
    print("Model ready.", flush=True)

    def generate(transcript: str, lookup: str, max_new_tokens: int = 128) -> tuple[str, str, str]:
        user = user_content(transcript, lookup)
        if not user.strip():
            return "", "Enter a transcript.", load_mode
        messages = [
            {"role": "system", "content": train_system},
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
            out = model.generate(**encoded, max_new_tokens=int(max_new_tokens), do_sample=False)
        tok = getattr(processor, "tokenizer", processor)
        text = tok.decode(out[0, prompt_len:], skip_special_tokens=True).strip()
        return text, score_demo_reply(text, lookup), load_mode

    css = """
    .gradio-container {max-width: 920px !important; margin: auto;}
    #hero {padding: 1.25rem 0 0.5rem;}
    #hero h1 {font-size: 2.4rem; margin: 0 0 0.4rem; letter-spacing: -0.03em;}
    #hero p {opacity: 0.85; font-size: 1.05rem;}
    .metric {display:flex; gap:1rem; flex-wrap:wrap; margin: 0.75rem 0 1.25rem;}
    .metric div {background:#111814; border:1px solid #2a3a30; border-radius:12px; padding:0.85rem 1rem; min-width:140px;}
    .metric b {display:block; font-size:1.4rem; color:#e8ff6b;}
    """

    with gr.Blocks(title="SpeakLLM (Modal)", theme=gr.themes.Soft(primary_hue="lime")) as demo:
        with gr.Row(elem_id="hero"):
            gr.HTML(
                """
                <div id="hero">
                  <h1>SpeakLLM on Modal</h1>
                  <p>Voice-agent LoRA on Ministral 3 8B · Halo Competition ft-mistral</p>
                  <div class="metric">
                    <div><span>Base, phone calls</span><b>0.332558</b></div>
                    <div><span>SpeakLLM, phone calls</span><b>0.986047</b></div>
                    <div><span>GPU</span><b>L4</b></div>
                  </div>
                </div>
                """
            )
        with gr.Row():
            with gr.Column(scale=1):
                transcript = gr.Textbox(label="Speech-to-text transcript", lines=3)
                lookup = gr.Textbox(label="Lookup / tool (optional)", lines=1)
                max_tokens = gr.Slider(32, 256, value=128, step=8, label="max_new_tokens")
                go = gr.Button("Speak", variant="primary")
            with gr.Column(scale=1):
                reply = gr.Textbox(label="Spoken reply", lines=4)
                check = gr.Textbox(label="Demo check", lines=1)
                mode = gr.Textbox(label="Load path", lines=1, value=load_mode)
        gr.Examples(examples=examples, inputs=[transcript, lookup, reply], label="Examples")
        gr.Markdown(
            f"""
**Base:** `{BASE_MODEL}` · **Adapter:** `{ADAPTER_ID}`

First request after idle may take a minute while the container cold-starts and downloads weights.
            """
        )
        go.click(generate, inputs=[transcript, lookup, max_tokens], outputs=[reply, check, mode])

    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=7860,
        prevent_thread_lock=True,
        show_error=True,
    )


@app.local_entrypoint()
def main() -> None:
    print(f"Deploy: modal deploy {__file__}")
    print(f"Serve:  modal serve {__file__}")
"""
Consumer Complaint Classification — Gradio Deployment App (v2)
-----------------------------------------------------------------
Recreates the requested mockup: dark card layout, orange header banner
with a "Model Used" badge, a circular green confidence gauge, gradient
confidence bars, and quote-style example cards.

Run with:  python gradio_app_v2.py
"""

import math
import pickle
import numpy as np
import gradio as gr

# ------------------------------------------------------------------
# 1. Config
# ------------------------------------------------------------------
BEST_MODEL = "transformer"          # "SimpleRNN" | "LSTM" | "GRU" | "transformer"
MODEL_DISPLAY_NAME = "Transformer (DistilBERT)"
MAX_LEN = 256
MAX_CHARS = 2000
TRANSFORMER_DIR = "./transformer_complaint_model_final"
TOKENIZER_PATH = "tokenizer.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"
KERAS_MODEL_PATH = f"{BEST_MODEL}_model.keras"

# ------------------------------------------------------------------
# 2. Load artifacts (falls back to DEMO mode if not trained yet)
# ------------------------------------------------------------------
DEMO_MODE = False
class_names = [
    "credit_reporting", "debt_collection", "mortgages_and_loans",
    "credit_card", "retail_banking",
]

tokenizer = label_encoder = keras_model = hf_tokenizer = hf_model = torch = None

try:
    if BEST_MODEL == "transformer":
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        hf_tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_DIR)
        hf_model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_DIR)
        hf_model.eval()
        with open(LABEL_ENCODER_PATH, "rb") as f:
            label_encoder = pickle.load(f)
        class_names = list(label_encoder.classes_)
    else:
        import tensorflow as tf
        keras_model = tf.keras.models.load_model(KERAS_MODEL_PATH)
        with open(TOKENIZER_PATH, "rb") as f:
            tokenizer = pickle.load(f)
        with open(LABEL_ENCODER_PATH, "rb") as f:
            label_encoder = pickle.load(f)
        class_names = list(label_encoder.classes_)
except Exception as e:
    print(f"[warning] Could not load trained artifacts ({e}). Running in DEMO mode.")
    DEMO_MODE = True


# ------------------------------------------------------------------
# 3. Inference
# ------------------------------------------------------------------
def run_inference(text):
    if DEMO_MODE:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        raw = rng.dirichlet(np.ones(len(class_names)) * 1.3)
        raw = np.sort(raw)[::-1]
        return raw
    if BEST_MODEL == "transformer":
        inputs = hf_tokenizer(text.lower(), return_tensors="pt",
                               truncation=True, max_length=MAX_LEN)
        with torch.no_grad():
            logits = hf_model(**inputs).logits
        return torch.softmax(logits, dim=1).numpy()[0]
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    seq = tokenizer.texts_to_sequences([text.lower()])
    pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
    return keras_model.predict(pad, verbose=0)[0]


# ------------------------------------------------------------------
# 4. HTML renderers (circular gauge + gradient bars) — built server
#    side and pushed into gr.HTML() outputs so we get pixel-level
#    control that plain Gradio components can't give us.
# ------------------------------------------------------------------
EMPTY_RESULT_HTML = """
<div class="result-empty">
  <div class="result-empty-icon">🎯</div>
  <p>Enter a complaint narrative and press <b>Classify</b> to see a prediction.</p>
</div>
"""

EMPTY_BARS_HTML = ""


def render_result_html(top_label, confidence):
    pct = confidence * 100
    r = 52
    circumference = 2 * math.pi * r
    offset = circumference * (1 - confidence)
    pretty_label = top_label.replace("_", " ").title()
    return f"""
    <div class="result-card">
      <div class="result-icon">📄</div>
      <div class="result-main">
        <div class="result-title">{pretty_label}</div>
        <span class="top-badge">Top Prediction</span>
      </div>
      <div class="gauge-wrap">
        <svg width="120" height="120" viewBox="0 0 120 120">
          <circle cx="60" cy="60" r="{r}" stroke="#2c2419" stroke-width="10" fill="none"/>
          <circle cx="60" cy="60" r="{r}" stroke="#34d399" stroke-width="10" fill="none"
            stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}"
            stroke-linecap="round" transform="rotate(-90 60 60)"/>
        </svg>
        <div class="gauge-text">
          <div class="gauge-pct">{pct:.1f}%</div>
          <div class="gauge-label">Confidence</div>
        </div>
      </div>
    </div>
    """


def render_bars_html(labels, probs):
    order = np.argsort(probs)[::-1]
    rows = ""
    for i in order:
        pct = probs[i] * 100
        pretty = labels[i]
        rows += f"""
        <div class="bar-row">
          <span class="bar-label">{pretty}</span>
          <div class="bar-track"><div class="bar-fill" style="width:{max(pct, 1.5):.1f}%"></div></div>
          <span class="bar-pct">{pct:.1f}%</span>
        </div>
        """
    model_note = f"""
    <div class="model-used">
      <span class="chip-icon">🖥️</span> Model used:
      <span class="model-name">{MODEL_DISPLAY_NAME if not DEMO_MODE else 'Demo mode — load trained artifacts'}</span>
    </div>
    """
    return rows + model_note


def classify(text):
    if not text or not text.strip():
        return EMPTY_RESULT_HTML, EMPTY_BARS_HTML
    probs = run_inference(text)
    top_idx = int(np.argmax(probs))
    result_html = render_result_html(class_names[top_idx], float(probs[top_idx]))
    bars_html = render_bars_html(class_names, probs)
    return result_html, bars_html


def clear_all():
    return "", EMPTY_RESULT_HTML, EMPTY_BARS_HTML


def fill_example(text):
    return text


EXAMPLES = [
    "My credit report shows a collections account that isn't mine and the bureau won't remove it.",
    "The bank closed my checking account without any notice and kept my remaining balance.",
    "I was charged a late fee on my credit card even though I paid on time.",
]

# ------------------------------------------------------------------
# 5. CSS — dark theme, orange header banner, glowing green gauge,
#    gradient confidence bars, quote-style example cards.
# ------------------------------------------------------------------
CSS = """
:root {
    --bg: #0a0806;
    --panel: #15110c;
    --panel-2: #1a1510;
    --border: #2c2419;
    --orange: #f0883e;
    --orange-2: #d9691f;
    --green: #34d399;
    --text: #f5f0e8;
    --muted: #a89e8f;
}

.gradio-container {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: "Inter", "Segoe UI", sans-serif !important;
    max-width: 100% !important;
    width: 100% !important;
    padding: 0 32px !important;
}

/* ---------- header banner ---------- */
#header-banner {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(ellipse 700px 260px at 70% 30%, rgba(255,140,50,0.55) 0%, rgba(255,140,50,0) 60%),
        linear-gradient(120deg, #2a1a0d 0%, #241407 55%, #170f08 100%);
    border: 1px solid var(--orange-2);
    border-radius: 18px;
    padding: 20px 28px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.header-left { display: flex; align-items: center; gap: 16px; }
.header-icon {
    width: 56px; height: 56px; border-radius: 14px;
    background: linear-gradient(135deg, var(--orange) 0%, var(--orange-2) 100%);
    display: flex; align-items: center; justify-content: center; font-size: 26px;
    box-shadow: 0 6px 16px rgba(217,105,31,0.4);
}
.header-title { font-size: 26px; font-weight: 800; color: #fff; margin: 0; }
.header-sub { color: #e8d9c8; margin: 2px 0 0 0; font-size: 14px; }
.header-badge {
    background: #1c130b; border: 1px solid var(--orange-2); border-radius: 12px;
    padding: 8px 16px; text-align: left;
}
.header-badge .badge-label { color: var(--muted); font-size: 12px; }
.header-badge .badge-value { color: var(--orange); font-weight: 700; font-size: 15px; }

/* ---------- generic cards ---------- */
.card {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 18px !important;
}
.card-heading { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 16px; color: #fff; }
.card-sub { color: var(--muted); font-size: 13px; margin: 2px 0 12px 26px; }

/* ---------- textarea ---------- */
#complaint-input textarea {
    background: #100c08 !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
    font-size: 15px !important;
    min-height: 190px !important;
}
#complaint-input textarea:focus { border-color: var(--orange) !important; }
#complaint-input label span { display: none; }

#char-counter { text-align: right; color: var(--muted); font-size: 12px; margin-top: -6px; }

/* ---------- buttons ---------- */
#classify-btn {
    background: linear-gradient(135deg, var(--orange) 0%, var(--orange-2) 100%) !important;
    border: none !important; color: #12100c !important; font-weight: 700 !important;
    border-radius: 12px !important; box-shadow: 0 6px 18px rgba(217,105,31,0.35);
}
#classify-btn:hover { filter: brightness(1.08); }
#clear-btn {
    background: #1c1712 !important; border: 1px solid var(--border) !important;
    color: var(--text) !important; border-radius: 12px !important;
}

/* ---------- prediction result card ---------- */
.result-empty { text-align: center; color: var(--muted); padding: 30px 10px; }
.result-empty-icon { font-size: 30px; margin-bottom: 6px; }

.result-card {
    display: flex; align-items: center; gap: 16px;
    background: linear-gradient(120deg, rgba(217,105,31,0.12) 0%, rgba(217,105,31,0) 60%);
    border: 1px solid var(--border); border-radius: 14px; padding: 16px;
}
.result-icon {
    width: 54px; height: 54px; border-radius: 12px; background: #241a10;
    border: 1px solid var(--orange-2); display: flex; align-items: center;
    justify-content: center; font-size: 22px; flex-shrink: 0;
}
.result-main { flex: 1; }
.result-title { font-size: 26px; font-weight: 800; color: #fff; }
.top-badge {
    display: inline-block; margin-top: 4px; background: rgba(52,211,153,0.16);
    color: var(--green); border: 1px solid var(--green); border-radius: 20px;
    padding: 2px 12px; font-size: 12px; font-weight: 700;
}
.gauge-wrap { position: relative; width: 120px; height: 120px; flex-shrink: 0; }
.gauge-wrap svg { filter: drop-shadow(0 0 8px rgba(52,211,153,0.35)); }
.gauge-text {
    position: absolute; inset: 0; display: flex; flex-direction: column;
    align-items: center; justify-content: center;
}
.gauge-pct { font-size: 22px; font-weight: 800; color: #fff; }
.gauge-label { font-size: 11px; color: var(--muted); }

/* ---------- confidence bars ---------- */
.bar-row { display: flex; align-items: center; gap: 10px; margin: 10px 0; }
.bar-label { width: 150px; flex-shrink: 0; color: var(--text); font-size: 13px; }
.bar-track { flex: 1; height: 10px; background: #201a13; border-radius: 6px; overflow: hidden; }
.bar-fill {
    height: 100%; border-radius: 6px;
    background: linear-gradient(90deg, var(--orange-2) 0%, var(--orange) 55%, #ffb066 100%);
    box-shadow: 0 0 8px rgba(240,136,62,0.5);
}
.bar-pct { width: 52px; text-align: right; color: var(--orange); font-weight: 700; font-size: 13px; }

.model-used {
    margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border);
    color: var(--muted); font-size: 13px;
}
.model-used .model-name { color: var(--orange); font-weight: 700; }

/* ---------- examples as quote cards ---------- */
#examples-row .gr-button, #examples-row button {
    background: var(--panel-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
    text-align: left !important;
    padding: 16px 16px 16px 34px !important;
    position: relative;
    white-space: normal !important;
}
#examples-row .gr-button::before, #examples-row button::before {
    content: "\\201C";
    position: absolute; left: 10px; top: 8px;
    font-size: 26px; color: var(--orange); font-weight: 900;
}

/* ---------- footer ---------- */
#footer-note { text-align: center; color: var(--muted); font-size: 13px; margin-top: 6px; }
#footer-note b { color: var(--orange); }

::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background: #3a2f21; border-radius: 8px; }

/* remove Gradio's default top loading/progress bar track entirely */
.progress-bar, .wrap.default, div[class*="progress"]:not(.bar-track):not(.bar-fill) {
    display: none !important;
}
"""

# JS injected into <head> so the character counter keeps working across re-renders
HEAD_JS = """
<script>
function attachCharCounter() {
    const ta = document.querySelector('#complaint-input textarea');
    const counter = document.querySelector('#char-counter');
    if (!ta || !counter) { return false; }
    const update = () => {
        const len = ta.value.length;
        counter.innerText = len + " / 2000";
    };
    ta.addEventListener('input', update);
    update();
    return true;
}
const poll = setInterval(() => { if (attachCharCounter()) clearInterval(poll); }, 400);
</script>
"""

theme = gr.themes.Base(
    primary_hue="orange", secondary_hue="emerald", neutral_hue="stone",
    font=gr.themes.GoogleFont("Inter"),
)

# ------------------------------------------------------------------
# 6. Layout
# ------------------------------------------------------------------
with gr.Blocks(theme=theme, css=CSS, head=HEAD_JS, title="Consumer Complaint Classifier",
               fill_width=True) as demo:

    gr.HTML(f"""
    <div id="header-banner">
      <div class="header-left">
        <div class="header-icon">🗂️</div>
        <div>
          <p class="header-title">Consumer Complaint Classifier</p>
          <p class="header-sub">AI-powered NLP complaint classification</p>
        </div>
      </div>
      <div class="header-badge">
        <div class="badge-label">Model Used</div>
        <div class="badge-value">{MODEL_DISPLAY_NAME}</div>
      </div>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1, elem_classes="card"):
            gr.HTML("""
            <div class="card-heading">📝 Complaint Narrative</div>
            <div class="card-sub">Enter the customer's complaint below</div>
            """)
            complaint_input = gr.Textbox(
                elem_id="complaint-input", show_label=False,
                placeholder="Type or paste a complaint narrative here...",
                lines=8, max_lines=8,
            )
            gr.HTML('<div id="char-counter">0 / 2000</div>')
            with gr.Row():
                classify_btn = gr.Button("⚡ Classify", elem_id="classify-btn")
                clear_btn = gr.Button("↻ Clear", elem_id="clear-btn")

        with gr.Column(scale=1, elem_classes="card"):
            gr.HTML("""
            <div class="card-heading"> Prediction Result</div>
            <div class="card-sub">Predicted complaint category</div>
            """)
            result_html = gr.HTML(EMPTY_RESULT_HTML)
            gr.HTML('<div class="card-heading" style="margin-top:14px;">📊 Confidence by Category</div>')
            bars_html = gr.HTML(EMPTY_BARS_HTML)

    with gr.Column(elem_classes="card"):
        gr.HTML("""
        <div class="card-heading">💡 Example Complaints</div>
        <div class="card-sub">Click on any example to try it out</div>
        """)
        with gr.Row(elem_id="examples-row"):
            example_buttons = [gr.Button(ex, elem_classes="example-btn") for ex in EXAMPLES]

    gr.HTML('<div id="footer-note">🛡️ Built with ❤️ using <b>Gradio</b></div>')

    # ---- events ----
    classify_btn.click(fn=classify, inputs=complaint_input, outputs=[result_html, bars_html],
                        show_progress="hidden")
    complaint_input.submit(fn=classify, inputs=complaint_input, outputs=[result_html, bars_html],
                            show_progress="hidden")
    clear_btn.click(fn=clear_all, outputs=[complaint_input, result_html, bars_html],
                     show_progress="hidden")
    for btn in example_buttons:
        btn.click(fn=fill_example, inputs=gr.State(btn.value), outputs=complaint_input,
                   show_progress="hidden")

if __name__ == "__main__":
    demo.launch()

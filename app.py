"""Interactive Gradio demo for the cost-sensitive SMS triage model.

Run locally:
    python app.py

Deploy to Hugging Face Spaces (sdk: gradio, app_file: app.py):
    Binary model pickles are not committed to git. If artifacts/triage_nb.joblib is
    absent, the app automatically downloads the UCI dataset and fits the NB pipeline
    on first startup (~5-10 seconds), caching the model file locally afterwards.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "triage_nb.joblib"

# Preset examples chosen to make the 5:1 cost trade-off and domain shift visible.
EXAMPLE_MESSAGES = [
    "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121",
    "Pinjaman segera diluluskan! RM5,000 masuk akaun dalam 15 minit tanpa cagaran.",
    "J&T Express: paket anda sedang dihantar oleh kurier. Sila pastikan seseorang di rumah.",
    "Boss saya demam sikit, besok shift pagi boleh tukar dengan Amir tak? Dia sudah ok.",
    "Get rich quick with automated trading bot! Guaranteed 15% daily returns, deposit now",
]

_CACHE: dict[str, Any] = {}


def load_bundle() -> dict[str, Any]:
    if "bundle" in _CACHE:
        return _CACHE["bundle"]
    if ARTIFACT_PATH.exists():
        _CACHE["bundle"] = joblib.load(ARTIFACT_PATH)
        return _CACHE["bundle"]

    # Fallback: fit from public UCI data if artifact is absent.
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    from download_data import download_and_extract
    from triage.data import deduplicate_messages, load_uci_sms, stratified_split
    from triage.models import build_nb_pipeline

    raw_file = ROOT / "data" / "raw" / "SMSSpamCollection"
    if not raw_file.exists():
        download_and_extract(raw_file.parent)
    dedup_df, _ = deduplicate_messages(load_uci_sms(raw_file))
    train_df, _, _ = stratified_split(dedup_df, seed=42)
    import json as _json
    m_path = ROOT / "results" / "metrics.json"
    kind, alpha = "word_char", 0.1
    if m_path.exists():
        try:
            cfg = _json.loads(m_path.read_text(encoding="utf-8")).get("config", {})
            kind = cfg.get("best_kind", kind)
            alpha = float(cfg.get("best_alpha", alpha))
        except Exception:
            pass
    pipe = build_nb_pipeline(kind, alpha)
    pipe.fit(train_df["text"], train_df["label"])
    _CACHE["bundle"] = {
        "pipeline": pipe,
        "threshold": 5.0 / 6.0,
        "cost_fp": 5.0,
        "cost_fn": 1.0,
        "kind": kind,
        "alpha": alpha,
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(_CACHE["bundle"], ARTIFACT_PATH, compress=3)
    return _CACHE["bundle"]


def analyze_message(text: str, threshold: float) -> tuple[dict[str, float], str, list[list[Any]]]:
    """Core prediction function (pure Python return types, unit-testable without UI)."""
    text = (text or "").strip()
    if not text:
        return {"ham": 1.0, "spam": 0.0}, "Enter an SMS message above to see the model's decision and cost trade-off.", []

    bundle = load_bundle()
    pipe = bundle["pipeline"]
    cost_fp, cost_fn = bundle["cost_fp"], bundle["cost_fn"]
    t = float(threshold)
    t_half = 0.5
    t_bayes = bundle["threshold"]

    p_spam = float(pipe.predict_proba([text])[0, 1])
    p_ham = 1.0 - p_spam
    is_spam = p_spam >= t
    label_str = "SPAM (suggest junk)" if is_spam else "HAM (keep in inbox)"

    # Show how the decision changes at the two reference thresholds.
    at_half_spam = p_spam >= t_half
    at_bayes_spam = p_spam >= t_bayes

    def decision_cost_line(pred_spam: bool) -> str:
        if pred_spam:
            return f"Flagged SPAM. Cost if truly ham: **{cost_fp:.0f}** (buried real message); cost if truly spam: **0**."
        return f"Kept as HAM. Cost if truly ham: **0**; cost if truly spam: **{cost_fn:.0f}** (one spam in inbox)."

    explain_rows: list[list[Any]] = []
    try:
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from triage.models import explain_message

        info = explain_message(pipe, text, top_k=6)
        for item in info["top_contributions"]:
            direction = "toward SPAM" if item["contribution"] >= 0 else "toward HAM"
            explain_rows.append([item["feature"], round(item["contribution"], 3), direction])
    except Exception:
        explain_rows = []

    md = (
        f"### Decision at threshold `{t:.3f}`: **{label_str}**\n\n"
        f"- Model score: **P(spam) = {p_spam:.4f}**, P(ham) = {p_ham:.4f}\n"
        f"- **Cost interpretation:** {decision_cost_line(is_spam)}\n\n"
        "**Same message at reference thresholds:**\n"
        f"- At `0.5`: {'SPAM' if at_half_spam else 'HAM'} — {decision_cost_line(at_half_spam).split('. ', 1)[1]}\n"
        f"- At `5/6` (0.833, 5:1 cost model): {'SPAM' if at_bayes_spam else 'HAM'} — {decision_cost_line(at_bayes_spam).split('. ', 1)[1]}\n\n"
        "*The model only suggests; it never auto-deletes messages. Numbers are probabilities, not guarantees.*"
    )
    return {"ham": round(p_ham, 4), "spam": round(p_spam, 4)}, md, explain_rows


def build_demo():
    import gradio as gr

    with gr.Blocks(title="Cost-Sensitive SMS Triage") as demo:
        gr.Markdown(
            "# Cost-Sensitive SMS Triage & Domain-Shift Demo\n"
            "A Multinomial Naive Bayes model over word + character TF-IDF features. "
            "**Core idea:** burying a genuine customer order costs 5x more than letting one spam through "
            "($C_{FP}:C_{FN} = 5:1$), so the cost-minimizing posterior threshold is $5/(5+1) = 5/6 \\approx 0.833$ rather than 0.5. "
            "Try a Malaysian-context scam below — watch how domain shift makes it score low."
        )
        with gr.Row():
            with gr.Column(scale=3):
                inp = gr.Textbox(
                    label="SMS text",
                    lines=4,
                    placeholder="Paste an English or Manglish SMS here...",
                    value=EXAMPLE_MESSAGES[1],
                )
                with gr.Row():
                    btn_default = gr.Button("Default threshold 0.5", size="sm")
                    btn_bayes = gr.Button("Cost model 5/6", size="sm", variant="primary")
                slider = gr.Slider(minimum=0.01, maximum=0.99, step=0.01, value=round(5.0 / 6.0, 4), label="Spam decision threshold")
                submit = gr.Button("Analyze SMS", variant="primary")
                gr.Examples(examples=[[m] for m in EXAMPLE_MESSAGES], inputs=[inp], label="Try these examples")
            with gr.Column(scale=4):
                out_label = gr.Label(label="Predicted class probabilities", num_top_classes=2)
                out_md = gr.Markdown(label="Decision & cost breakdown")
        gr.Markdown("#### Top contributing features (signed log-likelihood contribution)")
        out_table = gr.Dataframe(headers=["Feature", "Contribution", "Direction"], wrap=True, interactive=False)

        def run_pred(text, t):
            return analyze_message(text, t)

        submit.click(run_pred, inputs=[inp, slider], outputs=[out_label, out_md, out_table])
        inp.submit(run_pred, inputs=[inp, slider], outputs=[out_label, out_md, out_table])
        slider.release(run_pred, inputs=[inp, slider], outputs=[out_label, out_md, out_table])
        btn_default.click(lambda txt: analyze_message(txt, 0.5), inputs=[inp], outputs=[out_label, out_md, out_table]).then(
            lambda: 0.5, outputs=[slider]
        )
        btn_bayes.click(lambda txt: analyze_message(txt, round(5.0 / 6.0, 4)), inputs=[inp], outputs=[out_label, out_md, out_table]).then(
            lambda: round(5.0 / 6.0, 4), outputs=[slider]
        )
        demo.load(lambda txt: analyze_message(txt, round(5.0 / 6.0, 4)), inputs=[inp], outputs=[out_label, out_md, out_table])
    return demo


if __name__ == "__main__":
    build_demo().launch()

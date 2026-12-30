#!/usr/bin/env python3
"""Optional modern baseline: sentence embeddings + logistic regression.

Uses the exact same deduplicated 70/15/15 split (seed 42) as run_experiments.py so
that classical TF-IDF + Naive Bayes and embedding classifiers are compared on
identical train/validation/test examples and identical synthetic local probes.

Requires: pip install -r requirements-extra.txt
First run downloads a pretrained sentence-transformer from Hugging Face (~90 MB).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from download_data import download_and_extract  # noqa: E402
from triage.data import deduplicate_messages, load_local_probes, load_uci_sms, stratified_split  # noqa: E402
from triage.evaluate import (  # noqa: E402
    bayes_cost_threshold,
    classification_report_dict,
    predict_at_threshold,
    select_threshold,
    sweep_thresholds,
)


def fit_and_evaluate_embeddings(
    X_train_emb: np.ndarray,
    y_train: np.ndarray,
    X_val_emb: np.ndarray,
    y_val: np.ndarray,
    X_test_emb: np.ndarray,
    y_test: np.ndarray,
    probes_emb: dict[str, tuple[np.ndarray, np.ndarray]],
    c_reg: float = 4.0,
    class_weight: str | None = "balanced",
) -> dict:
    """Pure evaluation logic (kept separate from model download so it is unit-testable)."""
    clf = LogisticRegression(max_iter=1000, C=c_reg, class_weight=class_weight)
    clf.fit(X_train_emb, y_train)
    val_p = clf.predict_proba(X_val_emb)[:, 1]
    val_sweep = sweep_thresholds(y_val, val_p)
    t_min_cost = select_threshold(val_sweep, "min_cost")
    t_bayes = bayes_cost_threshold()

    thresholds = {
        "fixed_0_5": 0.5,
        "fixed_bayes_cost": t_bayes,
        "validation_min_cost": t_min_cost,
    }
    out_thresholds = {}
    for name, t in thresholds.items():
        out_thresholds[name] = {
            "threshold": t,
            "val": classification_report_dict(y_val, predict_at_threshold(val_p, t)),
            "test": classification_report_dict(y_test, predict_at_threshold(clf.predict_proba(X_test_emb)[:, 1], t)),
            "local_probes": {
                gname: classification_report_dict(y_p, predict_at_threshold(clf.predict_proba(Xp)[:, 1], t))
                for gname, (Xp, y_p) in probes_emb.items()
            },
        }
    return {"c_reg": c_reg, "class_weight": class_weight, "thresholds": out_thresholds}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2", help="HF model id")
    parser.add_argument("--c-reg", type=float, default=4.0, help="Inverse L2 regularization strength")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    args = parser.parse_args()

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit("sentence-transformers is required: pip install -r requirements-extra.txt") from exc

    t0 = time.time()
    raw_path = ROOT / "data" / "raw" / "SMSSpamCollection"
    if not raw_path.exists():
        download_and_extract(raw_path.parent)
    raw_df = load_uci_sms(raw_path)
    dedup_df, _ = deduplicate_messages(raw_df)
    train_df, val_df, test_df = stratified_split(dedup_df, seed=42)
    probe_groups, _ = load_local_probes(ROOT / "data" / "probes_synthetic.json")

    st = SentenceTransformer(args.model, device=args.device)
    encode = lambda texts: st.encode(list(texts), batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    X_tr = encode(train_df["text"])
    X_val = encode(val_df["text"])
    X_te = encode(test_df["text"])
    probes_emb = {
        name: (encode(df["text"]), df["label"].to_numpy())
        for name, df in probe_groups.items()
    }

    result = fit_and_evaluate_embeddings(
        X_tr, train_df["label"].to_numpy(),
        X_val, val_df["label"].to_numpy(),
        X_te, test_df["label"].to_numpy(),
        probes_emb,
        c_reg=args.c_reg,
    )
    result.update({
        "executed": True,
        "model_name": args.model,
        "device": args.device,
        "runtime_seconds": round(time.time() - t0, 2),
        "selection_note": "validation_min_cost chosen on validation only; test and local probes never used for tuning.",
    })
    out = ROOT / "results" / "embedding_metrics.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    nb_path = ROOT / "results" / "metrics.json"
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        nb_t = nb["threshold_comparison"]["bayes_cost_5_6"]["test"]
        emb_t = result["thresholds"]["fixed_bayes_cost"]["test"]
        print("Comparison at fixed 5/6 cost threshold:")
        print(f"  TF-IDF + NB : test macro-F1={nb_t['macro_f1']:.4f}, spam recall={nb_t['spam_recall']:.4f}, FP={nb_t['fp']}")
        print(f"  Embeddings  : test macro-F1={emb_t['macro_f1']:.4f}, spam recall={emb_t['spam_recall']:.4f}, FP={emb_t['fp']}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()

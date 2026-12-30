import json
from pathlib import Path

import numpy as np
import pytest

import app
import run_embedding_baseline as emb
from triage.data import normalize_for_dedup

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_probe_file_integrity():
    raw = json.loads((ROOT / "data" / "probes_synthetic.json").read_text(encoding="utf-8"))
    ids, keys = [], []
    for group, items in raw["probes_by_group"].items():
        assert len(items) == raw["metadata"]["counts"][group]
        for item in items:
            assert item["label_name"] in ("ham", "spam")
            assert item["text"].strip()
            ids.append(item["id"])
            keys.append(normalize_for_dedup(item["text"]))
    assert len(ids) == len(set(ids))
    assert len(keys) == len(set(keys))


def test_embedding_evaluation_logic_without_model_download():
    rng = np.random.default_rng(0)
    # Simple separable 4D toy embeddings.
    X_tr = np.vstack([rng.normal(-2, 0.3, (40, 4)), rng.normal(2, 0.3, (10, 4))])
    y_tr = np.array([0] * 40 + [1] * 10)
    X_val, y_val = X_tr.copy(), y_tr.copy()
    X_te = np.vstack([rng.normal(-2, 0.3, (20, 4)), rng.normal(2, 0.3, (5, 4))])
    y_te = np.array([0] * 20 + [1] * 5)
    Xp = np.vstack([rng.normal(-2, 0.3, (12, 4)), rng.normal(2, 0.3, (4, 4))])
    yp = np.array([0] * 12 + [1] * 4)

    out = emb.fit_and_evaluate_embeddings(X_tr, y_tr, X_val, y_val, X_te, y_te, {"toy_probes": (Xp, yp)})
    assert set(out["thresholds"].keys()) == {"fixed_0_5", "fixed_bayes_cost", "validation_min_cost"}
    m = out["thresholds"]["fixed_0_5"]["test"]
    assert m["macro_f1"] > 0.9
    assert m["expected_cost"] == 5.0 * m["fp"] + 1.0 * m["fn"]


def test_app_analyze_message_offline_with_injected_bundle(monkeypatch):
    from triage.models import build_nb_pipeline

    texts = ["free win prize cash", "free lottery bonus", "meeting tomorrow agenda", "team lunch notes"] * 3
    labels = [1, 1, 0, 0] * 3
    pipe = build_nb_pipeline("word_char", alpha=0.1)
    pipe.fit(texts, labels)
    bundle = {"pipeline": pipe, "threshold": 5.0 / 6.0, "cost_fp": 5.0, "cost_fn": 1.0, "kind": "word_char", "alpha": 0.1}
    monkeypatch.setitem(app._CACHE, "bundle", bundle)

    label, md, rows = app.analyze_message("free prize cash", 5.0 / 6.0)
    assert label["spam"] > label["ham"]
    assert "Decision at threshold" in md
    assert len(rows) > 0

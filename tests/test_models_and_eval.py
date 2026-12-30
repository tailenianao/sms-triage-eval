import numpy as np
import pytest
from scipy.sparse import csr_matrix

from triage.evaluate import (
    bayes_cost_threshold,
    classification_report_dict,
    predict_at_threshold,
    select_threshold,
    sweep_thresholds,
)
from triage.models import GDLogisticClassifier, build_nb_pipeline, explain_message


def test_gd_logistic_gradient_matches_numerical_finite_difference():
    rng = np.random.default_rng(0)
    X = csr_matrix(rng.normal(size=(12, 5)))
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0], dtype=float)
    model = GDLogisticClassifier(lr=0.1, epochs=1)
    model.w = rng.normal(size=5) * 0.3
    model.b = 0.17

    z = X.dot(model.w) + model.b
    from scipy.special import expit
    residual = expit(z) - y
    analytic_w = np.asarray(X.T.dot(residual)).ravel() / len(y)

    eps = 1e-6
    numeric_w = np.zeros_like(model.w)
    for j in range(len(model.w)):
        w_plus = model.w.copy()
        w_minus = model.w.copy()
        w_plus[j] += eps
        w_minus[j] -= eps
        loss_plus = model._bce_loss(X.dot(w_plus) + model.b, y)
        loss_minus = model._bce_loss(X.dot(w_minus) + model.b, y)
        numeric_w[j] = (loss_plus - loss_minus) / (2 * eps)

    assert np.max(np.abs(analytic_w - numeric_w)) < 1e-6


def test_gd_logistic_loss_decreases_and_proba_valid():
    X = csr_matrix(np.array([[0, 1], [0, 2], [1, 0], [2, 0], [0, 3], [3, 0]], dtype=float))
    y = np.array([1, 1, 0, 0, 1, 0])
    m = GDLogisticClassifier(lr=0.5, epochs=100).fit(X, y)
    assert m.history["train_loss"][-1] < m.history["train_loss"][0]
    p = m.predict_proba(X)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert ((p >= 0) & (p <= 1)).all()


def test_nb_and_explainability_on_toy_corpus():
    texts = [
        "free prize cash win now", "free lottery prize money win", "win free cash prize today",
        "team meeting agenda tomorrow", "project meeting room booked", "agenda review project notes",
    ] * 4
    y = [1, 1, 1, 0, 0, 0] * 4
    pipe = build_nb_pipeline("word_char", alpha=0.1)
    pipe.fit(texts, y)
    assert pipe.predict(["free win cash prize"]) == [1]
    assert pipe.predict(["project meeting agenda"]) == [0]
    info = explain_message(pipe, "free prize now", top_k=3)
    assert 0.0 <= info["p_spam"] <= 1.0
    assert len(info["top_contributions"]) == 3
    assert all(item["contribution"] > 0 for item in info["top_contributions"])


def test_bayes_cost_threshold_formula():
    assert bayes_cost_threshold(5, 1) == pytest.approx(5 / 6)
    assert bayes_cost_threshold(3, 1) == pytest.approx(0.75)
    assert bayes_cost_threshold(1, 1) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        bayes_cost_threshold(0, 0)


def test_classification_report_hand_computed():
    y_true = [0, 0, 1, 1]
    y_pred = [1, 0, 1, 0]  # tn=1, fp=1, fn=1, tp=1
    m = classification_report_dict(y_true, y_pred, cost_fp=5.0, cost_fn=1.0)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    assert m["macro_f1"] == pytest.approx(0.5)
    assert m["ham_misfiled_rate"] == pytest.approx(0.5)
    assert m["expected_cost"] == pytest.approx(6.0)


def test_sweep_thresholds_monotone_positive_count():
    y_true = [0, 0, 1, 1, 0, 1]
    p_spam = [0.1, 0.4, 0.6, 0.9, 0.7, 0.2]
    df = sweep_thresholds(y_true, p_spam, thresholds=[0.1, 0.3, 0.5, 0.8, 0.95])
    pos_counts = (df["fp"] + df["tp"]).to_numpy()
    assert np.all(np.diff(pos_counts) <= 0)


def test_select_threshold_policies():
    y_true = [0, 0, 1, 1]
    p_spam = [0.2, 0.6, 0.7, 0.9]
    sweep = sweep_thresholds(y_true, p_spam, thresholds=[0.3, 0.5, 0.8])
    assert select_threshold(sweep, "min_cost") in {0.3, 0.5, 0.8}
    assert select_threshold(sweep, "max_macro_f1") in {0.3, 0.5, 0.8}
    with pytest.raises(ValueError):
        select_threshold(sweep, "test_optimism")

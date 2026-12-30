"""Metrics, asymmetric-cost thresholding, confidence intervals, and slices."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


def bayes_cost_threshold(cost_fp: float = 5.0, cost_fn: float = 1.0) -> float:
    """Minimum-cost posterior threshold when scores are calibrated probabilities.

    Predict spam iff P(spam|x) * C_FN > (1 - P(spam|x)) * C_FP
                iff P(spam|x)   > C_FP / (C_FP + C_FN).
    """
    if cost_fp < 0 or cost_fn < 0 or (cost_fp + cost_fn) == 0:
        raise ValueError("Costs must be non-negative and not both zero")
    return cost_fp / (cost_fp + cost_fn)


def classification_report_dict(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    cost_fp: float = 5.0,
    cost_fn: float = 1.0,
) -> dict[str, Any]:
    """Compute balanced and cost-sensitive metrics from binary labels."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    if y_t.shape != y_p.shape or y_t.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and share the same shape")
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    ham_n = int(tn + fp)
    spam_n = int(fn + tp)
    n = int(len(y_t))
    expected_cost = cost_fp * int(fp) + cost_fn * int(fn)
    return {
        "n": n,
        "n_ham": ham_n,
        "n_spam": spam_n,
        "accuracy": (int(tn) + int(tp)) / n,
        "macro_f1": float(f1_score(y_t, y_p, average="macro", labels=[0, 1], zero_division=0)),
        "spam_precision": int(tp) / max(1, int(tp) + int(fp)),
        "spam_recall": int(tp) / max(1, spam_n),
        "ham_recall": int(tn) / max(1, ham_n),
        "ham_misfiled_rate": int(fp) / max(1, ham_n),
        "expected_cost": float(expected_cost),
        "cost_per_message": expected_cost / n,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def predict_at_threshold(p_spam: Iterable[float], threshold: float) -> np.ndarray:
    return (np.asarray(p_spam, dtype=float) >= threshold).astype(int)


def sweep_thresholds(
    y_true: Iterable[int],
    p_spam: Iterable[float],
    thresholds: Iterable[float] | None = None,
    cost_fp: float = 5.0,
    cost_fn: float = 1.0,
) -> pd.DataFrame:
    """Evaluate the full threshold grid so operating-point choices are auditable."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2)
    rows = []
    for t in thresholds:
        metrics = classification_report_dict(y_true, predict_at_threshold(p_spam, t), cost_fp, cost_fn)
        metrics["threshold"] = float(t)
        rows.append(metrics)
    return pd.DataFrame(rows)


def select_threshold(sweep: pd.DataFrame, policy: str) -> float:
    """Select an operating threshold from a validation-only sweep.

    Policies:
    - ``min_cost``: minimum expected cost, ties broken by higher macro-F1 then lower threshold.
    - ``max_macro_f1``: maximum macro-F1, ties broken by lower cost then lower threshold.
    """
    if sweep.empty:
        raise ValueError("Sweep table is empty")
    if policy == "min_cost":
        ordered = sweep.sort_values(["expected_cost", "macro_f1", "threshold"], ascending=[True, False, True])
    elif policy == "max_macro_f1":
        ordered = sweep.sort_values(["macro_f1", "expected_cost", "threshold"], ascending=[False, True, True])
    else:
        raise ValueError(f"Unknown threshold policy: {policy!r}")
    return float(ordered.iloc[0]["threshold"])


def bootstrap_metric_ci(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    metric: str = "macro_f1",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap confidence interval resampling message pairs."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    rng = np.random.default_rng(seed)
    n = len(y_t)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        values.append(classification_report_dict(y_t[idx], y_p[idx])[metric])
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "ci_low": float(np.quantile(arr, alpha / 2)),
        "ci_high": float(np.quantile(arr, 1 - alpha / 2)),
    }


def length_bucket(char_count: int) -> str:
    if char_count <= 40:
        return "<=40 chars"
    if char_count <= 80:
        return "41-80 chars"
    if char_count <= 160:
        return "81-160 chars"
    return ">160 chars"


def length_slice_report(texts, y_true, y_pred, cost_fp: float = 5.0, cost_fn: float = 1.0) -> list[dict[str, Any]]:
    """Slice metrics by message length to check short-message safety."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    buckets = [length_bucket(len(t)) for t in texts]
    order = ["<=40 chars", "41-80 chars", "81-160 chars", ">160 chars"]
    rows = []
    for b in order:
        mask = np.asarray([bk == b for bk in buckets], dtype=bool)
        if not mask.any():
            continue
        metrics = classification_report_dict(y_t[mask], y_p[mask], cost_fp, cost_fn)
        rows.append({"length_bucket": b, **metrics})
    return rows

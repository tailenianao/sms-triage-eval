"""Classifiers and baselines: Naive Bayes, logistic unit (full-batch GD), and rules."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from .features import build_vectorizer


def build_nb_pipeline(kind: str = "word_char", alpha: float = 0.1) -> Pipeline:
    """Multinomial Naive Bayes over a TF-IDF representation."""
    if alpha <= 0:
        raise ValueError("Laplace/Lidstone smoothing alpha must be positive")
    return Pipeline([("features", build_vectorizer(kind)), ("nb", MultinomialNB(alpha=alpha))])


class GDLogisticClassifier:
    """Single sigmoid unit trained by full-batch gradient descent on mean BCE.

    Mathematically this is unregularised (or L2-regularised) logistic regression
    without an optimizer's line search, implemented from scratch on sparse TF-IDF
    so that learning-rate dynamics (oscillation vs convergence) are directly visible.
    """

    def __init__(self, lr: float = 0.1, epochs: int = 250, l2: float = 0.0):
        if lr <= 0 or epochs <= 0 or l2 < 0:
            raise ValueError("Require lr > 0, epochs > 0, l2 >= 0")
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2

    def _bce_loss(self, z: np.ndarray, y: np.ndarray) -> float:
        # Stable softplus formulation: mean(log(1 + exp(z)) - y * z)
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    def fit(self, X, y, X_val=None, y_val=None):
        y = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0
        self.diverged = False
        self.history = {"train_loss": [], "val_loss": [], "weight_norm": []}

        for _ in range(self.epochs):
            z = np.asarray(X.dot(self.w)).ravel() + self.b
            p = expit(z)
            residual = p - y
            grad_w = np.asarray(X.T.dot(residual)).ravel() / n_samples + self.l2 * self.w
            grad_b = float(residual.mean())
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b

            z_new = np.asarray(X.dot(self.w)).ravel() + self.b
            loss = self._bce_loss(z_new, y)
            self.history["train_loss"].append(loss)
            self.history["weight_norm"].append(float(np.linalg.norm(self.w)))
            if X_val is not None and y_val is not None:
                yv = np.asarray(y_val, dtype=np.float64)
                zv = np.asarray(X_val.dot(self.w)).ravel() + self.b
                self.history["val_loss"].append(self._bce_loss(zv, yv))

            if not np.isfinite(loss) or np.linalg.norm(self.w) > 1e6:
                self.diverged = True
                break
        return self

    def predict_proba(self, X) -> np.ndarray:
        z = np.asarray(X.dot(self.w)).ravel() + self.b
        p = expit(z)
        return np.column_stack([1.0 - p, p])


DEFAULT_KEYWORD_PATTERNS: tuple[str, ...] = (
    r"\bfree entry\b",
    r"\bclaim (?:now|your|prize|cash)\b",
    r"\bprize\b",
    r"\bwinner\b",
    r"\bcongratulations\b",
    r"\burgent\b",
    r"\bcall now\b",
    r"\bcash prize\b",
    r"\bfree gift\b",
    r"\bcontract\b",
    r"\btext txt\b",
    r"\bringtone\b",
    r"\bdebt\b",
    r"\bloan\b",
    r"\bcasino\b",
)


class KeywordSpamBaseline:
    """Transparent rule baseline over regex keyword patterns (no training)."""

    def __init__(self, patterns: tuple[str, ...] = DEFAULT_KEYWORD_PATTERNS):
        self.patterns = tuple(patterns)
        self.regexes = [re.compile(p, flags=re.IGNORECASE) for p in self.patterns]

    def score(self, texts) -> np.ndarray:
        out = np.empty(len(texts), dtype=float)
        for i, t in enumerate(texts):
            hits = sum(1 for r in self.regexes if r.search(t))
            out[i] = hits
        return out

    def predict(self, texts) -> np.ndarray:
        return (self.score(texts) >= 1).astype(int)


class MajorityClassBaseline:
    """Always predicts the majority training class."""

    def fit(self, y) -> "MajorityClassBaseline":
        y = np.asarray(y)
        self.majority_class_ = int(np.bincount(y, minlength=2).argmax())
        return self

    def predict(self, X) -> np.ndarray:
        return np.full(len(X), self.majority_class_, dtype=int)


def explain_message(pipe: Pipeline, text: str, top_k: int = 5) -> dict[str, Any]:
    """Decompose a prediction into log-odds prior and per-feature contributions.

    For Multinomial NB on TF-IDF, the unnormalised log-odds score decomposes linearly:
        log P(spam|x) - log P(ham|x) = log(P(spam)/P(ham))
                                      + sum_j x_j * (log P(f_j|spam) - log P(f_j|ham)).
    Each term x_j * delta_j shows how much evidence feature j adds toward spam
    (positive) or toward ham (negative).
    """
    features: FeatureUnion = pipe.named_steps["features"]
    nb: MultinomialNB = pipe.named_steps["nb"]
    classes = list(nb.classes_)
    idx_ham = classes.index(0)
    idx_spam = classes.index(1)

    X = features.transform([text])
    log_ratio_weights = nb.feature_log_prob_[idx_spam] - nb.feature_log_prob_[idx_ham]
    names = np.asarray(features.get_feature_names_out())
    contributions = X.multiply(log_ratio_weights).tocoo()
    pairs = [(str(names[col]), float(val)) for col, val in zip(contributions.col, contributions.data)]
    pairs.sort(key=lambda kv: abs(kv[1]), reverse=True)
    top = sorted(pairs[:top_k], key=lambda kv: kv[1], reverse=True)

    log_prior_ratio = float(nb.class_log_prior_[idx_spam] - nb.class_log_prior_[idx_ham])
    p_spam = float(pipe.predict_proba([text])[0, idx_spam])
    return {
        "p_spam": p_spam,
        "log_prior_ratio": log_prior_ratio,
        "top_contributions": [{"feature": k, "contribution": round(v, 4)} for k, v in top],
        "sum_top_contributions": round(sum(v for _, v in top), 4),
    }

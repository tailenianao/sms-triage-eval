"""TF-IDF feature representations for SMS text."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

VALID_KINDS = ("word", "char", "word_char")


def build_vectorizer(kind: str = "word_char") -> FeatureUnion:
    """Build a TF-IDF FeatureUnion.

    - ``word``: word unigrams + bigrams. ``token_pattern`` keeps single-character
      tokens (e.g. ``u``, ``2``) that scikit-learn's default pattern drops.
    - ``char``: word-boundary character 3-5-grams, robust to partial fragments.
    - ``word_char``: concatenation of both blocks.
    """
    if kind not in VALID_KINDS:
        raise ValueError(f"kind must be one of {VALID_KINDS}, got {kind!r}")

    parts = []
    if kind in ("word", "word_char"):
        parts.append(
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    token_pattern=r"(?u)\b\w+\b",
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            )
        )
    if kind in ("char", "word_char"):
        parts.append(
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            )
        )
    return FeatureUnion(parts)

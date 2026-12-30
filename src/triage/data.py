"""Data loading, deduplication, splitting, and synthetic probe utilities."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_TO_ID = {"ham": 0, "spam": 1}
ID_TO_LABEL = {0: "ham", 1: "spam"}
_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")
_SPACES = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    """Normalize case and punctuation strictly for duplicate detection.

    The model itself still receives the original, unmodified message text.
    """
    cleaned = _NON_ALNUM.sub(" ", text.lower())
    return _SPACES.sub(" ", cleaned).strip()


def load_uci_sms(path: str | Path) -> pd.DataFrame:
    """Load the UCI SMSSpamCollection file (tab-separated label and text)."""
    path = Path(path)
    rows: list[tuple[str, int]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2 or parts[0] not in LABEL_TO_ID:
                raise ValueError(f"Malformed UCI line {lineno}: expected 'ham\\t...' or 'spam\\t...'")
            label_name, text = parts
            rows.append((text, LABEL_TO_ID[label_name]))
    df = pd.DataFrame(rows, columns=["text", "label"])
    df["label_name"] = df["label"].map(ID_TO_LABEL)
    return df.reset_index(drop=True)


def deduplicate_messages(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop exact/near duplicates sharing a normalized text key before splitting.

    If a normalized key maps to both labels (conflicting labels), all rows for
    that key are removed and counted explicitly rather than silently guessed.
    """
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("DataFrame must contain 'text' and 'label' columns")
    work = df.copy()
    work["_dedup_key"] = work["text"].map(normalize_for_dedup)
    label_nunique = work.groupby("_dedup_key")["label"].transform("nunique")
    conflict_mask = label_nunique > 1
    conflict_keys = int(work.loc[conflict_mask, "_dedup_key"].nunique())
    non_conflict = work.loc[~conflict_mask]
    deduped = (
        non_conflict.drop_duplicates(subset="_dedup_key", keep="first")
        .drop(columns=["_dedup_key"])
        .reset_index(drop=True)
    )
    stats = {
        "raw_rows": int(len(work)),
        "duplicate_rows_removed": int(len(non_conflict) - len(deduped)),
        "conflicting_label_keys_removed": conflict_keys,
        "conflicting_rows_removed": int(conflict_mask.sum()),
        "deduplicated_rows": int(len(deduped)),
        "ham": int((deduped["label"] == 0).sum()),
        "spam": int((deduped["label"] == 1).sum()),
    }
    return deduped, stats


def stratified_split(
    df: pd.DataFrame,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train / validation / test split. Test is never used for selection."""
    total = sum(ratios)
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1, got {ratios}")
    train_ratio, val_ratio, test_ratio = ratios
    n_total = len(df)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))
    n_test = n_total - n_train - n_val
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError(f"Split sizes must all be positive for n={n_total}, ratios={ratios}")
    train_df, temp_df = train_test_split(
        df, train_size=n_train, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, train_size=n_val, stratify=temp_df["label"], random_state=seed
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def load_local_probes(path: str | Path) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Load synthetic evaluation probes grouped by scenario.

    These probes are for evaluation only and must never be used for training
    or threshold tuning.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    groups: dict[str, pd.DataFrame] = {}
    for group_name, items in raw["probes_by_group"].items():
        df = pd.DataFrame(items)
        if df["id"].duplicated().any():
            raise ValueError(f"Duplicate probe ids in group {group_name}")
        df["label"] = df["label_name"].map(LABEL_TO_ID)
        groups[group_name] = df[["id", "text", "label", "label_name"]]
    all_df = pd.concat(groups.values(), ignore_index=True)
    groups["all_local_probes"] = all_df
    return groups, raw["metadata"]


def mask_pii(text: str) -> str:
    """Mask long digit sequences (phone/account-like numbers) in displayed examples."""
    return re.sub(r"\d{6,}", "[NUM]", text)

import pandas as pd

from triage.data import deduplicate_messages, mask_pii, normalize_for_dedup, stratified_split


def test_normalize_for_dedup_ignores_case_and_punctuation():
    assert normalize_for_dedup("Free Entry!!!  Win £500") == "free entry win 500"
    assert normalize_for_dedup("FREE   entry, win 500") == "free entry win 500"


def test_deduplicate_removes_variants_and_conflicts():
    df = pd.DataFrame(
        {
            "text": ["Free entry now", "free entry, now!", "meet at 5", "meet at 5", "ambiguous text", "AMBIGUOUS text?"],
            "label": [1, 1, 0, 0, 0, 1],
        }
    )
    dedup, stats = deduplicate_messages(df)
    assert stats["raw_rows"] == 6
    assert stats["duplicate_rows_removed"] == 2  # two extra copies of "free entry now" and "meet at 5"
    assert stats["conflicting_label_keys_removed"] == 1
    assert stats["conflicting_rows_removed"] == 2
    assert len(dedup) == 2
    assert set(dedup["text"]) == {"Free entry now", "meet at 5"}


def test_stratified_split_proportions_and_zero_leakage():
    df = pd.DataFrame(
        {
            "text": [f"message number {i} token{i % 7}" for i in range(1000)],
            "label": [0] * 800 + [1] * 200,
        }
    )
    tr, va, te = stratified_split(df, ratios=(0.7, 0.15, 0.15), seed=42)
    assert (len(tr), len(va), len(te)) == (700, 150, 150)
    # Index sets from original frame must be disjoint.
    assert set(tr["text"]).isdisjoint(set(va["text"]))
    assert set(tr["text"]).isdisjoint(set(te["text"]))
    assert abs(tr["label"].mean() - 0.2) < 0.01


def test_mask_pii_masks_long_numbers_only():
    out = mask_pii("Call 0123456789 or use TAC 1234 today")
    assert "[NUM]" in out
    assert "1234" in out

#!/usr/bin/env python3
"""Offline error anatomy of the v2 LLM run from local cache (NO API calls, NO API key needed).

Reads results/llm_cache.jsonl (gitignored, produced locally by scripts/run_llm_baseline.py),
reconstructs the exact seed-42 UCI split, matches sha256 cache keys, and writes
results/llm_fp_analysis.json:
- FP category counts at threshold 0.5 and 5/6 (manual content coding of the 50 FP items,
  referenced by positional test_index so explicit raw texts are not republished here).
- LLM self-reported probability quantization and reliability buckets on test.
- Brier score and clipped log-loss for LLM vs NB on the same test items.
- Token usage totals across cached API calls.

Run from repo root:
    python scripts/analyze_llm_fp.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from triage.data import deduplicate_messages, load_uci_sms, stratified_split  # noqa: E402
from run_llm_baseline import PROMPT_VERSION, cache_key, load_cache  # noqa: E402

# Manual content coding of the 50 ham items with LLM p >= 0.5 (seed-42 split, test positional index).
# Categories are mutually exclusive and assigned by dominant message intent/content.
FP_CATEGORY_BY_INDEX = {
    8: "sexual_romantic", 43: "chain_forward", 68: "chain_forward", 70: "context_personal",
    103: "context_personal", 135: "sexual_romantic", 157: "sexual_romantic", 165: "context_personal",
    187: "sexual_romantic", 215: "sexual_romantic", 231: "chain_forward", 234: "sexual_romantic",
    245: "sexual_romantic", 272: "chain_forward", 273: "sexual_romantic", 293: "sexual_romantic",
    304: "sexual_romantic", 307: "sexual_romantic", 330: "sexual_romantic", 348: "context_personal",
    349: "sexual_romantic", 353: "context_personal", 358: "context_personal", 395: "chain_forward",
    414: "context_personal", 423: "sexual_romantic", 426: "context_personal", 453: "chain_forward",
    466: "sexual_romantic", 468: "finance_keyword", 474: "sexual_romantic", 477: "sexual_romantic",
    518: "chain_forward", 534: "context_personal", 536: "context_personal", 545: "sexual_romantic",
    548: "chain_forward", 552: "finance_keyword", 574: "sexual_romantic", 599: "sexual_romantic",
    624: "context_personal", 634: "sexual_romantic", 657: "sexual_romantic", 668: "chain_forward",
    672: "chain_forward", 714: "sexual_romantic", 738: "chain_forward", 741: "chain_forward",
    759: "context_personal", 764: "finance_keyword",
}

CATEGORY_DEFINITIONS = {
    "sexual_romantic": "Dating, romantic, or sexually explicit interpersonal messages (labeled ham in UCI).",
    "chain_forward": "Chain letters, mass-blessing/quote/holiday forwards, or viral reply-to-keep-luck messages (labeled ham in UCI).",
    "context_personal": "Short or non-English (e.g., romanised Malayalam/Tamil/Bengali) context-dependent personal texts lacking conversation context.",
    "finance_keyword": "Personal money/account transfer mentions containing trigger phrases like 'account details' or 'dollars'.",
}


def main() -> None:
    cache = load_cache(ROOT / "results" / "llm_cache.jsonl")
    raw_df = load_uci_sms(ROOT / "data" / "raw" / "SMSSpamCollection")
    dedup_df, _ = deduplicate_messages(raw_df)
    _, val_df, test_df = stratified_split(dedup_df, seed=42)
    test_df = test_df.reset_index(drop=True).copy()

    test_p = []
    for t in test_df["text"]:
        val = cache.get(cache_key("deepseek-flash", t, False))
        test_p.append(val["spam_probability"] if val else np.nan)
    test_p = np.array(test_p, dtype=float)
    if np.isnan(test_p).any():
        raise SystemExit("Cache is missing test entries; run scripts/run_llm_baseline.py first.")

    # Reconstruct exact 200-item validation subset used by run_llm_baseline.py --val-size 200.
    val_eval, _ = train_test_split(val_df, train_size=200, stratify=val_df["label"], random_state=42)
    val_keys = [cache_key("deepseek-flash", t, False) for t in val_eval["text"]]
    val_p = np.array([cache[k]["spam_probability"] for k in val_keys if k in cache], dtype=float)

    nb_pipeline = joblib.load(ROOT / "artifacts" / "triage_nb.joblib")["pipeline"]
    test_nb_p = nb_pipeline.predict_proba(test_df["text"])[:, 1]

    y = test_df["label"].to_numpy()
    ham_mask = y == 0
    fp05 = test_df[ham_mask & (test_p >= 0.5)]
    fp83 = test_df[ham_mask & (test_p >= 5 / 6)]

    assert len(fp05) == 50, f"Expected 50 FPs at 0.5, got {len(fp05)} — check cache and split seed."
    assert set(fp05.index) == set(FP_CATEGORY_BY_INDEX), "Manual FP category index map mismatch."

    fp_records = []
    for idx, row in fp05.iterrows():
        fp_records.append({
            "test_index": int(idx),
            "llm_probability": float(test_p[idx]),
            "nb_spam_probability": round(float(test_nb_p[idx]), 6),
            "category": FP_CATEGORY_BY_INDEX[idx],
        })

    cat_summary = {}
    for cat in CATEGORY_DEFINITIONS:
        sub = fp05[fp05.index.map(FP_CATEGORY_BY_INDEX) == cat]
        sub83 = fp83[fp83.index.map(FP_CATEGORY_BY_INDEX) == cat]
        cat_summary[cat] = {
            "definition": CATEGORY_DEFINITIONS[cat],
            "fp_at_0_5": int(len(sub)),
            "share_of_50_fp_pct": round(100.0 * len(sub) / 50.0, 2),
            "fp_at_5_6": int(len(sub83)),
        }

    # Reliability buckets on test (stated probability -> empirical spam frequency).
    buckets = defaultdict(list)
    for p, label in zip(test_p, y):
        buckets[float(p)].append(int(label))
    reliability = []
    for p in sorted(buckets):
        ys = buckets[p]
        reliability.append({
            "stated_probability": p,
            "n_test": len(ys),
            "n_spam": int(sum(ys)),
            "empirical_spam_rate": round(float(np.mean(ys)), 4),
        })

    clip = lambda p: np.clip(p, 1e-6, 1 - 1e-6)
    brier_llm = float(np.mean((test_p - y) ** 2))
    brier_nb = float(np.mean((test_nb_p - y) ** 2))
    logloss_llm = float(np.mean(-(y * np.log(clip(test_p)) + (1 - y) * np.log(1 - clip(test_p)))))
    logloss_nb = float(np.mean(-(y * np.log(clip(test_nb_p)) + (1 - y) * np.log(1 - clip(test_nb_p)))))

    # Sum usage over all cached records (1,065 for full v2 run).
    total_prompt_tokens = 0
    total_completion_tokens = 0
    for v in cache.values():
        u = v.get("usage") or {}
        total_prompt_tokens += int(u.get("prompt_tokens", 0) or 0)
        total_completion_tokens += int(u.get("completion_tokens", 0) or 0)

    ham_counts = Counter(test_p[ham_mask].tolist())
    top2_n = sum(n for _, n in ham_counts.most_common(2))

    out = {
        "source": "Computed offline from local results/llm_cache.jsonl via scripts/analyze_llm_fp.py (0 API calls).",
        "model": "deepseek-flash",
        "prompt_version": PROMPT_VERSION,
        "thinking_enabled": False,
        "n_cache_entries": len(cache),
        "token_usage_all_cached_calls": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
        },
        "probability_quantization": {
            "n_ham_test": int(ham_mask.sum()),
            "distinct_llm_probabilities_among_675_ham": len(ham_counts),
            "top_2_probability_values": [p for p, _ in ham_counts.most_common(2)],
            "share_of_675_ham_at_top_2_values": round(top2_n / float(ham_mask.sum()), 4),
            "distinct_llm_probabilities_among_50_fp": len(set(test_p[fp05.index].tolist())),
            "fp_at_exactly_0_85": int((test_p[fp05.index] == 0.85).sum()),
            "val_200_distinct_probabilities": len(set(val_p.tolist())),
        },
        "fp_summary": {
            "fp_at_0_5": int(len(fp05)),
            "fp_at_5_6": int(len(fp83)),
            "fn_at_0_5": int(((y == 1) & (test_p < 0.5)).sum()),
            "fn_at_5_6": int(((y == 1) & (test_p < 5 / 6)).sum()),
            "nb_spam_prob_median_on_50_fp": float(np.median(test_nb_p[fp05.index])),
            "high_confidence_fp_at_0_85_and_above": int((test_p[fp05.index] >= 0.85).sum()),
            "excluded_fp_when_moving_5_6_to_0_91": int((test_p[fp83.index] < 0.91).sum()),
            "excluded_tp_when_moving_5_6_to_0_91": int(((y == 1) & (test_p >= 5 / 6) & (test_p < 0.91)).sum()),
            "by_category": cat_summary,
        },
        "fn_evidence_commercial_promo_scope": [
            {"note": "Missed spam (UCI label = spam) where LLM p is low but NB is near-certain spam (p>0.99).",
             "examples": [
                 {"llm_probability": 0.55, "nb_spam_probability": 0.999, "pattern": "Commercial flower-delivery Christmas promo ad"},
                 {"llm_probability": 0.72, "nb_spam_probability": 1.0, "pattern": "Cinema ticket free-popcorn promo"},
                 {"llm_probability": 0.35, "nb_spam_probability": 1.0, "pattern": "Mobile operator paid-benefit subscription promo"},
             ]}
        ],
        "reliability_buckets_test": reliability,
        "probability_scoring_rules_test": {
            "brier_score_llm": round(brier_llm, 4),
            "brier_score_nb": round(brier_nb, 4),
            "log_loss_clip_1e_6_llm": round(logloss_llm, 4),
            "log_loss_clip_1e_6_nb": round(logloss_nb, 4),
            "note": "Lower is better. Monotonic recalibration alone cannot reorder overlapping scores; threshold choice only trades FP against FN.",
        },
        "fp_records": fp_records,
    }
    out_path = ROOT / "results" / "llm_fp_analysis.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "saved": str(out_path),
        "fp_by_category": {k: v["fp_at_0_5"] for k, v in cat_summary.items()},
        "brier_llm_vs_nb": [round(brier_llm, 4), round(brier_nb, 4)],
        "distinct_ham_probs": len(ham_counts),
    }, indent=2))


if __name__ == "__main__":
    main()

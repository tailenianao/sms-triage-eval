# Model Card — Cost-Sensitive SMS Triage (Multinomial Naive Bayes)

## Model summary
- **Type:** Multinomial Naive Bayes (`alpha = 0.1` chosen by 5-fold CV on train, mean CV macro-F1 0.9746).
- **Features:** sublinear TF-IDF union of word 1–2 grams (`min_df=2`, single-character tokens kept) and character-boundary 3–5 grams (`min_df=3`). Selected representation: `word_char`.
- **Operating point:** $P(\text{spam}) \ge 0.8333$ ($5/6$), derived from a scenario cost ratio $C_{FP} : C_{FN} = 5 : 1$ (burying one legitimate message costs 5 times as much as letting one spam through).
- **Training data:** 3591 messages from deduplicated UCI SMS Spam Collection (5,130 unique messages after removing 444 duplicates and 0 conflicting-label groups; stratified split 3591/770/769, seed 42).

## Intended use
- Evaluating cost-sensitive text classification, threshold auditing, and domain-shift measurement.
- Suggesting a label to a human reader (**sort-only, never auto-delete**).

## Out-of-scope use
- Automatic blocking or deletion without human review.
- Production fraud screening without local-language retraining, probability calibration, and human escalation.
- High-stakes decisions where false-negative or false-positive harm is unbounded.

## Verified performance (`scripts/run_experiments.py`, seed 42)

| Dataset / slice | n (ham / spam) | Threshold | Macro-F1 | Spam recall | Ham misfiled | Expected cost |
|---|---:|---:|---:|---:|---:|---:|
| UCI held-out test | 769 (675 / 94) | 5/6 | **0.9781** | 0.9255 | 0 / 675 (0.0%) | 7 |
| UCI held-out test | 769 (675 / 94) | 0.5 | 0.9753 | 0.9362 | 2 / 675 (0.30%) | 16 |
| Synthetic local probes — all | 96 (58 / 38) | 5/6 | 0.7922 | 0.6316 | 4 / 58 (6.90%) | 34 |
| Synthetic local probes — all | 96 (58 / 38) | 0.5 | 0.7653 | 0.6579 | 8 / 58 (13.79%) | 53 |
| Synthetic local probes — Malaysian context | 48 (28 / 20) | 5/6 | 0.6719 | 0.4500 | 3 / 28 | 26 |

Test macro-F1 95% bootstrap CI: [0.9597, 0.9935]. Always treat `results/metrics.json` as the canonical source for exact values.

## Limitations and ethical considerations
1. **Domain shift:** The model's top discriminative tokens come from UK/Singaporean English spam. Malay words such as `pinjaman` and `baucar` carry little or no weight, so Malay phishing SMS without round-number tokens can score below `0.1`. On the Malaysian-context probe group at 5/6, spam recall is 0.4500 (11 of 20 local scams missed).
2. **Whose errors matter:** A 5:1 ratio protects recipients from buried messages but tolerates hidden local scams. Lowering the threshold to `0.5` increases local spam recall to 0.6579 while raising local ham misfiles from 4 to 8 and raising weighted cost from 34 to 53.
3. **Synthetic probe limitation:** Local probes are LLM-authored synthetic items, not real user-collected SMS. Their results are qualitative stress tests, not population prevalence estimates.
4. **Probability miscalibration:** NB scores concentrate near 0 and 1. Calibrate on validation data before interpreting `P(spam)` as a calibrated frequency.
5. **Slice-denominator care:** The `≤40 chars` UCI test slice contains 230 ham and 0 spam, so binary macro-F1 on that slice is not informative about spam detection.

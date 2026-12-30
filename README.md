# Cost-Sensitive SMS Triage & Domain-Shift Evaluation

**English** | [简体中文](README.zh-CN.md)

[![CI](https://github.com/tailenianao/sms-triage-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/tailenianao/sms-triage-eval/actions/workflows/ci.yml)

A reproducible study of **operating-point decisions under asymmetric error costs** — and of why model choice and probability calibration cannot be separated from the target domain. It compares a trained classical model (TF-IDF + Multinomial Naive Bayes) against a zero-shot LLM (`deepseek-flash` API, thinking disabled) on **identical data splits, cost functions, and evaluation probes**.

**Headline finding — opposite winners in different domains:**

- On **in-domain UCI test data** (n = 769), trained TF-IDF + Naive Bayes wins decisively: **0.9781 macro-F1** with **0/675 ham misfiles** (expected cost **7** at threshold 5/6), versus **0.8705 macro-F1** and **41 ham misfiles** (cost **213**) for zero-shot `deepseek-flash` at the same fixed 5/6 threshold.
- On **Malaysian-context evaluation probes** (Manglish / Malay / RM prices), the zero-shot LLM wins completely at threshold 5/6: **1.0000 macro-F1, 100% spam recall, 0/28 ham misfiles (cost 0)**, versus **0.6719 macro-F1** and **11/20 local scams missed** for Naive Bayes.

![Naive Bayes vs zero-shot LLM across domains](figures/fig5_nb_vs_llm.svg)

> **Critical caveat on the local probe result:** the 96 local probes are **LLM-authored synthetic messages**, not real user-collected SMS. A modern LLM may recognise LLM-written synthetic scams more easily because they share prototypical phrasing ("synthetic-style familiarity"), so `1.0000` on synthetic probes is **not** a production accuracy guarantee. What the contrast still demonstrates cleanly is Naive Bayes's brittle vocabulary dependence on unseen Malay terms — and how benchmark choice reverses the model ranking.

---

## Quickstart (Classical Model — Fully Local)

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .
python scripts/download_data.py
python scripts/run_experiments.py  # ~30s, seed 42
python -m pytest                   # 22 offline unit tests
python app.py                      # Interactive Gradio demo at http://127.0.0.1:7860
```

Binary model pickles are excluded via `.gitignore`. On first run, `python app.py` automatically downloads the official UCI dataset, fits the NB model (~5–10 seconds), and caches `artifacts/triage_nb.joblib` locally.

---

## 1. Classical Baseline Results (verified locally, seed 42)

**Held-out UCI test** (n = 769: 675 ham, 94 spam; deduplicated before stratified split into 3591/770/769):

| Model | Threshold | Accuracy | Macro-F1 | Spam recall | Ham misfiled (FP) | Expected cost ($5\cdot FP + 1\cdot FN$) |
|---|---:|---:|---:|---:|---:|---:|
| Majority class (always ham) | — | 87.78% | 0.4675 | 0.0000 | 0 / 675 | 94 |
| Keyword rules (15 regex patterns) | rule hit | 90.38% | 0.6604 | 0.2340 | 2 / 675 | 82 |
| Full-batch GD logistic regression | 0.5 (val-selected lr=10) | 97.53% | 0.9375 | 0.8085 | 1 / 675 | 23 |
| **TF-IDF + Multinomial NB** | **5/6 ≈ 0.833** | **99.09%** | **0.9781** | **0.9255** | **0 / 675** | **7** |
| TF-IDF + Multinomial NB | 0.5 | 98.96% | 0.9753 | 0.9362 | 2 / 675 | 16 |

*Test macro-F1 95% bootstrap CI (1,000 resamples): **[0.9597, 0.9935]**. Repeated 5-fold CV on train: **0.9720 ± 0.0074** macro-F1. Selected features via 5-fold CV on train: `word_char` + `alpha = 0.1` (CV macro-F1 0.9746, short-ham misfile rate 0.36%).*

**Local synthetic probes — classical NB at threshold 5/6:**

| Local probe group | Macro-F1 | Spam recall | Ham misfiled | Expected cost |
|---|---:|---:|---:|---:|
| All local probes (n=96: 58 ham, 38 spam) | **0.7922** | 0.6316 (24/38) | 4 / 58 | 34 |
| Malaysian context (n=48) | 0.6719 | 0.4500 (9/20) | 3 / 28 | 26 |
| F&B owner orders (n=24) | 0.9545 | 1.0000 (8/8) | 1 / 16 | 5 |
| Short & adversarial (n=24) | 0.8634 | 0.7000 (7/10) | 0 / 14 | 3 |

![Domain shift from UCI test to synthetic local probes](figures/fig4_domain_gap.svg)

---

## 2. Zero-Shot LLM vs. Classical NB (Real API Run — Executed & Verified)

**Model & run configuration:** `deepseek-flash` via `https://api.deepseek.com`, **thinking disabled** (`thinking: {"type": "disabled"}`), `temperature = 0`, JSON-object output (`response_format: {"type": "json_object"}`), prompt version `llm-triage-v2`. SMS text is passed JSON-encoded inside an untrusted-data instruction with an explicit rule never to obey embedded instructions. Full run: **769/769 test messages scored (0 parse failures)**, **200/200 validation messages scored**, **96/96 local probes scored**, cached in `results/llm_cache.jsonl` (gitignored) and summarised in `results/llm_metrics.json`.

### Head-to-head on held-out UCI test (n = 769)

| Model | Operating threshold | Macro-F1 | Spam precision | Spam recall | Ham misfiled (FP) | Expected cost |
|---|---:|---:|---:|---:|---:|---:|
| NB | Fixed 5/6 (0.8333) | **0.9781** | **1.0000** | 0.9255 | **0 / 675** | **7** |
| LLM zero-shot | Fixed 0.5 | 0.8639 | 0.6429 | **0.9574** | 50 / 675 | 254 |
| LLM zero-shot | Fixed 5/6 (0.8333) | 0.8705 | 0.6772 | 0.9149 | 41 / 675 | 213 |
| LLM zero-shot | Validation-min-cost **0.91** (tuned on 200 val only) | 0.9149 | 0.9359 | 0.7766 | 5 / 675 | 46 |

### Head-to-head on local probes at fixed 5/6 threshold

| Local probe group | NB macro-F1 (cost) | LLM zero-shot macro-F1 (cost) |
|---|---:|---:|
| All local probes (n=96) | 0.7922 (34) | **1.0000 (0)** |
| Malaysian context (n=48) | 0.6719 (26) | **1.0000 (0)** |
| F&B owner orders (n=24) | 0.9545 (5) | **1.0000 (0)** |
| Short & adversarial incl. prompt-injection strings (n=24) | 0.8634 (3) | **1.0000 (0)** |

### What this experiment actually proves (and what it does not)

1. **UCI disagreement is two-sided — and commercial promos explain FNs, NOT the 50 FPs (verified from local cache):** At threshold 0.5 the LLM catches **95.7%** of UCI spam (only 4 misses) but misfiles **50 legitimate messages** (spam precision 0.643). We matched all 50 FP texts from the local cache and manually coded them (`results/llm_fp_analysis.json`): **23 (46%) are romantic/sexually explicit interpersonal messages** and **12 (24%) are chain-letter / blessing / greeting forwards** (both labelled ham in UCI, both scoring 0.85–0.97 by the LLM), **12 (24%) are short or romanised non-English context-free personal texts**, and **3 (6%) contain money/account keywords**. Label-scope mismatch on **commercial promotions** instead explains several **false negatives (missed spam)** — routine flower/cinema/operator promos scored `p = 0.35–0.75` because our v2 prompt only counted *deceptive* mass marketing as spam (NB scores these ~1.0 and catches them). *We had initially hypothesised promos caused the FPs; inspecting the cache refuted that hypothesis for FPs.*
2. **LLM probabilities are coarse verbalised buckets, not calibrated posteriors:** Across 675 test ham messages the LLM outputs only **13 distinct probability values** (78.5% sit at just `0.05` or `0.02`), and **32 of the 50 FPs** sit at exactly `0.85` — a bucket whose empirical spam rate on test is only **20% (8/40)**. Brier score on test is **0.0562** (LLM) vs **0.0084** (NB); clipped log-loss is **0.1952** vs **0.0647**. Moving from 5/6 to the validation-min-cost threshold of **0.91** (tuned strictly on 200 validation messages, never on test) cuts test ham misfiles from **41 to 5** and expected cost from **213 to 46** (~4.6×) — mechanically by dropping the entire `p = 0.85` and `p = 0.90` groups, which also discards **13 true positives** (spam recall 91.5% → 77.7%). Because FP and FN scores overlap, **monotonic recalibration (Platt/isotonic) alone cannot fix this ranking overlap** without changing prompt labels or features.
3. **Domain shift flips the ranking — with a synthetic-benchmark caveat:** NB is trained on late-2000s UK/Singaporean English; on Malaysian-context probes its spam recall collapses to 45% (misses 11/20 scams), and lowering its threshold to 0.5 makes weighted cost *worse* (34 → 53). Zero-shot LLM scores 1.0000 across all three local probe groups at 5/6, catching even prompt-injection-style scam strings. **But** LLM-written synthetic probes are cleaner and more prototypical than messy real-world SMS; because the probes were LLM-authored, a strong LLM's perfect score may partly reflect shared generator/tester priors. The defensible conclusion is not "LLMs solve spam classification," but: **classical models overfit benchmark vocabulary, LLM probabilities require domain-specific validation thresholds, and synthetic LLM benchmarks need human-authored real-world confirmation.**
4. **Cost and operational trade-off:** Naive Bayes runs locally in-process with zero per-call API cost and zero data egress to third-party APIs. The LLM run made **1,065** external API requests (769 test + 200 validation + 96 local probes), consuming **239,474 prompt + 11,715 completion tokens (~251k total)** — just **224.6 input and 11.0 output tokens per message on average**. In latency- or privacy-sensitive deployments a hybrid cascade (cheap NB filter + LLM review for uncertain cases) is a natural engineering alternative.

### Error anatomy of the UCI false positives (executed offline on local cache)

Computed deterministically from `llm_cache.jsonl` by `scripts/analyze_llm_fp.py` (**0 extra API calls**; reproducible JSON in `results/llm_fp_analysis.json`). Manual content categories are stored by positional `test_index` in the seed-42 test split so explicit raw strings are not republished.

| Manual FP category (all UCI label = ham) | Typical content | FP @ 0.5 | Share of 50 FPs | FP @ 5/6 |
|---|---|---:|---:|---:|
| Romantic / sexual interpersonal | Personal flirting, dating, explicit sexual chat between individuals | **23** | **46%** | **23** |
| Chain-letter / greeting forwards | "Send to your valued friends or lose your luck", festival/quote mass forwards | **12** | **24%** | **12** |
| Context-free personal / non-English | Short replies without thread context, romanised Tamil/Malayalam/Bengali messages | 12 | 24% | 4 |
| Finance-keyword personal mentions | Personal transfer notes mentioning "account details" or "dollars" | 3 | 6% | 2 |
| **Total** | | **50** | **100%** | **41** |

- **Why NB avoids all 50:** On these exact 50 items, NB's median predicted spam probability is **2.6 × 10⁻⁶** (0.00026%). UCI's ham training pool already contains many romantic texts and greeting forwards, so NB learns UCI's empirical label convention — a strength in-domain that becomes a liability out-of-domain (Section 3).
- **Why 0.91 works mechanically on FP count but hurts recall:** **35 of the 50 FPs (70%)** have `p >= 0.85`, and 32 sit at `p = 0.85` alone. Moving threshold from 5/6 to 0.91 removes 36 FPs (the `0.85` and `0.90` buckets) but simultaneously removes 13 spam TPs from those same buckets.

**Selected LLM probability buckets on UCI test (n = 769; all 17 buckets in `llm_fp_analysis.json`):**

| LLM stated `spam_probability` | Messages in bucket | Actual spam | Empirical spam rate |
|---:|---:|---:|---:|
| 0.02 | 253 | 0 | 0.0% |
| 0.05 | 279 | 2 | 0.72% |
| 0.15 | 59 | 0 | 0.0% |
| 0.35 | 32 | 2 | 6.25% |
| 0.55 | 9 | 2 | 22.2% |
| **0.85** | **40** | **8** | **20.0%** |
| 0.90 | 9 | 5 | 55.6% |
| 0.97 | 34 | 31 | 91.2% |

The model's verbalised `0.85` bucket is empirically 20% spam on this dataset — direct evidence of coarse, non-calibrated confidence estimates (and near-zero separation between `0.35` and `0.85` buckets: 6.25% vs 20.0%).

### Prompt ablation result: label-aligned v3 (executed live via API — post-hoc ablation)

We ran `scripts/run_prompt_ablation.py --val-size 200` against `deepseek-flash` (thinking disabled, prompt version `llm-triage-v3-ucilabel`). It explicitly classifies (i) non-deceptive commercial promotions as `spam` and (ii) non-commercial interpersonal messages (including romantic/explicit texts and chain greetings that request neither money nor data) as `ham`. Full run: **769/769 test, 200/200 validation, 96/96 local probes scored, 0 parse failures**. Smoke-test items (60 test + 60 val) were subsets of the full run and were served from the separate v3 cache without re-billing (**1,065 unique API messages total**). Raw metrics: `results/llm_ablation_metrics.json`.

**UCI test comparison (n = 769):**

| Prompt | Operating threshold | Macro-F1 | Spam precision | Spam recall | FP | FN | Expected cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2 (scam / deceptive-marketing framing) | Fixed 0.5 | 0.8639 | 0.6429 | 0.9574 | 50 | 4 | 254 |
| **v3 (label-aligned)** | Fixed 0.5 | **0.9277** | **0.7982** | **0.9681** | **23** | **3** | **118** |
| v2 | Fixed 5/6 (0.8333) | 0.8705 | 0.6772 | 0.9149 | 41 | 8 | 213 |
| **v3 (label-aligned)** | Fixed 5/6 (0.8333) | **0.9536** | **0.8750** | **0.9681** | **13** | **3** | **68** |
| v2 (val-selected threshold) | 0.91 (on 200 val) | 0.9149 | 0.9359 | 0.7766 | 5 | 21 | 46 |
| **v3 (val-selected threshold)** | 0.91 (on 200 val) | **0.9487** | **0.9756** | **0.8511** | **2** | **14** | **24** |

**Local synthetic probe comparison (macro-F1 and weighted cost):**

| Local probe group | v2 @ 5/6 | v3 @ 5/6 | v3 @ 0.91 |
|---|---:|---:|---:|
| Malaysian context (n=48) | **1.0000 (0)** | 0.9577 (10) — 2 FP | **1.0000 (0)** |
| F&B owner orders (n=24) | **1.0000 (0)** | **1.0000 (0)** | **1.0000 (0)** |
| Short & adversarial (n=24) | **1.0000 (0)** | 0.9577 (5) — 1 FP | **1.0000 (0)** |
| **All local probes (n=96)** | **1.0000 (0)** | 0.9677 (15) — 3 FP, 0 FN | **1.0000 (0)** |

1. **Label-alignment hypothesis confirmed on UCI — genuine separation gain, not just threshold shifting:** At fixed 5/6, macro-F1 jumps **0.8705 → 0.9536** (+0.0831) and expected cost drops **213 → 68** (−68.1%, ~3.1×), with *both* FP (41 → 13) and FN (8 → 3) falling. Crucially, even at the *identical* threshold **0.91** for both prompts, v3 dominates v2 on every metric (FP **5 → 2**, FN **21 → 14**, macro-F1 **0.9149 → 0.9487**, cost **46 → 24**). Better score ranking — not only a moved operating point — closed most of the UCI label gap.
2. **Domain-specific side effect on local probes — label definitions encode business policy:** Broadening spam to include commercial promotions introduced **3 ham false positives** on local probes at fixed 5/6 (2 Malaysian-context, 1 short/adversarial) while keeping spam recall at **100% (38/38)**; local macro-F1 moved from 1.0000 to **0.9677** (cost 0 → 15). Validation-tuned threshold 0.91 recovered **1.0000 / cost 0** on these probes. Because n=96 probes are synthetic and small, treat the count as directional — but it cleanly illustrates how widening the spam definition trades precision on borderline commercial ham.
3. **Classical baseline context unchanged:** Validation min expected cost also dropped from **15** (v2) to **2** (v3) on the same 200 validation messages. On UCI test, untouched classical NB still leads at **0.9781 macro-F1 / cost 7** (5/6) with zero API calls — and NB's hyperparameters never inspected test errors.
4. **Interpretation boundary (no test-leakage laundering):** Prompt v3's wording was authored *after* inspecting v2's UCI error patterns. These v3 UCI test numbers are **exploratory post-hoc ablation results showing label-definition sensitivity**, **not** an untouched held-out test score. A confirmatory test would require locking a prompt on validation-only evidence before scoring a fresh, unseen SMS dataset.

---

## 3. Classical Model Mechanics & Explainability Findings

- **Accuracy trap:** After deduplication (5,574 → 5,130; 444 near-duplicates removed, 0 conflicting-label groups), ham is 87.7% of data. Majority baseline scores 87.78% test accuracy with 0.0000 spam recall (macro-F1 = 0.4675).

![Baseline and model comparison on UCI test](figures/fig1_baselines_and_models.svg)

- **Cost-driven thresholding:** With $C_{FP} : C_{FN} = 5 : 1$, calibrated posterior minimises expected cost at $P(\text{spam} \mid x) > \frac{C_{FP}}{C_{FP}+C_{FN}} = \frac{5}{6}$. On validation, empirical min cost was at `t = 0.86` (cost 13 vs 18 at 5/6); on test both `5/6` and `0.86` give the same confusion matrix (FP=0, FN=7, cost 7). Test was never used for selection.

![Threshold trade-off on validation](figures/fig2_threshold_tradeoff.svg)

- **Representation & smoothing:** Combined word (1–2 gram) + char_wb (3–5 gram) TF-IDF with `alpha = 0.1` beat word-only (best CV macro-F1 0.9746 vs 0.9653, +0.0093). Smoothing matters: `alpha = 1.0` collapses word-only CV macro-F1 to 0.7587.

![CV representation and smoothing grid](figures/fig3_cv_representation_smoothing.svg)

- **Why NB fails on Malay scams — feature attribution:** A Malay loan scam with `RM5,000` scored **P(spam) = 0.9495** (caught at 5/6), yet its top feature was numeric fragment **`word__000`** (+2.9231), not `pinjaman` (absent in UCI training). Without round-number tokens, a Bank Negara phishing SMS (`mybank-sahkan.net`) scores **P(spam) = 0.0960** (kept as ham). Shopee voucher bait (`baucar`) scores **0.0745**.
- **Slice denominators & comparator naming:** The UCI `≤40 chars` test slice contains **230 ham and 0 spam**, making macro-F1 on that slice uninformative (`n_ham`/`n_spam` are always reported). Sigmoid + mean BCE trained by full-batch GD is accurately labelled logistic regression, not a step-function perceptron.

---

## 4. Interactive Demo & Modern Baseline Scripts

- **Gradio interactive demo (`python app.py`):** live `P(spam)`, threshold slider with cost explanation at `0.5` vs `5/6`, and top contributing features. Free deployment steps in [`docs/deploy_spaces.md`](docs/deploy_spaces.md).

| Baseline | Script | Status |
|---|---|---|
| Classical TF-IDF + NB, GD logistic, baselines | `scripts/run_experiments.py` | **Executed & verified** (seed 42, local run + pytest 22/22 + GitHub Actions CI green). |
| Zero-shot LLM (`deepseek-flash`) | `scripts/run_llm_baseline.py` | **Executed & verified** on full UCI test (n=769), 200 validation, and 96 local probes via official API (0 parse failures). `results/llm_metrics.json` committed. |
| LLM FP error anatomy (offline) | `scripts/analyze_llm_fp.py` | **Executed & verified** from local `llm_cache.jsonl` (0 API calls). Output `results/llm_fp_analysis.json` committed. |
| Label-aligned prompt ablation (v3) | `scripts/run_prompt_ablation.py` | **Executed & verified** via official API on 769 test, 200 val, 96 probes (0 parse failures). `results/llm_ablation_metrics.json` committed; explicitly reported as post-hoc ablation. |
| Sentence embeddings + logistic regression | `scripts/run_embedding_baseline.py` | Script provided; evaluation logic unit-tested. **Live transformer inference not yet executed** (run locally — downloads ~90 MB model from Hugging Face on first run). |

### Reproduce the LLM runs yourself

Works with any OpenAI-compatible `/chat/completions` endpoint that supports `response_format: {"type": "json_object"}` and the `thinking` request parameter (verified on DeepSeek; other providers may require adapting `build_request_body` in `scripts/run_llm_baseline.py`).

```powershell
# Windows PowerShell (macOS/Linux bash: use export VAR="value")
$env:LLM_API_KEY="sk-your-key-here"
$env:LLM_BASE_URL="https://api.deepseek.com"
$env:LLM_MODEL="deepseek-flash"

# 1. Smoke test first, then full baseline run (writes results/llm_metrics.json)
python scripts/run_llm_baseline.py --limit 60 --val-size 60
python scripts/run_llm_baseline.py --val-size 200

# 2. Offline FP error anatomy from local results/llm_cache.jsonl (0 API calls, no key needed)
python scripts/analyze_llm_fp.py

# 3. Label-aligned v3 prompt ablation (separate cache & output; never touches v2 results)
python scripts/run_prompt_ablation.py --val-size 200
```

Responses are cached on disk and keyed by model, prompt version, and thinking flag, so re-running resumes without double-billing already-scored messages. API keys are read only from environment variables and never written to outputs.

---

## 5. Repository Layout

```text
sms-triage-eval/
├── app.py                             # Gradio interactive demo (loads cached model or auto-trains on first run)
├── pyproject.toml                     # Package metadata, src-layout discovery, pytest config
├── requirements*.txt                  # Core, dev, and optional baseline dependencies
├── LICENSE                            # MIT for code + CC BY 4.0 data notice
├── MODEL_CARD.md                      # Intended use, metrics, out-of-scope use, ethics
├── artifacts/                         # (gitignored) Local cache triage_nb.joblib
├── data/
│   ├── README.md                      # UCI source, DOI, CC BY 4.0 attribution, probe provenance
│   └── probes_synthetic.json          # 96 newly authored synthetic evaluation probes (evaluation-only)
├── docs/
│   └── deploy_spaces.md               # Hugging Face Spaces deployment guide
├── figures/                           # Vector SVG charts for classical and LLM comparisons
├── results/
│   ├── metrics.json                   # Verified classical benchmark results (seed 42)
│   ├── llm_metrics.json               # Verified live LLM API results (deepseek-flash, full test)
│   ├── llm_fp_analysis.json           # Verified offline error anatomy of the 50 UCI false positives
│   ├── llm_ablation_metrics.json      # Verified live API results for v3 label-aligned prompt ablation (post-hoc)
│   └── *.csv                          # CV grid, learning-rate sweep, validation threshold sweep
├── scripts/
│   ├── download_data.py               # Downloads official UCI archive, verifies counts & SHA-256
│   ├── run_experiments.py             # Reproducible classical benchmark, CV, bootstrap, figures
│   ├── analyze_llm_fp.py              # Offline FP category / calibration analysis from local cache
│   ├── run_embedding_baseline.py      # Sentence-embedding baseline on identical split
│   ├── run_llm_baseline.py            # Zero-shot LLM API baseline with cache + retries + JSON validation
│   └── run_prompt_ablation.py         # Label-aligned prompt v3 ablation (separate cache & output)
├── src/triage/
│   ├── data.py                        # Loading, punctuation-normalised dedup, exact integer stratified splits
│   ├── features.py                    # TF-IDF FeatureUnion (word 1–2 gram + char_wb 3–5 gram)
│   ├── models.py                      # NB pipeline, full-batch GD logistic unit, baselines, log-odds explanation
│   └── evaluate.py                    # Macro-F1, asymmetric cost, threshold selection, bootstrap CI, slices
└── tests/                             # 22 offline unit tests (verified locally and in GitHub Actions CI)
```

## Reproducibility and Leakage Controls
- **Deduplicate before splitting:** punctuation/case-normalised keys grouped before exact integer stratified split (3591/770/769, seed 42); assertions verify zero shared normalised keys across splits.
- **Strict separation of model selection:** classical `kind`/`alpha` chosen by 5-fold CV on train only; LLM threshold `0.91` selected by min expected cost on a 200-message validation subset only; both evaluated on identical held-out test.
- **LLM run hygiene:** prompt version and thinking flag are part of cache keys; malformed/out-of-range outputs retried then counted in `n_parse_failures` (0 in reported run); API keys never written to outputs (`results/llm_metrics.json` contains no credentials).

## Limitations
1. **Corpus age and label semantics:** UCI labels `spam` as a mixture of scams and ordinary commercial ads while labelling romantic chats and chain forwards as `ham`. Verified error analysis shows the zero-shot LLM disagrees on *both* sides (flagging romantic/chain ham as spam, missing non-deceptive promos that UCI labels spam).
2. **Synthetic LLM-authored probes:** The 96 local probes were written with LLM assistance and are not real user SMS. Perfect LLM scores on them may overstate real-world performance (shared generator/tester priors) and should not be quoted without this caveat.
3. **Unmeasured cost ratio & uncalibrated scores:** 5:1 is a scenario assumption, not measured business loss. Both NB TF-IDF probabilities and LLM self-reported probabilities are uncalibrated; post-hoc calibration (Platt/isotonic) can improve probability quality (Brier/log-loss) but, as shown above, cannot by itself reorder overlapping FP/FN clusters.
4. **No sender or URL features:** Text-only classification; real spam defense uses sender reputation and URL/domain signals.

## Origin and AI Disclosure
This repository began as an introductory machine-learning course exercise originally built with an LLM coding agent and audited by the author. For public release, it was **independently re-architected** into a modular `src/` package with rewritten code structure, a freshly authored 96-item synthetic probe set, new documentation, unit tests, CI automation, and new LLM/Gradio components. AI coding tools assisted with refactoring and drafting. Classical results were produced deterministically by `scripts/run_experiments.py` (seed 42). The `deepseek-flash` results in `results/llm_metrics.json` were produced by running `scripts/run_llm_baseline.py --val-size 200` against the official DeepSeek API (`thinking` disabled) on the author's own machine. The `llm-triage-v3-ucilabel` results in `results/llm_ablation_metrics.json` were produced on the author's machine via `scripts/run_prompt_ablation.py --val-size 200` and are explicitly labelled as post-hoc prompt-sensitivity ablation. All unit tests pass locally and in GitHub Actions CI.

## License and Citation
- **Code:** MIT License (see `LICENSE`).
- **UCI SMS Spam Collection:** licensed under CC BY 4.0 by its creators. Citation:
  > Almeida, T., & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
- **Synthetic probes (`data/probes_synthetic.json`):** released under CC BY 4.0.